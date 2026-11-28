package com.ocrllm.scanner;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/**
 * PP-OCRv6 text detector (DB) with PaddleX's pre/post-processing:
 * DetResizeForTest -> NormalizeImage -> model -> DBPostProcess (quad) -> SortQuadBoxes.
 */
final class TextDetector {
  // PaddleX OCR pipeline defaults (paddlex/configs/pipelines/OCR.yaml).
  private static final double THRESH = 0.3;
  private static final double BOX_THRESH = 0.6;
  private static final double UNCLIP_RATIO = 1.5;
  private static final int MAX_CANDIDATES = 1000;
  private static final int MIN_SIZE = 3;
  private static final int LIMIT_SIDE_LEN = 64;

  private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
  private static final float[] STD = {0.229f, 0.224f, 0.225f};

  private final OrtEnvironment env;
  private final OrtSession session;
  private final int maxSide;
  private final String inputName;

  TextDetector(OrtEnvironment env, OrtSession session, int maxSide) {
    this.env = env;
    this.session = session;
    this.maxSide = maxSide;
    this.inputName = session.getInputNames().iterator().next();
  }

  /** Corners of a minAreaRect in get_mini_boxes order, and its shorter side. */
  record MiniBox(List<Point> points, double shortSide) {}

  /** Returns quads (top-left, top-right, bottom-right, bottom-left) in image pixels. */
  List<List<Point>> detect(Mat imageBgr) throws OrtException {
    int srcH = imageBgr.rows();
    int srcW = imageBgr.cols();
    Mat resized = resize(imageBgr);
    int h = resized.rows();
    int w = resized.cols();
    float[] pred;
    try (OnnxTensor input = OnnxTensor.createTensor(env, normalize(resized), new long[] {1, 3, h, w});
        OrtSession.Result output = session.run(Collections.singletonMap(inputName, input))) {
      FloatBuffer buffer = ((OnnxTensor) output.get(0)).getFloatBuffer();
      pred = new float[buffer.remaining()];
      buffer.get(pred);
    } finally {
      if (resized != imageBgr) resized.release();
    }
    Mat predMat = new Mat(h, w, CvType.CV_32F);
    predMat.put(0, 0, pred);
    try {
      return sortQuadBoxes(boxesFromBitmap(predMat, pred, w, h, srcW, srcH));
    } finally {
      predMat.release();
    }
  }

  /** DetResizeForTest (limit_type "min", 64) + max side limit; sides become multiples of 32. */
  private Mat resize(Mat image) {
    int h = image.rows();
    int w = image.cols();
    double ratio = Math.min(h, w) < LIMIT_SIDE_LEN ? (double) LIMIT_SIDE_LEN / Math.min(h, w) : 1.0;
    int rh = (int) (h * ratio);
    int rw = (int) (w * ratio);
    if (Math.max(rh, rw) > maxSide) {
      ratio = (double) maxSide / Math.max(rh, rw);
      rh = (int) (rh * ratio);
      rw = (int) (rw * ratio);
    }
    // Python's round() is round-half-to-even, like Math.rint.
    rh = Math.max((int) (Math.rint(rh / 32.0) * 32), 32);
    rw = Math.max((int) (Math.rint(rw / 32.0) * 32), 32);
    if (rh == h && rw == w) return image;
    Mat out = new Mat();
    Imgproc.resize(image, out, new Size(rw, rh));
    return out;
  }

  /** BGR uint8 HWC -> (x / 255 - mean) / std, CHW float. */
  private static FloatBuffer normalize(Mat image) {
    int plane = image.rows() * image.cols();
    byte[] pixels = new byte[plane * 3];
    image.get(0, 0, pixels);
    float[] out = new float[plane * 3];
    for (int c = 0; c < 3; c++) {
      float m = MEAN[c];
      float s = STD[c];
      int base = c * plane;
      for (int i = 0; i < plane; i++) {
        out[base + i] = ((pixels[i * 3 + c] & 0xFF) / 255f - m) / s;
      }
    }
    return FloatBuffer.wrap(out);
  }

  private static List<List<Point>> boxesFromBitmap(
      Mat predMat, float[] pred, int width, int height, int destW, int destH) {
    byte[] bitmap = new byte[pred.length];
    for (int i = 0; i < pred.length; i++) bitmap[i] = pred[i] > THRESH ? (byte) 255 : 0;
    Mat bitmapMat = new Mat(height, width, CvType.CV_8U);
    bitmapMat.put(0, 0, bitmap);
    List<MatOfPoint> contours = new ArrayList<>();
    Mat hierarchy = new Mat();
    Imgproc.findContours(bitmapMat, contours, hierarchy, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE);
    bitmapMat.release();
    hierarchy.release();

    double scaleX = (double) destW / width;
    double scaleY = (double) destH / height;
    List<List<Point>> boxes = new ArrayList<>();
    int count = Math.min(contours.size(), MAX_CANDIDATES);
    for (int c = 0; c < count; c++) {
      MatOfPoint2f contour = new MatOfPoint2f(contours.get(c).toArray());
      MiniBox mini;
      try {
        mini = getMiniBoxes(Imgproc.minAreaRect(contour));
      } finally {
        contour.release();
      }
      if (mini.shortSide() < MIN_SIZE) continue;
      double score = boxScoreFast(predMat, mini.points());
      if (score < BOX_THRESH) continue;

      MatOfPoint2f expanded = new MatOfPoint2f(unclip(mini.points(), UNCLIP_RATIO).toArray(new Point[0]));
      MiniBox box;
      try {
        box = getMiniBoxes(Imgproc.minAreaRect(expanded));
      } finally {
        expanded.release();
      }
      if (box.shortSide() < MIN_SIZE + 2) continue;
      List<Point> scaled = new ArrayList<>(4);
      for (Point p : box.points()) {
        scaled.add(new Point(
            clamp(Math.rint(p.x * scaleX), 0.0, destW),
            clamp(Math.rint(p.y * scaleY), 0.0, destH)));
      }
      boxes.add(scaled);
    }
    for (MatOfPoint contour : contours) contour.release();
    return boxes;
  }

  /** Mean probability inside the box (box_score_fast). */
  private static double boxScoreFast(Mat pred, List<Point> box) {
    int h = pred.rows();
    int w = pred.cols();
    double minX = Double.POSITIVE_INFINITY;
    double maxX = Double.NEGATIVE_INFINITY;
    double minY = Double.POSITIVE_INFINITY;
    double maxY = Double.NEGATIVE_INFINITY;
    for (Point p : box) {
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    }
    int xmin = clamp((int) Math.floor(minX), 0, w - 1);
    int xmax = clamp((int) Math.ceil(maxX), 0, w - 1);
    int ymin = clamp((int) Math.floor(minY), 0, h - 1);
    int ymax = clamp((int) Math.ceil(maxY), 0, h - 1);
    Mat mask = Mat.zeros(ymax - ymin + 1, xmax - xmin + 1, CvType.CV_8U);
    // numpy .astype(int32) truncates toward zero, as does the (int) cast.
    Point[] shifted = new Point[box.size()];
    for (int i = 0; i < box.size(); i++) {
      Point p = box.get(i);
      shifted[i] = new Point((int) (p.x - xmin), (int) (p.y - ymin));
    }
    MatOfPoint poly = new MatOfPoint(shifted);
    Imgproc.fillPoly(mask, List.of(poly), new Scalar(1.0));
    Mat roi = pred.submat(new Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1));
    double score = Core.mean(roi, mask).val[0];
    roi.release();
    mask.release();
    poly.release();
    return score;
  }

  /** minAreaRect corners ordered top-left, top-right, bottom-right, bottom-left (get_mini_boxes). */
  static MiniBox getMiniBoxes(RotatedRect rect) {
    Mat corners = new Mat();
    Imgproc.boxPoints(rect, corners);
    float[] raw = new float[8];
    corners.get(0, 0, raw);
    corners.release();
    // boxPoints returns float32; keep that precision like numpy does.
    List<Point> pts = new ArrayList<>(4);
    for (int i = 0; i < 4; i++) pts.add(new Point(raw[i * 2], raw[i * 2 + 1]));
    pts.sort(Comparator.comparingDouble(p -> p.x));
    int i1 = 0;
    int i4 = 1;
    if (!(pts.get(1).y > pts.get(0).y)) {
      i1 = 1;
      i4 = 0;
    }
    int i2 = 2;
    int i3 = 3;
    if (!(pts.get(3).y > pts.get(2).y)) {
      i2 = 3;
      i3 = 2;
    }
    return new MiniBox(
        List.of(pts.get(i1), pts.get(i2), pts.get(i3), pts.get(i4)),
        Math.min(rect.size.width, rect.size.height));
  }

  /** Expands the box by area * ratio / perimeter like pyclipper (round joins, integer grid). */
  static List<Point> unclip(List<Point> box, double ratio) {
    MatOfPoint2f poly = new MatOfPoint2f(box.toArray(new Point[0]));
    double distance = Imgproc.contourArea(poly) * ratio / Imgproc.arcLength(poly, true);
    poly.release();
    return ClipperOffset.offsetRound(box, distance);
  }

  /** PaddleX SortQuadBoxes: top-to-bottom, then left-to-right for boxes within 10 px vertically. */
  static List<List<Point>> sortQuadBoxes(List<List<Point>> boxes) {
    List<List<Point>> b = new ArrayList<>(boxes);
    b.sort(Comparator.<List<Point>>comparingDouble(q -> q.get(0).y).thenComparingDouble(q -> q.get(0).x));
    for (int i = 0; i < b.size() - 1; i++) {
      for (int j = i; j >= 0; j--) {
        if (Math.abs(b.get(j + 1).get(0).y - b.get(j).get(0).y) < 10 && b.get(j + 1).get(0).x < b.get(j).get(0).x) {
          Collections.swap(b, j, j + 1);
        } else {
          break;
        }
      }
    }
    return b;
  }

  private static int clamp(int v, int lo, int hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  private static double clamp(double v, double lo, double hi) {
    return Math.max(lo, Math.min(hi, v));
  }
}
