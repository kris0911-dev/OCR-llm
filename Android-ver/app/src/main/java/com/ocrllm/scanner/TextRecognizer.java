package com.ocrllm.scanner;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/**
 * Text line recognizer (SVTR-style CTC model), matching PaddleX: crops are sorted by aspect
 * ratio and run in batches of 6, each resized to height 48 and zero-padded to the widest crop
 * in its batch; the output is greedy-decoded (CTCLabelDecode).
 */
final class TextRecognizer {
  private static final int BATCH_SIZE = 6;
  private static final int HEIGHT = 48;
  private static final double BASE_RATIO = 320.0 / 48;
  private static final int MAX_WIDTH = 3200;

  /** One decoded line; {@code score} is PaddleX's: the mean probability of the kept characters. */
  record Recognition(String text, float score) {}

  private final OrtEnvironment env;
  private final OrtSession session;
  private final List<String> characters;
  private final String inputName;

  TextRecognizer(OrtEnvironment env, OrtSession session, List<String> characters) {
    this.env = env;
    this.session = session;
    this.characters = characters;
    this.inputName = session.getInputNames().iterator().next();
  }

  /**
   * Cuts one text line out of the image (PaddleX CropByPolys "quad" + get_rotate_crop_image).
   * Lines that are much taller than wide are rotated 90 degrees counter-clockwise.
   */
  static Mat cropTextLine(Mat imageBgr, List<Point> quad) {
    Point[] intQuad = new Point[quad.size()];
    for (int i = 0; i < quad.size(); i++) {
      intQuad[i] = new Point((int) quad.get(i).x, (int) quad.get(i).y);
    }
    MatOfPoint2f rectPts = new MatOfPoint2f(intQuad);
    List<Point> box = TextDetector.getMiniBoxes(Imgproc.minAreaRect(rectPts)).points();
    rectPts.release();

    int width = (int) Math.max(dist(box.get(0), box.get(1)), dist(box.get(2), box.get(3)));
    int height = (int) Math.max(dist(box.get(0), box.get(3)), dist(box.get(1), box.get(2)));
    if (width < 1 || height < 1) return new Mat();

    MatOfPoint2f src = new MatOfPoint2f(box.toArray(new Point[0]));
    MatOfPoint2f dst = new MatOfPoint2f(
        new Point(0, 0), new Point(width, 0), new Point(width, height), new Point(0, height));
    Mat matrix = Imgproc.getPerspectiveTransform(src, dst);
    Mat crop = new Mat();
    Imgproc.warpPerspective(
        imageBgr, crop, matrix, new Size(width, height), Imgproc.INTER_CUBIC, Core.BORDER_REPLICATE);
    src.release();
    dst.release();
    matrix.release();
    if ((float) crop.rows() / crop.cols() >= 1.5f) {
      Mat rotated = new Mat();
      Core.rotate(crop, rotated, Core.ROTATE_90_COUNTERCLOCKWISE);
      crop.release();
      return rotated;
    }
    return crop;
  }

  /** numpy computes these norms in float32. */
  private static float dist(Point a, Point b) {
    float dx = (float) (a.x - b.x);
    float dy = (float) (a.y - b.y);
    return (float) Math.sqrt(dx * dx + dy * dy);
  }

  List<Recognition> recognize(List<Mat> crops) throws OrtException {
    Recognition[] results = new Recognition[crops.size()];
    List<Integer> order = new ArrayList<>();
    for (int i = 0; i < crops.size(); i++) {
      if (crops.get(i).empty()) {
        results[i] = new Recognition("", 0f);
      } else {
        order.add(i);
      }
    }
    order.sort(Comparator.comparingDouble(i -> ratio(crops.get(i))));
    for (int start = 0; start < order.size(); start += BATCH_SIZE) {
      List<Integer> batch = order.subList(start, Math.min(start + BATCH_SIZE, order.size()));
      List<Mat> images = new ArrayList<>(batch.size());
      for (int i : batch) images.add(crops.get(i));
      List<Recognition> recs = runBatch(images);
      for (int k = 0; k < batch.size(); k++) results[batch.get(k)] = recs.get(k);
    }
    return Collections.unmodifiableList(Arrays.asList(results));
  }

  private static double ratio(Mat img) {
    return img.cols() / (double) img.rows();
  }

  /** Target tensor width for one crop: max(320, 48 * w / h), capped at 3200. */
  private static int targetWidth(Mat img) {
    return Math.min((int) (HEIGHT * Math.max(BASE_RATIO, ratio(img))), MAX_WIDTH);
  }

  private List<Recognition> runBatch(List<Mat> batch) throws OrtException {
    int batchWidth = 0;
    for (Mat img : batch) batchWidth = Math.max(batchWidth, targetWidth(img));
    int plane = HEIGHT * batchWidth;
    float[] data = new float[batch.size() * 3 * plane]; // zero padding = normalized value 0
    for (int b = 0; b < batch.size(); b++) {
      Mat img = batch.get(b);
      int full = (int) (HEIGHT * Math.max(BASE_RATIO, ratio(img)));
      int resizedW = full > MAX_WIDTH ? MAX_WIDTH : Math.min((int) Math.ceil(HEIGHT * ratio(img)), full);
      Mat resized = new Mat();
      Imgproc.resize(img, resized, new Size(resizedW, HEIGHT));
      byte[] pixels = new byte[resizedW * HEIGHT * 3];
      resized.get(0, 0, pixels);
      resized.release();
      int base = b * 3 * plane;
      for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < resizedW; x++) {
          int p = (y * resizedW + x) * 3;
          int o = base + y * batchWidth + x;
          for (int c = 0; c < 3; c++) {
            data[o + c * plane] = ((pixels[p + c] & 0xFF) / 255f - 0.5f) / 0.5f;
          }
        }
      }
    }
    long[] shape = {batch.size(), 3, HEIGHT, batchWidth};
    try (OnnxTensor input = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape);
        OrtSession.Result output = session.run(Collections.singletonMap(inputName, input))) {
      OnnxTensor tensor = (OnnxTensor) output.get(0);
      long[] dims = tensor.getInfo().getShape(); // [batch, steps, classes]
      int steps = (int) dims[1];
      int classes = (int) dims[2];
      if (classes != characters.size()) {
        throw new IllegalStateException(
            "Model outputs " + classes + " classes but the dictionary has " + characters.size());
      }
      FloatBuffer buffer = tensor.getFloatBuffer();
      float[] probs = new float[buffer.remaining()];
      buffer.get(probs);
      List<Recognition> out = new ArrayList<>(batch.size());
      for (int b = 0; b < batch.size(); b++) out.add(decode(probs, b * steps * classes, steps, classes));
      return out;
    }
  }

  /** Greedy CTC: argmax per step, drop repeats and blanks; score = mean prob of kept steps. */
  private Recognition decode(float[] probs, int offset, int steps, int classes) {
    StringBuilder text = new StringBuilder();
    double sum = 0.0;
    int kept = 0;
    int prev = -1;
    for (int t = 0; t < steps; t++) {
      int row = offset + t * classes;
      int best = 0;
      float bestP = probs[row];
      for (int c = 1; c < classes; c++) {
        if (probs[row + c] > bestP) {
          bestP = probs[row + c];
          best = c;
        }
      }
      if (best != 0 && best != prev) {
        text.append(characters.get(best));
        sum += bestP;
        kept++;
      }
      prev = best;
    }
    return new Recognition(text.toString(), kept == 0 ? 0f : (float) (sum / kept));
  }
}
