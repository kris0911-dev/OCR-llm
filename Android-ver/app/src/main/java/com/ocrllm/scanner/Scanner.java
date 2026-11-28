package com.ocrllm.scanner;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

/** Document scanning helpers (port of the original Python scanner). */
public final class Scanner {
  private Scanner() {}

  public static List<Point> findDocument(Mat frameBgr) {
    return findDocument(frameBgr, 0.2);
  }

  /**
   * Corners of the largest quadrilateral covering at least {@code minAreaRatio} of the frame,
   * in frame pixels, or null.
   */
  public static List<Point> findDocument(Mat frameBgr, double minAreaRatio) {
    int h = frameBgr.rows();
    int w = frameBgr.cols();
    double scale = 500.0 / Math.max(h, w);
    Mat small = frameBgr;
    if (scale < 1) {
      small = new Mat();
      Imgproc.resize(frameBgr, small, new Size(), scale, scale);
    }
    scale = Math.min(scale, 1.0);

    Mat gray = new Mat();
    Imgproc.cvtColor(small, gray, Imgproc.COLOR_BGR2GRAY);
    Imgproc.GaussianBlur(gray, gray, new Size(5.0, 5.0), 0.0);
    Mat edges = new Mat();
    Imgproc.Canny(gray, edges, 50.0, 150.0);
    Mat kernel = Mat.ones(3, 3, CvType.CV_8U);
    Imgproc.dilate(edges, edges, kernel);

    List<MatOfPoint> contours = new ArrayList<>();
    Mat hierarchy = new Mat();
    Imgproc.findContours(edges, contours, hierarchy, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE);
    double minArea = minAreaRatio * small.rows() * small.cols();

    // Largest five contours first (stable sort, as Kotlin's sortedByDescending).
    List<MatOfPoint> largest = new ArrayList<>(contours);
    largest.sort(Comparator.comparingDouble((MatOfPoint c) -> Imgproc.contourArea(c)).reversed());
    List<Point> result = null;
    for (MatOfPoint cnt : largest.subList(0, Math.min(5, largest.size()))) {
      if (Imgproc.contourArea(cnt) < minArea) break;
      MatOfPoint2f curve = new MatOfPoint2f(cnt.toArray());
      MatOfPoint2f approx = new MatOfPoint2f();
      Imgproc.approxPolyDP(curve, approx, 0.02 * Imgproc.arcLength(curve, true), true);
      Point[] corners = approx.toArray();
      boolean convex = false;
      if (corners.length == 4) {
        MatOfPoint m = new MatOfPoint(corners);
        convex = Imgproc.isContourConvex(m);
        m.release();
      }
      curve.release();
      approx.release();
      if (convex) {
        result = new ArrayList<>(4);
        for (Point p : corners) result.add(new Point(p.x / scale, p.y / scale));
        break;
      }
    }
    for (MatOfPoint c : contours) c.release();
    gray.release();
    edges.release();
    kernel.release();
    hierarchy.release();
    if (small != frameBgr) small.release();
    return result;
  }

  /**
   * Order as top-left, top-right, bottom-right, bottom-left. The sum/diff trick is kept when it
   * yields four distinct corners. Near a 45 degree tilt it collapses two corners and the warp
   * goes black, so that case walks the quad around its centroid instead.
   */
  public static List<Point> orderCorners(List<Point> pts) {
    List<Point> legacy = legacyOrder(pts);
    if (distinctCorners(legacy) && quadArea(legacy) > 1.0) return legacy;
    List<Point> robust = robustOrder(pts);
    return robust != null ? robust : legacy;
  }

  /** Perspective-correct the page. Null when the quad is degenerate. */
  public static Mat warpDocument(Mat frameBgr, List<Point> corners) {
    List<Point> ordered = orderCorners(corners);
    if (!distinctCorners(ordered) || quadArea(ordered) < 1.0) return null;
    Point tl = ordered.get(0);
    Point tr = ordered.get(1);
    Point br = ordered.get(2);
    Point bl = ordered.get(3);
    int width = (int) Math.max(dist(br, bl), dist(tr, tl));
    int height = (int) Math.max(dist(tr, br), dist(tl, bl));
    if (width < 2 || height < 2) return null;
    MatOfPoint2f src = new MatOfPoint2f(tl, tr, br, bl);
    MatOfPoint2f dst = new MatOfPoint2f(
        new Point(0, 0), new Point(width - 1, 0), new Point(width - 1, height - 1), new Point(0, height - 1));
    Mat matrix = Imgproc.getPerspectiveTransform(src, dst);
    Mat out = new Mat();
    try {
      Imgproc.warpPerspective(frameBgr, out, matrix, new Size(width, height));
      return out;
    } catch (Exception e) {
      out.release();
      return null;
    } finally {
      src.release();
      dst.release();
      matrix.release();
    }
  }

  private static List<Point> legacyOrder(List<Point> pts) {
    int minSum = 0;
    int maxSum = 0;
    int minDiff = 0;
    int maxDiff = 0;
    // First index of each extreme, as Kotlin's indexOf(min()) picks.
    for (int i = 1; i < pts.size(); i++) {
      Point p = pts.get(i);
      double sum = p.x + p.y;
      double diff = p.y - p.x;
      if (sum < pts.get(minSum).x + pts.get(minSum).y) minSum = i;
      if (sum > pts.get(maxSum).x + pts.get(maxSum).y) maxSum = i;
      if (diff < pts.get(minDiff).y - pts.get(minDiff).x) minDiff = i;
      if (diff > pts.get(maxDiff).y - pts.get(maxDiff).x) maxDiff = i;
    }
    return List.of(pts.get(minSum), pts.get(minDiff), pts.get(maxSum), pts.get(maxDiff));
  }

  private static List<Point> robustOrder(List<Point> pts) {
    if (pts.size() != 4) return null;
    double cx = 0;
    double cy = 0;
    for (Point p : pts) {
      cx += p.x;
      cy += p.y;
    }
    final double mx = cx / 4.0;
    final double my = cy / 4.0;
    List<Point> ring = new ArrayList<>(pts);
    ring.sort(Comparator.comparingDouble(p -> Math.atan2(p.y - my, p.x - mx)));
    List<Point> best = bestRotation(ring);
    if (best != null) return best;
    List<Point> reversed = new ArrayList<>(ring);
    Collections.reverse(reversed);
    return bestRotation(reversed);
  }

  private static List<Point> bestRotation(List<Point> ring) {
    List<Point> best = null;
    double bestTop = Double.POSITIVE_INFINITY;
    double bestHoriz = Double.POSITIVE_INFINITY;
    for (int i = 0; i < ring.size(); i++) {
      List<Point> ordered = new ArrayList<>(4);
      for (int k = 0; k < 4; k++) ordered.add(ring.get((i + k) % ring.size()));
      Point tl = ordered.get(0);
      Point tr = ordered.get(1);
      Point br = ordered.get(2);
      Point bl = ordered.get(3);
      double dx = tr.x - tl.x;
      double dy = tr.y - tl.y;
      if (dx <= 1e-3) continue;
      double topY = (tl.y + tr.y) * 0.5;
      double botY = (bl.y + br.y) * 0.5;
      if (topY >= botY) continue;
      double horiz = Math.abs(dy) / (Math.abs(dx) + 1e-6);
      if (topY < bestTop || (topY == bestTop && horiz < bestHoriz)) {
        bestTop = topY;
        bestHoriz = horiz;
        best = ordered;
      }
    }
    return best;
  }

  private static boolean distinctCorners(List<Point> pts) {
    List<Point> kept = new ArrayList<>();
    for (Point p : pts) {
      boolean near = false;
      for (Point q : kept) {
        if (Math.hypot(p.x - q.x, p.y - q.y) <= 1.0) {
          near = true;
          break;
        }
      }
      if (!near) kept.add(p);
    }
    return kept.size() == 4;
  }

  private static double quadArea(List<Point> pts) {
    double area = 0.0;
    for (int i = 0; i < pts.size(); i++) {
      Point a = pts.get(i);
      Point b = pts.get((i + 1) % pts.size());
      area += a.x * b.y - b.x * a.y;
    }
    return Math.abs(area) * 0.5;
  }

  private static double dist(Point a, Point b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }
}
