package com.ocrllm.scanner;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.opencv.core.Point;

/**
 * Port of ClipperOffset (Clipper 6.4.2, as used by pyclipper) for one closed convex polygon
 * with round joins and a positive delta. Coordinates snap to integers exactly as in pyclipper,
 * so the boxes match the desktop app to the pixel.
 */
final class ClipperOffset {
  private static final double ARC_TOLERANCE = 0.25;

  private ClipperOffset() {}

  private static long round(double v) {
    return v < 0 ? (long) (v - 0.5) : (long) (v + 0.5);
  }

  static List<Point> offsetRound(List<Point> path, double delta) {
    // pyclipper converts float input to integers by truncation.
    List<long[]> pts = new ArrayList<>(path.size());
    for (Point p : path) pts.add(new long[] {(long) p.x, (long) p.y});
    int hi = pts.size() - 1;
    while (hi > 0 && Arrays.equals(pts.get(0), pts.get(hi))) hi--;
    List<long[]> src = new ArrayList<>();
    src.add(pts.get(0));
    for (int i = 1; i <= hi; i++) {
      if (!Arrays.equals(pts.get(i), src.get(src.size() - 1))) src.add(pts.get(i));
    }
    if (src.size() < 3 || delta <= 0) {
      List<Point> out = new ArrayList<>(src.size());
      for (long[] p : src) out.add(new Point(p[0], p[1]));
      return out;
    }

    int n = src.size();
    double area = 0.0;
    for (int i = 0; i < n; i++) {
      long[] a = src.get(i);
      long[] b = src.get((i + 1) % n);
      area += (double) a[0] * b[1] - (double) b[0] * a[1];
    }
    if (area < 0) Collections.reverse(src);

    double absDelta = Math.abs(delta);
    double y = ARC_TOLERANCE > absDelta * 0.25 ? absDelta * 0.25 : ARC_TOLERANCE;
    double steps = Math.PI / Math.acos(1 - y / absDelta);
    if (steps > absDelta * Math.PI) steps = absDelta * Math.PI;
    double sinStep = Math.sin(2 * Math.PI / steps);
    double cosStep = Math.cos(2 * Math.PI / steps);
    double stepsPerRad = steps / (2 * Math.PI);

    double[][] normals = new double[n][];
    for (int j = 0; j < n; j++) {
      long[] a = src.get(j);
      long[] b = src.get((j + 1) % n);
      double dx = b[0] - a[0];
      double dy = b[1] - a[1];
      if (dx == 0.0 && dy == 0.0) {
        normals[j] = new double[] {0.0, 0.0};
      } else {
        double f = 1 / Math.sqrt(dx * dx + dy * dy);
        normals[j] = new double[] {dy * f, -dx * f};
      }
    }

    List<Point> out = new ArrayList<>();
    int k = n - 1;
    for (int j = 0; j < n; j++) {
      double[] nk = normals[k];
      double[] nj = normals[j];
      double px = src.get(j)[0];
      double py = src.get(j)[1];
      double sinA = nk[0] * nj[1] - nj[0] * nk[1];
      if (Math.abs(sinA * delta) < 1.0) {
        if (nk[0] * nj[0] + nj[1] * nk[1] > 0) {
          add(out, px + nk[0] * delta, py + nk[1] * delta);
          k = j;
          continue;
        }
      } else if (sinA > 1.0) {
        sinA = 1.0;
      } else if (sinA < -1.0) {
        sinA = -1.0;
      }
      if (sinA * delta < 0) {
        add(out, px + nk[0] * delta, py + nk[1] * delta);
        out.add(new Point(px, py));
        add(out, px + nj[0] * delta, py + nj[1] * delta);
      } else {
        double a = Math.atan2(sinA, nk[0] * nj[0] + nk[1] * nj[1]);
        int count = Math.max((int) round(stepsPerRad * Math.abs(a)), 1);
        double x = nk[0];
        double yy = nk[1];
        for (int s = 0; s < count; s++) {
          add(out, px + x * delta, py + yy * delta);
          double x2 = x;
          x = x * cosStep - sinStep * yy;
          yy = x2 * sinStep + yy * cosStep;
        }
        add(out, px + nj[0] * delta, py + nj[1] * delta);
      }
      k = j;
    }
    return out;
  }

  private static void add(List<Point> out, double x, double y) {
    out.add(new Point(round(x), round(y)));
  }
}
