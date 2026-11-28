package com.ocrllm.scanner;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.ImageDecoder;
import android.graphics.Paint;
import android.graphics.Path;
import android.net.Uri;
import java.io.IOException;
import java.util.List;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.imgproc.Imgproc;

/** Bitmap / Mat conversion and drawing helpers. */
public final class Images {
  /** Largest image side accepted (PaddleX max_side_limit). */
  public static final int MAX_SIDE = 4000;

  private Images() {}

  public static Mat bitmapToBgr(Bitmap bitmap) {
    Bitmap argb = bitmap.getConfig() == Bitmap.Config.ARGB_8888
        ? bitmap
        : bitmap.copy(Bitmap.Config.ARGB_8888, false);
    Mat rgba = new Mat();
    Utils.bitmapToMat(argb, rgba);
    if (argb != bitmap) argb.recycle();
    Mat bgr = new Mat();
    Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR);
    rgba.release();
    return bgr;
  }

  public static Bitmap bgrToBitmap(Mat bgr) {
    Mat rgba = new Mat();
    Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA);
    Bitmap bitmap = Bitmap.createBitmap(bgr.cols(), bgr.rows(), Bitmap.Config.ARGB_8888);
    Utils.matToBitmap(rgba, bitmap);
    rgba.release();
    return bitmap;
  }

  /** Shrink so the long side is at most {@code maxSide}. Recycles {@code bitmap} when a copy is made. */
  public static Bitmap limit(Bitmap bitmap, int maxSide) {
    int longest = Math.max(bitmap.getWidth(), bitmap.getHeight());
    if (longest <= maxSide || longest == 0) return bitmap;
    double scale = (double) maxSide / longest;
    int width = Math.max(1, (int) (bitmap.getWidth() * scale));
    int height = Math.max(1, (int) (bitmap.getHeight() * scale));
    Bitmap scaled = Bitmap.createScaledBitmap(bitmap, width, height, true);
    if (scaled != bitmap) bitmap.recycle();
    return scaled;
  }

  /** Decodes a gallery / shared image, honoring EXIF rotation, at most {@link #MAX_SIDE} px. */
  public static Bitmap decode(Context context, Uri uri) throws IOException {
    ImageDecoder.Source source = ImageDecoder.createSource(context.getContentResolver(), uri);
    return ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
      decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
      int w = info.getSize().getWidth();
      int h = info.getSize().getHeight();
      if (Math.max(w, h) > MAX_SIDE) {
        double s = (double) MAX_SIDE / Math.max(w, h);
        decoder.setTargetSize((int) (w * s), (int) (h * s));
      }
    });
  }

  /** Copy of {@code image} with the polygons drawn on it. */
  public static Bitmap drawBoxes(Bitmap image, List<List<Point>> boxes, int color, float strokeWidth) {
    Bitmap out = image.copy(Bitmap.Config.ARGB_8888, true);
    Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    paint.setStyle(Paint.Style.STROKE);
    paint.setColor(color);
    paint.setStrokeWidth(strokeWidth);
    Canvas canvas = new Canvas(out);
    for (List<Point> box : boxes) {
      Path path = new Path();
      for (int i = 0; i < box.size(); i++) {
        Point p = box.get(i);
        if (i == 0) {
          path.moveTo((float) p.x, (float) p.y);
        } else {
          path.lineTo((float) p.x, (float) p.y);
        }
      }
      path.close();
      canvas.drawPath(path, paint);
    }
    return out;
  }
}
