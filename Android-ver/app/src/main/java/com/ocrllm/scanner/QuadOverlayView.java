package com.ocrllm.scanner;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.util.AttributeSet;
import android.view.View;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import java.util.List;
import org.opencv.core.Point;

/**
 * Draws a plain viewfinder, plus the detected page outline, over a FIT_CENTER preview.
 * Corners are in analysis-frame pixels (frame already rotated upright).
 */
public class QuadOverlayView extends View {
  private List<Point> quad;
  private int frameW = 1;
  private int frameH = 1;
  private boolean steady = false;
  private final Path path = new Path();
  private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
  private final Paint bracket = new Paint(Paint.ANTI_ALIAS_FLAG);

  public QuadOverlayView(Context context) {
    this(context, null);
  }

  public QuadOverlayView(Context context, @Nullable AttributeSet attrs) {
    super(context, attrs);
    paint.setStyle(Paint.Style.STROKE);
    paint.setStrokeJoin(Paint.Join.ROUND);
    paint.setStrokeCap(Paint.Cap.SQUARE);
    bracket.setStyle(Paint.Style.STROKE);
    bracket.setStrokeCap(Paint.Cap.SQUARE);
    bracket.setColor(Color.argb(180, 244, 241, 234));
  }

  public void show(@Nullable List<Point> quad, int frameWidth, int frameHeight, boolean steady) {
    this.quad = quad;
    frameW = Math.max(1, frameWidth);
    frameH = Math.max(1, frameHeight);
    this.steady = steady;
    invalidate();
  }

  @Override
  protected void onDraw(@NonNull Canvas canvas) {
    float density = getResources().getDisplayMetrics().density;
    bracket.setStrokeWidth(2f * density);
    drawBrackets(canvas);
    List<Point> q = quad;
    if (q == null) return;
    int width = getWidth();
    int height = getHeight();
    float scale = Math.min((float) width / frameW, (float) height / frameH);
    float dx = (width - frameW * scale) / 2;
    float dy = (height - frameH * scale) / 2;
    path.reset();
    for (int i = 0; i < q.size(); i++) {
      float x = dx + (float) q.get(i).x * scale;
      float y = dy + (float) q.get(i).y * scale;
      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }
    path.close();
    paint.setStrokeWidth(3f * density);
    paint.setColor(steady ? Color.rgb(244, 180, 60) : Color.rgb(32, 196, 160));
    canvas.drawPath(path, paint);
  }

  /** Four corner ticks so the preview reads as a scanner, even before a page is found. */
  private void drawBrackets(Canvas canvas) {
    float inset = Math.min(getWidth(), getHeight()) * 0.08f;
    float arm = Math.min(getWidth(), getHeight()) * 0.07f;
    float right = getWidth() - inset;
    float bottom = getHeight() - inset;
    canvas.drawLine(inset, inset, inset + arm, inset, bracket);
    canvas.drawLine(inset, inset, inset, inset + arm, bracket);
    canvas.drawLine(right, inset, right - arm, inset, bracket);
    canvas.drawLine(right, inset, right, inset + arm, bracket);
    canvas.drawLine(inset, bottom, inset + arm, bottom, bracket);
    canvas.drawLine(inset, bottom, inset, bottom - arm, bracket);
    canvas.drawLine(right, bottom, right - arm, bottom, bracket);
    canvas.drawLine(right, bottom, right, bottom - arm, bracket);
  }
}
