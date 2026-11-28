package com.ocrllm.scanner;

import android.app.Application;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;
import androidx.annotation.NonNull;
import androidx.lifecycle.AndroidViewModel;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.UnaryOperator;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Point;

/** Runs OCR off the UI thread, one image at a time, and keeps the screen state across rotation. */
public class OcrViewModel extends AndroidViewModel {
  private static final String TAG = "OcrViewModel";
  private static final float UPSIDE_DOWN_RETRY = 0.62f;
  private static final int BOX_COLOR = Color.rgb(0, 200, 0);

  private record Pending(Bitmap bitmap, boolean flatten, OcrSettings settings) {}

  private final MutableLiveData<UiState> liveState = new MutableLiveData<>(UiState.EMPTY);
  private final Object stateLock = new Object();
  private UiState state = UiState.EMPTY;

  /** OCR runs here, so engine and source are only touched by this thread (and by onCleared's cleanup task). */
  private final ExecutorService worker = Executors.newSingleThreadExecutor();
  private volatile boolean cleared = false;

  private final Object queueLock = new Object();
  private boolean running = false;
  private int generation = 0;
  private Pending pending;
  private volatile Bitmap source;
  private Bitmap orphan;

  private OcrEngine engine;
  private List<Object> engineKey;

  public OcrViewModel(@NonNull Application app) {
    super(app);
  }

  /** Screen state, delivered on the main thread. */
  public LiveData<UiState> state() {
    return liveState;
  }

  /** The latest state, which the LiveData may not have delivered yet. */
  public UiState currentState() {
    synchronized (stateLock) {
      return state;
    }
  }

  private void update(UnaryOperator<UiState> change) {
    UiState next;
    synchronized (stateLock) {
      next = change.apply(state);
      state = next;
    }
    liveState.postValue(next);
  }

  public boolean hasImage() {
    return source != null;
  }

  public boolean isBusy() {
    return currentState().busy();
  }

  /** True when {@code bitmap} is still needed for a rerun or a queued job. */
  public boolean retains(Bitmap bitmap) {
    if (bitmap == source) return true;
    synchronized (queueLock) {
      return pending != null && bitmap == pending.bitmap();
    }
  }

  /** Runs OCR on {@code bitmap}; with {@code flatten}, first detects the page and corrects perspective. */
  public void process(Bitmap bitmap, boolean flatten, OcrSettings settings) {
    final int myGen;
    synchronized (queueLock) {
      if (running) {
        pending = new Pending(bitmap, flatten, settings);
        update(s -> s.withImage(bitmap).withStatus("This image will run next."));
        return;
      }
      running = true;
      myGen = ++generation;
    }
    update(s -> s.withImage(bitmap).withBusy(true).withError(null).withStatus("Preparing image..."));
    worker.execute(() -> runQueue(new Pending(bitmap, flatten, settings), myGen));
  }

  /** Works through the job and whatever got queued meanwhile. Runs on the worker thread. */
  private void runQueue(Pending first, int myGen) {
    Pending job = first;
    try {
      while (!cleared) {
        run(job.bitmap(), job.flatten(), job.settings());
        Pending next;
        synchronized (queueLock) {
          next = pending;
          pending = null;
        }
        if (next == null) break;
        job = next;
        Bitmap image = job.bitmap();
        update(s -> s.withImage(image).withStatus("Preparing image..."));
      }
    } catch (Throwable e) {
      Log.e(TAG, "OCR failed", e);
      synchronized (queueLock) {
        pending = null;
      }
      String message = e.getMessage() != null ? e.getMessage() : e.toString();
      update(s -> s.withStatus("OCR failed").withError(message));
    } finally {
      boolean clear;
      synchronized (queueLock) {
        clear = generation == myGen;
        if (clear) running = false;
      }
      if (clear) update(s -> s.withBusy(false));
    }
  }

  /** Re-runs OCR on the last image (e.g. after changing settings). */
  public void rerun(OcrSettings settings) {
    Bitmap last = source;
    if (last != null) process(last, false, settings);
  }

  public void clearError() {
    update(s -> s.withError(null));
  }

  public void clearImage() {
    if (isBusy()) return;
    Bitmap last = source;
    if (last != null) stash(last);
    source = null;
    update(s -> s.withImage(null).withText(""));
  }

  /**
   * Drops a bitmap the screen has moved on from. Call after the ImageView has been given
   * {@link UiState#image()}, so a bitmap still on screen is never recycled.
   */
  public void releaseUnused() {
    synchronized (queueLock) {
      Bitmap old = orphan;
      if (old == null) return;
      if (old == source || old == currentState().image() || (pending != null && old == pending.bitmap())) return;
      orphan = null;
      if (!old.isRecycled()) old.recycle();
    }
  }

  private void run(Bitmap bitmap, boolean flatten, OcrSettings settings) throws Exception {
    Mat image = Images.bitmapToBgr(bitmap);
    if (flatten) {
      List<Point> quad = Scanner.findDocument(image);
      if (quad != null) {
        Mat warped = Scanner.warpDocument(image, quad);
        if (warped != null) {
          image.release();
          image = warped;
        }
      }
    }
    Bitmap page = flatten ? Images.bgrToBitmap(image) : bitmap;
    try {
      replaceSource(page);
      Bitmap shown = page;
      update(s -> s.withImage(shown));

      Object lang = settings.autoLanguage() ? "auto" : settings.language();
      List<Object> key = List.of(lang, settings.tier(), settings.detMaxSide());
      if (engine == null || !Objects.equals(engineKey, key)) {
        update(s -> s.withStatus("Loading OCR models..."));
        if (engine != null) engine.close();
        engine = null;
        engine = settings.autoLanguage()
            ? OcrEngine.auto(getApplication(), settings.tier(), settings.detMaxSide())
            : new OcrEngine(getApplication(), settings.language(), settings.tier(), settings.detMaxSide());
        engineKey = key;
      }

      update(s -> s.withStatus("Recognizing text..."));
      OcrResult result = engine.recognize(image, settings.minScore());
      float avg = averageScore(result);
      // A low score usually means the page is upside down. Try once, keep the better read.
      if (avg < UPSIDE_DOWN_RETRY) {
        Mat flipped = new Mat();
        Core.rotate(image, flipped, Core.ROTATE_180);
        OcrResult second = engine.recognize(flipped, settings.minScore());
        float secondAvg = averageScore(second);
        if (secondAvg > avg + 0.05f) {
          result = second;
          avg = secondAvg;
          page = Images.bgrToBitmap(flipped);
          Bitmap turned = page;
          update(s -> s.withImage(turned));
          replaceSource(page);
        }
        flipped.release();
      }
      List<List<Point>> boxes = new ArrayList<>(result.lines().size());
      for (OcrLine line : result.lines()) boxes.add(line.box());
      Bitmap boxed = Images.drawBoxes(page, boxes, BOX_COLOR, Math.max(2f, page.getWidth() / 400f));
      String status = String.format(
          Locale.US, "%d lines recognized (avg confidence %.2f) in %.2fs on CPU, %s tier%s",
          result.lines().size(), avg, result.seconds(), settings.tier(),
          engine.isAuto() && !result.lines().isEmpty() ? "\nAuto language: " + modelCounts(result) : "");
      String text = result.text();
      update(s -> s.withImage(boxed).withText(text).withStatus(status));
    } finally {
      image.release();
    }
  }

  private void replaceSource(Bitmap page) {
    Bitmap previous = source;
    source = page;
    if (previous != null && previous != page) stash(previous);
  }

  private void stash(Bitmap bitmap) {
    synchronized (queueLock) {
      Bitmap old = orphan;
      orphan = bitmap;
      if (old != null && old != bitmap && old != source && old != currentState().image()
          && (pending == null || old != pending.bitmap()) && !old.isRecycled()) {
        old.recycle();
      }
    }
  }

  /** E.g. "Korean 5, multilingual 2 lines": which recognizer won how many lines. */
  private static String modelCounts(OcrResult result) {
    Map<String, Integer> counts = new LinkedHashMap<>();
    for (Language language : OcrEngine.AUTO_LANGUAGES) counts.put(language.model, 0);
    for (OcrLine line : result.lines()) counts.merge(line.language().model, 1, Integer::sum);
    StringBuilder sb = new StringBuilder();
    for (Map.Entry<String, Integer> entry : counts.entrySet()) {
      if (entry.getValue() == 0) continue;
      if (sb.length() > 0) sb.append(", ");
      sb.append(entry.getKey()).append(' ').append(entry.getValue());
    }
    return sb.append(" lines").toString();
  }

  private static float averageScore(OcrResult result) {
    if (result.lines().isEmpty()) return 0f;
    double sum = 0;
    for (OcrLine line : result.lines()) sum += line.score();
    return (float) (sum / result.lines().size());
  }

  @Override
  protected void onCleared() {
    cleared = true;
    // Runs after the current OCR job, so the engine is never closed while in use.
    worker.execute(() -> {
      if (engine != null) engine.close();
      engine = null;
      Bitmap last = source;
      if (last != null) last.recycle();
      source = null;
      synchronized (queueLock) {
        if (pending != null && !pending.bitmap().isRecycled()) pending.bitmap().recycle();
        pending = null;
        if (orphan != null && !orphan.isRecycled()) orphan.recycle();
        orphan = null;
      }
    });
    worker.shutdown();
  }
}
