package com.ocrllm.scanner;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtSession;
import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.os.SystemClock;
import java.io.BufferedReader;
import java.io.Closeable;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;

/**
 * OCR engine: PP-OCRv6 text detection + recognition on ONNX Runtime.
 *
 * <p>Port of the original Python (PaddleX) OCR engine. It reproduces PaddleX's OCR pipeline step
 * by step (DB post-processing, Clipper unclip, crop, batched CTC recognition), so the same
 * image gives the same text as the desktop app. See {@link Language} for which recognizer each
 * language uses.
 */
public final class OcrEngine implements Closeable {
  public static final List<String> TIERS = List.of("medium", "small", "tiny");

  /** Detector input is scaled down so its longest side is at most this (the desktop uses 4000). */
  public static final List<Integer> DET_SIDES = List.of(960, 1280, 1920, 2560, 4000);

  public static final int DEFAULT_DET_SIDE = 1920;

  private static final String MODELS_DIR = "models";

  /**
   * Languages whose recognizers auto mode runs, one per distinct model (German stands for the
   * Latin model it shares with French). On ties the earlier one wins.
   */
  public static final List<Language> AUTO_LANGUAGES =
      List.of(Language.KOREAN, Language.MULTI, Language.GERMAN, Language.RUSSIAN);

  /** The selected language, or null in auto mode. */
  public final Language language;
  public final String tier;
  public final String detModel;

  /** One recognizer: the language it stands for, its model and session. */
  private record Reader(Language language, String model, OrtSession session, TextRecognizer recognizer) {}

  private final OrtEnvironment env = OrtEnvironment.getEnvironment();
  private final OrtSession detSession;
  private final TextDetector detector;
  private final List<Reader> readers = new ArrayList<>();

  /** One recognition language. */
  public OcrEngine(Context context, Language language, String tier, int detMaxSide)
      throws IOException, OrtException {
    this(context, language, tier, detMaxSide, List.of(language));
  }

  /**
   * Auto mode: every text line is read by each recognizer in {@link #AUTO_LANGUAGES} that is
   * bundled, and the reading with the highest confidence is kept.
   */
  public static OcrEngine auto(Context context, String tier, int detMaxSide) throws IOException, OrtException {
    List<Language> bundled = new ArrayList<>();
    for (Language language : AUTO_LANGUAGES) {
      if (isModelBundled(context, recModel(language, tier))) bundled.add(language);
    }
    if (bundled.isEmpty()) throw new IllegalArgumentException("No recognizer is bundled in this APK");
    return new OcrEngine(context, null, tier, detMaxSide, bundled);
  }

  private OcrEngine(Context context, Language language, String tier, int detMaxSide, List<Language> languages)
      throws IOException, OrtException {
    if (!TIERS.contains(tier)) throw new IllegalArgumentException("Unknown tier: " + tier);
    this.language = language;
    this.tier = tier;
    this.detModel = "PP-OCRv6_" + tier + "_det";

    Context app = context.getApplicationContext();
    List<String> needed = new ArrayList<>(List.of(detModel));
    for (Language lang : languages) needed.add(recModel(lang, tier));
    for (String name : needed) {
      if (!isModelBundled(app, name)) {
        throw new IllegalArgumentException("Model " + name + " is not bundled in this APK");
      }
    }
    detSession = createSession(app, detModel);
    try {
      for (Language lang : languages) {
        String model = recModel(lang, tier);
        OrtSession session = createSession(app, model);
        readers.add(new Reader(lang, model, session, new TextRecognizer(env, session, loadCharacters(app, model))));
      }
    } catch (OrtException | IOException | RuntimeException e) {
      close();
      throw e;
    }
    detector = new TextDetector(env, detSession, detMaxSide);
    warmup();
  }

  /** Recognizer model of {@code language} for {@code tier}. */
  public static String recModel(Language language, String tier) {
    return language.recModel != null ? language.recModel : "PP-OCRv6_" + tier + "_rec";
  }

  /** True when this engine picks the language per line. */
  public boolean isAuto() {
    return language == null;
  }

  /** First inference compiles kernels. Do it while the status still says "loading". */
  private void warmup() {
    Mat tiny = Mat.zeros(64, 64, CvType.CV_8UC3);
    try {
      recognize(tiny, 0.99f);
    } catch (Exception ignored) {
      // Only a warm-up; real errors show on the first real page.
    } finally {
      tiny.release();
    }
  }

  public OcrResult recognize(Mat imageBgr, float minScore) throws OrtException {
    long start = SystemClock.elapsedRealtimeNanos();
    List<List<Point>> boxes = detector.detect(imageBgr);
    List<List<TextRecognizer.Recognition>> perReader = readAll(imageBgr, boxes);
    int[] chosen = chooseReaders(perReader, boxes.size());
    List<OcrLine> lines = new ArrayList<>();
    for (int i = 0; i < boxes.size(); i++) {
      if (chosen[i] < 0) continue;
      TextRecognizer.Recognition rec = perReader.get(chosen[i]).get(i);
      if (rec.score() >= minScore && !isBlank(rec.text())) {
        lines.add(new OcrLine(rec.text(), rec.score(), boxes.get(i), readers.get(chosen[i]).language()));
      }
    }
    double seconds = (SystemClock.elapsedRealtimeNanos() - start) / 1e9;
    return new OcrResult(readingOrder(lines), seconds);
  }

  /** Each reader's recognition of every box: result[reader][box]. */
  List<List<TextRecognizer.Recognition>> readAll(Mat imageBgr, List<List<Point>> boxes) throws OrtException {
    List<Mat> crops = new ArrayList<>(boxes.size());
    try {
      for (List<Point> box : boxes) crops.add(TextRecognizer.cropTextLine(imageBgr, box));
      List<List<TextRecognizer.Recognition>> out = new ArrayList<>(readers.size());
      for (Reader reader : readers) out.add(reader.recognizer().recognize(crops));
      return out;
    } finally {
      for (Mat crop : crops) crop.release();
    }
  }

  /**
   * A reader within this fraction of the best line score still wins the line when it is the
   * reader that won most lines of the page (pages are mostly one language).
   */
  private static final double PAGE_MARGIN = 0.08;

  /**
   * Picks a reader per line (index into {@link #readers}, or -1 when none read anything).
   *
   * <p>Confidence alone can't compare recognizers: one that can't read a script outputs blanks
   * there, confidently, and keeps only the digits or Latin words it knows, with a high mean
   * score. So a line's score is the sum of its characters' confidences ({@link #lineScore}): the
   * reader that reads more of the line wins. Then, on near ties (Cyrillic read as look-alike
   * Latin letters, one Chinese character read as Hangul), the page's main reader wins.
   * Tuned on the test pages: picks the right recognizer on every Korean, Russian and German line.
   */
  private int[] chooseReaders(List<List<TextRecognizer.Recognition>> perReader, int count) {
    int[] best = new int[count];
    double[][] scores = new double[readers.size()][count];
    int[] wins = new int[readers.size()];
    for (int i = 0; i < count; i++) {
      best[i] = -1;
      for (int r = 0; r < readers.size(); r++) {
        scores[r][i] = lineScore(perReader.get(r).get(i));
        if (scores[r][i] > 0 && (best[i] < 0 || scores[r][i] > scores[best[i]][i])) best[i] = r;
      }
      if (best[i] >= 0) wins[best[i]]++;
    }
    int main = 0;
    for (int r = 1; r < readers.size(); r++) if (wins[r] > wins[main]) main = r;
    for (int i = 0; i < count; i++) {
      if (best[i] >= 0 && scores[main][i] > 0 && scores[main][i] >= (1 - PAGE_MARGIN) * scores[best[i]][i]) {
        best[i] = main;
      }
    }
    return best;
  }

  /**
   * Sum of the confidences of the characters read, spaces excluded. Hangul and CJK characters
   * count twice, as they are about twice as wide as Latin letters and digits.
   */
  static double lineScore(TextRecognizer.Recognition rec) {
    int width = 0;
    String text = rec.text();
    for (int i = 0; i < text.length(); ) {
      int c = text.codePointAt(i);
      i += Character.charCount(c);
      if (Character.isWhitespace(c) || Character.isSpaceChar(c)) continue;
      width += isWide(c) ? 2 : 1;
    }
    return rec.score() * width;
  }

  /** Hangul, CJK ideographs and symbols, kana, full-width forms. */
  private static boolean isWide(int c) {
    return (c >= 0x1100 && c <= 0x11FF) || (c >= 0x3000 && c <= 0x9FFF)
        || (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFFEF);
  }

  @Override
  public void close() {
    List<OrtSession> sessions = new ArrayList<>();
    sessions.add(detSession);
    for (Reader reader : readers) sessions.add(reader.session());
    for (OrtSession session : sessions) {
      try {
        session.close();
      } catch (OrtException ignored) {
        // Closing twice or after a native failure: nothing left to free.
      }
    }
  }

  // ONNX Runtime's CPU provider. (The XNNPACK provider crashes on these models, and
  // NNAPI can't run their dynamic input shapes, so neither is offered.)
  private OrtSession createSession(Context context, String name) throws IOException, OrtException {
    try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
      options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
      // Big cores only on typical big.LITTLE phones.
      options.setIntraOpNumThreads(Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
      // Hide harmless warnings (unused initializers in the converted models).
      options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR);
      return env.createSession(mapModel(context, name), options);
    }
  }

  /** Models packed into the APK (src/main/assets/models). */
  public static Set<String> bundledModels(Context context) {
    try {
      String[] names = context.getAssets().list(MODELS_DIR);
      return names == null ? Collections.emptySet() : new HashSet<>(Arrays.asList(names));
    } catch (IOException e) {
      return Collections.emptySet();
    }
  }

  public static boolean isModelBundled(Context context, String name) {
    return bundledModels(context).contains(name);
  }

  /** Tiers whose detector (and multilingual recognizer) are bundled. */
  public static List<String> bundledTiers(Context context) {
    Set<String> models = bundledModels(context);
    List<String> tiers = new ArrayList<>();
    for (String tier : TIERS) {
      if (models.contains("PP-OCRv6_" + tier + "_det")) tiers.add(tier);
    }
    return tiers;
  }

  /** Memory-maps the (uncompressed) ONNX file straight from the APK. */
  private static ByteBuffer mapModel(Context context, String name) throws IOException {
    try (AssetFileDescriptor fd = context.getAssets().openFd(MODELS_DIR + "/" + name + "/inference.onnx");
        FileInputStream in = new FileInputStream(fd.getFileDescriptor());
        FileChannel channel = in.getChannel()) {
      return channel.map(FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getDeclaredLength());
    }
  }

  private static final Map<String, List<String>> characterCache = new HashMap<>();

  /**
   * CTC character table: "blank" + PostProcess.character_dict from inference.yml + " ".
   * The dictionary is a YAML list of plain or single-quoted scalars, one per line.
   */
  public static List<String> loadCharacters(Context context, String name) throws IOException {
    synchronized (characterCache) {
      List<String> cached = characterCache.get(name);
      if (cached != null) return cached;
    }
    List<String> chars = new ArrayList<>();
    chars.add("blank");
    String path = MODELS_DIR + "/" + name + "/inference.yml";
    try (BufferedReader reader = new BufferedReader(
        new InputStreamReader(context.getAssets().open(path), StandardCharsets.UTF_8))) {
      boolean inDict = false;
      String line;
      while ((line = reader.readLine()) != null) {
        if (!inDict) {
          inDict = line.trim().equals("character_dict:");
          continue;
        }
        if (!line.startsWith("  - ")) break;
        String value = line.substring(4);
        if (value.length() >= 2 && value.charAt(0) == '\'' && value.charAt(value.length() - 1) == '\'') {
          value = value.substring(1, value.length() - 1).replace("''", "'");
        }
        chars.add(value);
      }
    }
    if (chars.size() <= 1) throw new IllegalStateException("No character_dict in " + path);
    chars.add(" ");
    List<String> result = Collections.unmodifiableList(chars);
    synchronized (characterCache) {
      characterCache.put(name, result);
    }
    return result;
  }

  /** Sort lines top-to-bottom, then left-to-right within the same row (as on desktop). */
  public static List<OcrLine> readingOrder(List<OcrLine> lines) {
    if (lines.isEmpty()) return lines;
    double[] heights = new double[lines.size()];
    for (int i = 0; i < lines.size(); i++) {
      List<Point> box = lines.get(i).box();
      double top = Double.POSITIVE_INFINITY;
      double bottom = Double.NEGATIVE_INFINITY;
      for (Point p : box) {
        top = Math.min(top, p.y);
        bottom = Math.max(bottom, p.y);
      }
      heights[i] = Math.max(1.0, bottom - top);
    }
    Arrays.sort(heights);
    int mid = heights.length / 2;
    double median = heights.length % 2 == 1 ? heights[mid] : (heights[mid - 1] + heights[mid]) / 2;
    double rowTol = median * 0.5;

    List<OcrLine> ordered = new ArrayList<>(lines);
    ordered.sort(Comparator.comparingDouble(OcrEngine::meanY).thenComparingDouble(OcrEngine::minX));
    List<List<OcrLine>> rows = new ArrayList<>();
    for (OcrLine line : ordered) {
      List<OcrLine> row = rows.isEmpty() ? null : rows.get(rows.size() - 1);
      if (row != null && Math.abs(meanY(row.get(0)) - meanY(line)) <= rowTol) {
        row.add(line);
      } else {
        row = new ArrayList<>();
        row.add(line);
        rows.add(row);
      }
    }
    List<OcrLine> out = new ArrayList<>(lines.size());
    for (List<OcrLine> row : rows) {
      row.sort(Comparator.comparingDouble(OcrEngine::minX));
      out.addAll(row);
    }
    return out;
  }

  /** Blank as Kotlin defines it: also counts no-break spaces, which String.isBlank() does not. */
  static boolean isBlank(String s) {
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      if (!Character.isWhitespace(c) && !Character.isSpaceChar(c)) return false;
    }
    return true;
  }

  private static double meanY(OcrLine line) {
    double sum = 0;
    for (Point p : line.box()) sum += p.y;
    return sum / line.box().size();
  }

  private static double minX(OcrLine line) {
    double min = Double.POSITIVE_INFINITY;
    for (Point p : line.box()) min = Math.min(min, p.x);
    return min;
  }
}
