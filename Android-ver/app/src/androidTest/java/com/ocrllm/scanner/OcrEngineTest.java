package com.ocrllm.scanner;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Log;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.junit.BeforeClass;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;
import org.opencv.core.Point;

/**
 * Runs the Android OCR pipeline on the test pages in androidTest/assets/testimg and compares it
 * with the text the desktop app (PaddleOCR) produced for the same images
 * (androidTest/assets/expected). Run with: gradlew connectedDebugAndroidTest
 */
@RunWith(AndroidJUnit4.class)
public class OcrEngineTest {
  private static final String TAG = "OcrEngineTest";

  private final Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();
  private final AssetManager testAssets = InstrumentationRegistry.getInstrumentation().getContext().getAssets();

  @BeforeClass
  public static void loadOpenCv() {
    assertTrue(OpenCVLoader.initLocal());
  }

  @Test public void koreanMedium() throws Exception { compare(Language.KOREAN, "medium"); }
  @Test public void koreanSmall() throws Exception { compare(Language.KOREAN, "small"); }
  @Test public void koreanTiny() throws Exception { compare(Language.KOREAN, "tiny"); }
  @Test public void multilingualTiny() throws Exception { compare(Language.MULTI, "tiny"); }

  // Russian / German / French pages live in testimg/<language>/ (natural sentences).
  @Test public void russianMedium() throws Exception { compare(Language.RUSSIAN, "medium"); }
  @Test public void russianSmall() throws Exception { compare(Language.RUSSIAN, "small"); }
  @Test public void russianTiny() throws Exception { compare(Language.RUSSIAN, "tiny"); }
  @Test public void germanMedium() throws Exception { compare(Language.GERMAN, "medium"); }
  @Test public void germanSmall() throws Exception { compare(Language.GERMAN, "small"); }
  @Test public void germanTiny() throws Exception { compare(Language.GERMAN, "tiny"); }
  @Test public void frenchMedium() throws Exception { compare(Language.FRENCH, "medium"); }
  @Test public void frenchSmall() throws Exception { compare(Language.FRENCH, "small"); }
  @Test public void frenchTiny() throws Exception { compare(Language.FRENCH, "tiny"); }

  /** Page detection + flattening on the camera-like images, then OCR. */
  @Test
  public void scanCameraPages() throws Exception {
    try (OcrEngine engine = new OcrEngine(app, Language.KOREAN, "small", Images.MAX_SIDE)) {
      Stats stats = new Stats();
      for (Map.Entry<String, Mat> page : images("testimg")) {
        String name = page.getKey();
        if (!name.startsWith("camera_")) {
          page.getValue().release();
          continue;
        }
        Mat image = page.getValue();
        String[] expected = read("expected/quad_" + name + ".txt").trim().split(" ");
        List<Point> quad = Scanner.findDocument(image);
        assertNotNull("page not found in " + name, quad);
        double maxErr = 0;
        for (int i = 0; i < 4; i++) {
          maxErr = Math.max(maxErr, Math.abs(quad.get(i).x - Double.parseDouble(expected[i * 2])));
          maxErr = Math.max(maxErr, Math.abs(quad.get(i).y - Double.parseDouble(expected[i * 2 + 1])));
        }
        assertTrue(name + " corners off by " + maxErr + " px", maxErr < 1.0);

        Mat warped = Scanner.warpDocument(image, quad);
        assertNotNull("warp failed for " + name, warped);
        stats.add(name, engine.recognize(warped, 0.5f), read("expected/scan_korean_small_" + name + ".txt"));
        warped.release();
        image.release();
      }
      stats.check("scan korean small");
    }
  }

  @Test
  public void dictionarySizesMatchModels() throws IOException {
    Object[][] sizes = {
      {"korean_PP-OCRv5_mobile_rec", 11947}, {"eslav_PP-OCRv5_mobile_rec", 519},
      {"latin_PP-OCRv5_mobile_rec", 838},
      {"PP-OCRv6_tiny_rec", 6906}, {"PP-OCRv6_small_rec", 18710},
    };
    for (Object[] entry : sizes) {
      String model = (String) entry[0];
      if (OcrEngine.isModelBundled(app, model)) {
        assertEquals(model, (int) (Integer) entry[1], OcrEngine.loadCharacters(app, model).size());
      }
    }
  }

  /**
   * Auto language on the single-language pages: it should give (nearly) the text of the
   * matching language mode, without being told the language.
   */
  @Test
  public void autoLanguageSinglePages() throws Exception {
    try (OcrEngine engine = OcrEngine.auto(app, "small", Images.MAX_SIDE)) {
      for (Language language : List.of(Language.KOREAN, Language.RUSSIAN, Language.GERMAN, Language.FRENCH)) {
        String lang = language.name().toLowerCase(Locale.US);
        Stats stats = new Stats();
        for (Map.Entry<String, Mat> page : images(language == Language.KOREAN ? "testimg" : "testimg/" + lang)) {
          OcrResult result = engine.recognize(page.getValue(), 0.5f);
          logWinners("auto " + lang + " " + page.getKey(), result);
          stats.add(page.getKey(), result, read("expected/" + lang + "_small_" + page.getKey() + ".txt"));
          page.getValue().release();
        }
        stats.check("auto vs " + lang + " small", AUTO_MAX_CER);
      }
    }
  }

  /**
   * Auto language on the mixed EN/CN/RU/DE/FR pages (app assets/samples/multi_*): compared with
   * the ground truth, it should beat the multilingual model, which can't read the Russian lines.
   */
  @Test
  public void autoLanguageMixedPages() throws Exception {
    List<Samples.Sample> mixed = new ArrayList<>();
    for (Samples.Sample sample : Samples.list(app)) {
      if (sample.language() == Language.MULTI) mixed.add(sample);
    }
    assertEquals(3, mixed.size());
    double[] cer = new double[2];
    String[] modes = {"multilingual", "auto"};
    for (int m = 0; m < 2; m++) {
      try (OcrEngine engine = m == 0
          ? new OcrEngine(app, Language.MULTI, "small", Images.MAX_SIDE)
          : OcrEngine.auto(app, "small", Images.MAX_SIDE)) {
        int edits = 0;
        int chars = 0;
        for (Samples.Sample sample : mixed) {
          String file = sample.path().substring(sample.path().lastIndexOf('/') + 1);
          String name = file.substring(0, file.lastIndexOf('.'));
          Mat image = Images.bitmapToBgr(Samples.load(app, sample));
          List<Point> quad = name.contains("_camera") ? Scanner.findDocument(image) : null;
          if (quad != null) {
            Mat warped = Scanner.warpDocument(image, quad);
            if (warped != null) {
              image.release();
              image = warped;
            }
          }
          OcrResult result = engine.recognize(image, 0.5f);
          image.release();
          logWinners(modes[m] + " " + name, result);
          String truth = read("expected/truth_" + name + ".txt").trim();
          edits += editDistance(result.text().trim(), truth);
          chars += truth.length();
        }
        cer[m] = 100.0 * edits / Math.max(1, chars);
      }
    }
    String summary = String.format(Locale.US, "mixed pages vs truth: multilingual %.2f%%, auto %.2f%% char error",
        cer[0], cer[1]);
    Log.i(TAG, summary);
    System.out.println(summary);
    // Measured: multilingual 11.8%, auto 2.6% (one sign line mixes four scripts).
    assertTrue(summary, cer[1] < cer[0] && cer[1] < 4.0);
  }

  /**
   * Measured: Korean, Russian and German pages identical to their language mode; French 1.4%,
   * where the multilingual model wins some "OEUVRE" lines (the Latin model misreads the
   * ligature too, differently).
   */
  private static final double AUTO_MAX_CER = 2.0;

  private static void logWinners(String label, OcrResult result) {
    StringBuilder sb = new StringBuilder(label).append(':');
    for (OcrLine line : result.lines()) {
      sb.append(String.format(Locale.US, "\n  [%s %.3f] %s", line.language().model, line.score(), line.text()));
    }
    Log.i(TAG, sb.toString());
  }

  /** The Open > Sample images list: every bundled page is listed under a label and decodes. */
  @Test
  public void bundledSamplesDecode() throws IOException {
    List<Samples.Sample> samples = Samples.list(app);
    assertEquals(20, samples.size());
    for (Samples.Sample sample : samples) {
      Bitmap bitmap = Samples.load(app, sample);
      assertTrue(sample.path(), bitmap.getWidth() > 0 && bitmap.getHeight() > 0);
      bitmap.recycle();
    }
  }

  private void compare(Language language, String tier) throws Exception {
    if (!OcrEngine.bundledModels(app).contains("PP-OCRv6_" + tier + "_det")) {
      Log.w(TAG, tier + " tier not bundled, skipping");
      return;
    }
    String lang = language.name().toLowerCase(Locale.US);
    List<Map.Entry<String, Mat>> pages =
        language == Language.KOREAN || language == Language.MULTI ? images("testimg") : images("testimg/" + lang);
    long goldens = Arrays.stream(testAssets.list("expected")).filter(f -> f.startsWith(lang + "_" + tier + "_")).count();
    assertTrue("no test pages for " + lang, !pages.isEmpty());
    assertEquals("test pages vs goldens for " + lang + " " + tier, goldens, pages.size());
    // detMaxSide = 4000 reproduces the desktop pipeline (no downscaling of these pages).
    try (OcrEngine engine = new OcrEngine(app, language, tier, Images.MAX_SIDE)) {
      Stats stats = new Stats();
      for (Map.Entry<String, Mat> page : pages) {
        String name = page.getKey();
        stats.add(name, engine.recognize(page.getValue(), 0.5f), read("expected/" + lang + "_" + tier + "_" + name + ".txt"));
        page.getValue().release();
      }
      stats.check(lang + " " + tier);
    }
  }

  private static final class Stats {
    int pages = 0;
    int identical = 0;
    int edits = 0;
    int chars = 0;
    final List<Double> millis = new ArrayList<>();

    void add(String name, OcrResult result, String expected) {
      pages++;
      millis.add(result.seconds() * 1000);
      String text = result.text();
      if (text.equals(expected)) {
        identical++;
      } else {
        Log.i(TAG, name + " differs from desktop:\n" + text + "\n--- desktop ---\n" + expected);
      }
      edits += editDistance(text, expected);
      chars += expected.length();
    }

    void check(String label) {
      // Floating point differences between CPUs may flip a rare character; allow 1%.
      check(label, 1.0);
    }

    void check(String label, double maxCer) {
      double cer = 100.0 * edits / Math.max(1, chars);
      double mean = millis.stream().mapToDouble(Double::doubleValue).average().orElse(Double.NaN);
      String summary = String.format(
          Locale.US, "%s: %d/%d pages identical to desktop, char diff %.2f%%, mean %.0f ms/page",
          label, identical, pages, cer, mean);
      Log.i(TAG, summary);
      System.out.println(summary);
      assertTrue(summary, cer < maxCer);
    }
  }

  /** PNG pages in {@code dir}, sorted by file name, as (name without .png, BGR image). */
  private List<Map.Entry<String, Mat>> images(String dir) throws IOException {
    String[] files = testAssets.list(dir);
    List<String> pngs = new ArrayList<>();
    for (String file : files) if (file.endsWith(".png")) pngs.add(file);
    pngs.sort(null);
    List<Map.Entry<String, Mat>> out = new ArrayList<>();
    for (String file : pngs) {
      Bitmap bitmap;
      try (InputStream in = testAssets.open(dir + "/" + file)) {
        bitmap = BitmapFactory.decodeStream(in);
      }
      out.add(new AbstractMap.SimpleEntry<>(file.substring(0, file.length() - 4), Images.bitmapToBgr(bitmap)));
    }
    return out;
  }

  private String read(String path) throws IOException {
    // InputStream.readAllBytes() needs API 33; minSdk is 28.
    try (InputStream in = testAssets.open(path)) {
      java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
      byte[] buffer = new byte[8192];
      int n;
      while ((n = in.read(buffer)) > 0) bytes.write(buffer, 0, n);
      return bytes.toString(StandardCharsets.UTF_8.name());
    }
  }

  static int editDistance(String a, String b) {
    int[] x = a.codePoints().toArray();
    int[] y = b.codePoints().toArray();
    int[] prev = new int[y.length + 1];
    for (int j = 0; j <= y.length; j++) prev[j] = j;
    for (int i = 1; i <= x.length; i++) {
      int[] cur = new int[y.length + 1];
      cur[0] = i;
      for (int j = 1; j <= y.length; j++) {
        int sub = prev[j - 1] + (x[i - 1] == y[j - 1] ? 0 : 1);
        cur[j] = Math.min(Math.min(prev[j] + 1, cur[j - 1] + 1), sub);
      }
      prev = cur;
    }
    return prev[y.length];
  }
}
