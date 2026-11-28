package com.ocrllm.scanner;

import android.Manifest;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.view.View;
import android.view.WindowManager;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.PopupMenu;
import android.widget.Spinner;
import android.widget.Toast;
import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.Camera;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.CameraState;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.core.resolutionselector.ResolutionStrategy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.content.ContextCompat;
import androidx.core.content.IntentCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;
import com.google.common.util.concurrent.ListenableFuture;
import com.ocrllm.scanner.databinding.ActivityMainBinding;
import com.ocrllm.scanner.databinding.PanelBinding;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;
import org.opencv.core.Point;

public class MainActivity extends AppCompatActivity {
  private static final String TAG = "OcrScanner";
  private static final long AUTO_CAPTURE_MS = 1200L;
  private static final long CAPTURE_TIMEOUT_MS = 3000L;
  private static final int DETECT_SIDE = 500;
  private static final long DETECT_INTERVAL_MS = 125L;
  private static final double STEADY_TOLERANCE = 0.02;
  private static final String KEY_LANGUAGE = "language";
  private static final String KEY_AUTO_LANGUAGE = "auto_language";
  private static final String KEY_TIER = "tier";
  private static final String KEY_DET_SIDE = "det_side";
  private static final String KEY_MIN_SCORE = "min_score";
  private static final String KEY_FLATTEN = "flatten";
  private static final String KEY_AUTO = "auto_capture";

  private ActivityMainBinding binding;
  private OcrViewModel viewModel;
  private SharedPreferences prefs;

  private ExecutorService cameraExecutor;
  /** Decodes opened / shared images off the UI thread. */
  private final ExecutorService ioExecutor = Executors.newSingleThreadExecutor();
  private ProcessCameraProvider cameraProvider;
  private boolean cameraLive = false;
  private List<String> tiers = new ArrayList<>();
  private String shownText;
  private Bitmap shownBitmap;
  private volatile boolean alive = true;
  private long lastDetectAt = 0L;
  private volatile boolean resetSteady = false;
  private final Object steadyLock = new Object();

  // Read by the analysis thread.
  private volatile boolean flattenEnabled = true;
  private volatile boolean autoCaptureEnabled = false;
  private volatile boolean captureRequested = false;
  private List<Point> anchorQuad;
  private long steadySince = 0L;

  private final ActivityResultLauncher<String> requestCamera =
      registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
        if (granted) {
          startCamera();
        } else {
          binding.stage.hint.setText(R.string.hint_start);
        }
      });

  private final ActivityResultLauncher<PickVisualMediaRequest> pickImage =
      registerForActivityResult(new ActivityResultContracts.PickVisualMedia(), uri -> {
        if (uri != null) openImage(uri);
      });

  /** Any image file (Downloads, cloud drives, ...), via the system file picker. */
  private final ActivityResultLauncher<String[]> openFile =
      registerForActivityResult(new ActivityResultContracts.OpenDocument(), uri -> {
        if (uri != null) openImage(uri);
      });

  private final ActivityResultLauncher<String> saveText =
      registerForActivityResult(new ActivityResultContracts.CreateDocument("text/plain"), uri -> {
        if (uri != null) writeText(uri);
      });

  @Override
  protected void onCreate(Bundle savedInstanceState) {
    super.onCreate(savedInstanceState);
    EdgeToEdge.enable(this);
    if (!OpenCVLoader.initLocal()) throw new IllegalStateException("OpenCV native library failed to load");
    prefs = getSharedPreferences("settings", MODE_PRIVATE);
    viewModel = new ViewModelProvider(this).get(OcrViewModel.class);
    binding = ActivityMainBinding.inflate(getLayoutInflater());
    setContentView(binding.getRoot());
    binding.toolbar.setTitle(getString(R.string.app_name));
    ViewCompat.setOnApplyWindowInsetsListener(binding.getRoot(), (v, insets) -> {
      Insets bars = insets.getInsets(WindowInsetsCompat.Type.systemBars()
          | WindowInsetsCompat.Type.displayCutout() | WindowInsetsCompat.Type.ime());
      v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
      return WindowInsetsCompat.CONSUMED;
    });
    cameraExecutor = Executors.newSingleThreadExecutor();

    setupSettings();
    setupButtons();

    // LiveData delivers only while the activity is at least STARTED.
    viewModel.state().observe(this, this::render);

    if (savedInstanceState == null) handleShareIntent(getIntent());
    if (viewModel.currentState().image() == null) startCamera();
  }

  @Override
  protected void onNewIntent(@NonNull Intent intent) {
    super.onNewIntent(intent);
    handleShareIntent(intent);
  }

  @Override
  protected void onDestroy() {
    alive = false;
    stopCamera();
    cameraExecutor.shutdown();
    ioExecutor.shutdown();
    super.onDestroy();
  }

  // ------------------------------------------------------------------ UI

  private void setupButtons() {
    binding.actions.cameraButton.setOnClickListener(v -> {
      viewModel.clearImage();
      startCamera();
    });
    binding.actions.scanButton.setOnClickListener(v -> capture());
    binding.actions.openButton.setOnClickListener(this::showOpenMenu);
    PanelBinding panel = binding.panel;
    panel.rerunButton.setOnClickListener(v -> viewModel.rerun(currentSettings()));
    panel.copyButton.setOnClickListener(v -> {
      String text = currentText();
      if (OcrEngine.isBlank(text)) {
        Toast.makeText(this, R.string.nothing_to_share, Toast.LENGTH_SHORT).show();
        return;
      }
      ClipboardManager clipboard = getSystemService(ClipboardManager.class);
      clipboard.setPrimaryClip(ClipData.newPlainText("OCR text", text));
      Toast.makeText(this, R.string.copied, Toast.LENGTH_SHORT).show();
    });
    panel.shareButton.setOnClickListener(v -> {
      String text = currentText();
      if (text.isEmpty()) {
        Toast.makeText(this, R.string.nothing_to_share, Toast.LENGTH_SHORT).show();
        return;
      }
      Intent send = new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text);
      startActivity(Intent.createChooser(send, getString(R.string.share)));
    });
    panel.saveButton.setOnClickListener(v -> saveText.launch("ocr.txt"));
  }

  private void setupSettings() {
    PanelBinding panel = binding.panel;
    tiers = OcrEngine.bundledTiers(this);
    if (tiers.isEmpty()) {
      showError("No OCR models are bundled in this APK. Rebuild it with the models folder available.");
    }

    List<String> languages = new ArrayList<>();
    for (Language language : Language.values()) languages.add(language.label);
    bindSpinner(panel.languageSpinner, languages, KEY_LANGUAGE, Language.KOREAN.ordinal());
    // Auto mode reads every line with each recognizer, so the Language choice is not used.
    panel.autoLanguageSwitch.setChecked(prefs.getBoolean(KEY_AUTO_LANGUAGE, false));
    panel.languageSpinner.setEnabled(!panel.autoLanguageSwitch.isChecked());
    panel.autoLanguageSwitch.setOnCheckedChangeListener((button, checked) -> {
      prefs.edit().putBoolean(KEY_AUTO_LANGUAGE, checked).apply();
      panel.languageSpinner.setEnabled(!checked);
    });
    // small: about 3x faster than medium on phone CPUs, and usually the same text.
    bindSpinner(panel.tierSpinner, tiers, KEY_TIER, Math.max(0, tiers.indexOf("small")));
    List<String> sides = new ArrayList<>();
    for (int side : OcrEngine.DET_SIDES) {
      sides.add(side == Images.MAX_SIDE ? side + " px (same as desktop)" : side + " px");
    }
    bindSpinner(panel.detSideSpinner, sides, KEY_DET_SIDE, OcrEngine.DET_SIDES.indexOf(OcrEngine.DEFAULT_DET_SIDE));

    panel.minScoreSlider.setValue(prefs.getFloat(KEY_MIN_SCORE, 0.5f));
    updateMinScoreLabel();
    panel.minScoreSlider.addOnChangeListener((slider, value, fromUser) -> {
      prefs.edit().putFloat(KEY_MIN_SCORE, value).apply();
      updateMinScoreLabel();
    });

    panel.flattenSwitch.setChecked(prefs.getBoolean(KEY_FLATTEN, true));
    panel.autoSwitch.setChecked(prefs.getBoolean(KEY_AUTO, false));
    flattenEnabled = panel.flattenSwitch.isChecked();
    autoCaptureEnabled = panel.autoSwitch.isChecked();
    panel.flattenSwitch.setOnCheckedChangeListener((button, checked) -> {
      flattenEnabled = checked;
      prefs.edit().putBoolean(KEY_FLATTEN, checked).apply();
      if (!checked) binding.stage.overlay.show(null, 1, 1, false);
    });
    panel.autoSwitch.setOnCheckedChangeListener((button, checked) -> {
      autoCaptureEnabled = checked;
      prefs.edit().putBoolean(KEY_AUTO, checked).apply();
    });
  }

  private void bindSpinner(Spinner spinner, List<String> items, String key, int defaultPosition) {
    spinner.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items));
    int saved = prefs.getInt(key, defaultPosition);
    int fallback = Math.max(0, Math.min(defaultPosition, Math.max(0, items.size() - 1)));
    spinner.setSelection(saved >= 0 && saved < items.size() ? saved : fallback);
    spinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
      @Override
      public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
        prefs.edit().putInt(key, position).apply();
      }

      @Override
      public void onNothingSelected(AdapterView<?> parent) {}
    });
  }

  private void updateMinScoreLabel() {
    binding.panel.minScoreLabel.setText(String.format(
        Locale.US, "%s: %.2f", getString(R.string.min_confidence), binding.panel.minScoreSlider.getValue()));
  }

  private OcrSettings currentSettings() {
    PanelBinding panel = binding.panel;
    int tierPos = panel.tierSpinner.getSelectedItemPosition();
    String tier = tierPos >= 0 && tierPos < tiers.size() ? tiers.get(tierPos) : (tiers.isEmpty() ? "tiny" : tiers.get(0));
    return new OcrSettings(
        Language.values()[panel.languageSpinner.getSelectedItemPosition()],
        panel.autoLanguageSwitch.isChecked(),
        tier,
        OcrEngine.DET_SIDES.get(panel.detSideSpinner.getSelectedItemPosition()),
        panel.minScoreSlider.getValue());
  }

  private String currentText() {
    CharSequence text = binding.panel.resultText.getText();
    return text == null ? "" : text.toString();
  }

  private void render(UiState state) {
    if (!alive || isDestroyed()) return;
    var stage = binding.stage;
    boolean showImage = state.image() != null;
    setVisible(stage.resultImage, showImage);
    if (state.image() != shownBitmap) {
      Bitmap previous = shownBitmap;
      shownBitmap = state.image();
      stage.resultImage.setImageBitmap(state.image());
      if (previous != null && previous != state.image() && !previous.isRecycled() && !viewModel.retains(previous)) {
        previous.recycle();
      }
    }
    viewModel.releaseUnused();
    setVisible(stage.preview, !showImage);
    setVisible(stage.overlay, !showImage);
    setVisible(stage.hint, !showImage && !cameraLive);
    setVisible(stage.progress, state.busy());
    if (!state.status().isEmpty()) binding.actions.status.setText(state.status());
    if (!state.text().equals(shownText)) {
      shownText = state.text();
      binding.panel.resultText.setText(state.text());
    }
    binding.actions.scanButton.setEnabled(cameraLive && !state.busy() && !showImage);
    binding.panel.rerunButton.setEnabled(viewModel.hasImage() && !state.busy());
    if (cameraLive || state.busy()) {
      getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    } else {
      getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    if (state.error() != null) {
      viewModel.clearError();
      showError(state.error());
    }
  }

  private static void setVisible(View view, boolean visible) {
    view.setVisibility(visible ? View.VISIBLE : View.GONE);
  }

  private void showError(String message) {
    new MaterialAlertDialogBuilder(this)
        .setTitle(R.string.ocr_error)
        .setMessage(message)
        .setPositiveButton(android.R.string.ok, null)
        .show();
  }

  // -------------------------------------------------------------- input

  private void handleShareIntent(Intent intent) {
    if (intent == null || !Intent.ACTION_SEND.equals(intent.getAction())) return;
    String type = intent.getType();
    if (type == null || !type.startsWith("image/")) return;
    Uri uri = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri.class);
    if (uri != null) openImage(uri);
  }

  /** Open: photos (system photo picker), any image file, or a bundled sample. */
  private void showOpenMenu(View anchor) {
    PopupMenu menu = new PopupMenu(this, anchor);
    menu.getMenu().add(0, 1, 0, R.string.open_photos);
    menu.getMenu().add(0, 2, 1, R.string.open_files);
    menu.getMenu().add(0, 3, 2, R.string.open_samples);
    menu.setOnMenuItemClickListener(item -> {
      switch (item.getItemId()) {
        case 1:
          pickImage.launch(new PickVisualMediaRequest.Builder()
              .setMediaType(ActivityResultContracts.PickVisualMedia.ImageOnly.INSTANCE)
              .build());
          return true;
        case 2:
          openFile.launch(new String[] {"image/*"});
          return true;
        case 3:
          showSamples();
          return true;
        default:
          return false;
      }
    });
    menu.show();
  }

  /**
   * Lists the bundled sample pages. Picking one also selects the language that reads it,
   * unless auto language is on.
   */
  private void showSamples() {
    List<Samples.Sample> samples;
    try {
      samples = Samples.list(this);
    } catch (Exception e) {
      showError("Cannot list samples:\n" + e.getMessage());
      return;
    }
    if (samples.isEmpty()) {
      Toast.makeText(this, R.string.no_samples, Toast.LENGTH_SHORT).show();
      return;
    }
    String[] labels = new String[samples.size()];
    for (int i = 0; i < labels.length; i++) labels[i] = samples.get(i).label();
    new MaterialAlertDialogBuilder(this)
        .setTitle(R.string.open_samples)
        .setItems(labels, (dialog, which) -> {
          Samples.Sample sample = samples.get(which);
          Spinner languages = binding.panel.languageSpinner;
          if (!binding.panel.autoLanguageSwitch.isChecked()
              && languages.getSelectedItemPosition() != sample.language().ordinal()) {
            languages.setSelection(sample.language().ordinal());
            Toast.makeText(this, getString(R.string.language) + ": " + sample.language().label,
                Toast.LENGTH_SHORT).show();
          }
          loadImage(() -> Samples.load(this, sample));
        })
        .setNegativeButton(android.R.string.cancel, null)
        .show();
  }

  private void openImage(Uri uri) {
    loadImage(() -> Images.decode(this, uri));
  }

  /** Decodes off the UI thread, then runs OCR on the image. */
  private void loadImage(Callable<Bitmap> decode) {
    ioExecutor.execute(() -> {
      Bitmap bitmap;
      try {
        bitmap = decode.call();
      } catch (Exception e) {
        runOnUiThread(() -> {
          if (alive && !isDestroyed()) showError("Cannot read image:\n" + e.getMessage());
        });
        return;
      }
      runOnUiThread(() -> {
        if (!alive || isDestroyed()) {
          bitmap.recycle();
          return;
        }
        stopCamera();
        viewModel.process(bitmap, flattenEnabled, currentSettings());
      });
    });
  }

  private void writeText(Uri uri) {
    try (OutputStream out = getContentResolver().openOutputStream(uri)) {
      if (out != null) out.write(currentText().getBytes(StandardCharsets.UTF_8));
      Toast.makeText(this, R.string.saved, Toast.LENGTH_SHORT).show();
    } catch (Exception e) {
      showError("Cannot save:\n" + e.getMessage());
    }
  }

  // ------------------------------------------------------------- camera

  private void startCamera() {
    if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
      requestCamera.launch(Manifest.permission.CAMERA);
      return;
    }
    ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
    future.addListener(() -> {
      if (!alive || isDestroyed()) return;
      ProcessCameraProvider provider;
      try {
        provider = future.get();
      } catch (Exception e) {
        Log.e(TAG, "Camera unavailable", e);
        binding.stage.hint.setText(R.string.hint_no_camera);
        return;
      }
      cameraProvider = provider;
      if (viewModel.currentState().image() != null) return; // an image arrived meanwhile
      CameraSelector selector = null;
      for (CameraSelector candidate : Arrays.asList(
          CameraSelector.DEFAULT_BACK_CAMERA, CameraSelector.DEFAULT_FRONT_CAMERA)) {
        try {
          if (provider.hasCamera(candidate)) {
            selector = candidate;
            break;
          }
        } catch (Exception ignored) {
          // Treated as "no such camera".
        }
      }
      if (selector == null) {
        binding.stage.hint.setText(R.string.hint_no_camera);
        render(viewModel.currentState());
        return;
      }
      // Only Preview + ImageAnalysis: a combination every device supports. Like the desktop
      // app, Scan takes the next analysis frame instead of using ImageCapture, which some
      // phones fail with "Camera is closed" when three streams run at once.
      ResolutionSelector frameSize = resolution(new Size(1280, 960));
      Preview preview = new Preview.Builder().setResolutionSelector(frameSize).build();
      preview.setSurfaceProvider(binding.stage.preview.getSurfaceProvider());
      ImageAnalysis analysis = new ImageAnalysis.Builder()
          .setResolutionSelector(frameSize)
          .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
          .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
          .build();
      analysis.setAnalyzer(cameraExecutor, this::analyze);
      try {
        provider.unbindAll();
        Camera camera = provider.bindToLifecycle(this, selector, preview, analysis);
        camera.getCameraInfo().getCameraState().observe(this, state -> {
          CameraState.StateError error = state.getError();
          if (error != null) {
            Log.e(TAG, "Camera error " + error.getCode(), error.getCause());
            binding.actions.status.setText(cameraErrorMessage(error.getCode()));
          }
        });
        cameraLive = true;
        captureRequested = false;
        synchronized (steadyLock) {
          anchorQuad = null;
          steadySince = 0L;
        }
        binding.actions.status.setText(R.string.status_ready);
      } catch (Exception e) {
        Log.e(TAG, "Camera bind failed", e);
        binding.stage.hint.setText(R.string.hint_no_camera);
        binding.actions.status.setText("Cannot open the camera: " + e.getMessage());
      }
      render(viewModel.currentState());
    }, ContextCompat.getMainExecutor(this));
  }

  private static String cameraErrorMessage(int code) {
    switch (code) {
      case CameraState.ERROR_CAMERA_IN_USE:
      case CameraState.ERROR_MAX_CAMERAS_IN_USE:
        return "Camera is in use by another app. Close it, then tap Camera.";
      case CameraState.ERROR_CAMERA_DISABLED:
        return "Camera is disabled on this device (policy).";
      case CameraState.ERROR_DO_NOT_DISTURB_MODE_ENABLED:
        return "Camera is blocked by Do Not Disturb.";
      default:
        return "Camera error (" + code + "). Tap Camera to restart it.";
    }
  }

  private static ResolutionSelector resolution(Size target) {
    return new ResolutionSelector.Builder()
        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
        .setResolutionStrategy(
            new ResolutionStrategy(target, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
        .build();
  }

  private void stopCamera() {
    if (cameraProvider != null) cameraProvider.unbindAll();
    cameraLive = false;
    captureRequested = false;
    binding.stage.overlay.show(null, 1, 1, false);
  }

  /** Scan: the analyzer hands over the next full-resolution frame. */
  private void capture() {
    if (!cameraLive || captureRequested || viewModel.isBusy()) return;
    captureRequested = true;
    binding.actions.scanButton.setEnabled(false);
    binding.actions.status.setText("Capturing...");
    binding.getRoot().postDelayed(() -> {
      if (captureRequested) { // no frame arrived
        captureRequested = false;
        binding.actions.status.setText("The camera is not sending frames. Tap Camera to restart it.");
        render(viewModel.currentState());
      }
    }, CAPTURE_TIMEOUT_MS);
  }

  /** Grabs frames for Scan, and runs live page detection for the outline and auto-capture. */
  private void analyze(ImageProxy proxy) {
    try (proxy) {
      if (!alive) return;
      int rotation = proxy.getImageInfo().getRotationDegrees();
      if (captureRequested) {
        Bitmap frame = Images.limit(rotate(proxy.toBitmap(), rotation), Images.MAX_SIDE);
        runOnUiThread(() -> {
          if (!alive || isDestroyed() || !captureRequested) {
            if (!frame.isRecycled()) frame.recycle();
            return;
          }
          captureRequested = false;
          stopCamera();
          viewModel.process(frame, flattenEnabled, currentSettings());
        });
        return;
      }
      if (!flattenEnabled) return;
      long now = SystemClock.elapsedRealtime();
      if (now - lastDetectAt < DETECT_INTERVAL_MS) return;
      lastDetectAt = now;
      Bitmap small = Images.limit(rotate(proxy.toBitmap(), rotation), DETECT_SIDE);
      Mat bgr = Images.bitmapToBgr(small);
      if (!small.isRecycled()) small.recycle();
      List<Point> quad = Scanner.findDocument(bgr);
      int frameW = bgr.cols();
      int frameH = bgr.rows();
      bgr.release();
      boolean[] steady = updateSteady(quad, frameW, frameH, now);
      boolean hot = steady[0];
      boolean fire = steady[1];
      runOnUiThread(() -> {
        if (!alive || isDestroyed() || !cameraLive) return;
        binding.stage.overlay.show(quad, frameW, frameH, hot);
        if (fire && !viewModel.isBusy() && !captureRequested) {
          resetSteady = true;
          capture();
        }
      });
    }
  }

  /**
   * Steadiness is tracked only on the analyzer thread. Returns {outline highlighted,
   * auto-capture now}.
   */
  private boolean[] updateSteady(List<Point> quad, int frameW, int frameH, long now) {
    synchronized (steadyLock) {
      if (resetSteady) {
        anchorQuad = null;
        steadySince = 0L;
        resetSteady = false;
      }
      if (quad == null) {
        anchorQuad = null;
        steadySince = 0L;
        return new boolean[] {false, false};
      }
      double tol = STEADY_TOLERANCE * Math.max(frameW, frameH);
      if (anchorQuad == null || drift(quad, anchorQuad) > tol) {
        anchorQuad = quad;
        steadySince = now;
      }
      long steadyMs = now - steadySince;
      return new boolean[] {steadyMs >= AUTO_CAPTURE_MS / 2, autoCaptureEnabled && steadyMs >= AUTO_CAPTURE_MS};
    }
  }

  /** Largest corner movement, comparing x and y coordinates sorted independently (as on desktop). */
  private static double drift(List<Point> a, List<Point> b) {
    int n = a.size();
    double[] ax = new double[n];
    double[] bx = new double[n];
    double[] ay = new double[n];
    double[] by = new double[n];
    for (int i = 0; i < n; i++) {
      ax[i] = a.get(i).x;
      bx[i] = b.get(i).x;
      ay[i] = a.get(i).y;
      by[i] = b.get(i).y;
    }
    Arrays.sort(ax);
    Arrays.sort(bx);
    Arrays.sort(ay);
    Arrays.sort(by);
    double max = Double.NEGATIVE_INFINITY;
    for (int i = 0; i < n; i++) {
      max = Math.max(max, Math.max(Math.abs(ax[i] - bx[i]), Math.abs(ay[i] - by[i])));
    }
    return max;
  }

  private static Bitmap rotate(Bitmap bitmap, int degrees) {
    if (degrees == 0) return bitmap;
    Matrix matrix = new Matrix();
    matrix.postRotate(degrees);
    Bitmap turned = Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
    if (turned != bitmap) bitmap.recycle();
    return turned;
  }
}
