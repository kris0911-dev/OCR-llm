# PP-OCRv6 Scanner: Android version

Android app for PP-OCRv6 text recognition. It uses the same PP-OCRv6, Korean, East Slavic and Latin models and the same
pipeline, and it runs fully offline on the phone with
[ONNX Runtime](https://onnxruntime.ai) and OpenCV. Written in Java, built with Android Studio.

## Features
- **Camera scan**: live preview with page-edge detection, perspective flattening, and optional
  auto-capture when the page holds still. Tap **Scan** to capture.
- **Image input**: **Open** > **Photos** (system photo picker), **Files** (any image file, e.g. in
  Downloads or a cloud drive), or **Sample images** (20 bundled test pages: Korean, Russian, German,
  French, and mixed EN/CN/RU/DE/FR; picking one also selects the language that reads it, unless
  auto language is on). Or **Share** an image to the app from any other app.
- **Korean, Russian, German and French** modes (the PP-OCRv6 detector with PaddleOCR's dedicated Korean,
  East Slavic and Latin recognizers), plus the PP-OCRv6 multilingual model for Chinese, English, Japanese
  and Latin-script languages.
- **Auto-detect language per line** (optional switch under Language): every text line is read by the
  Korean, multilingual, Latin and East Slavic recognizers, and the best reading is kept, so mixed pages
  (e.g. Chinese and Russian lines together) come out right. The status line shows how many lines each
  recognizer won. Recognition takes about 3-4x longer.
- Model tier (medium / small / tiny) and detection size are selectable. Inference runs on the CPU
  (ONNX Runtime). The XNNPACK and NNAPI accelerators were tried: XNNPACK crashes on these models,
  and NNAPI can't run their dynamic input shapes.
- Text boxes are drawn on the image. Text comes out in reading order and can be edited, copied, shared, or saved as UTF-8 `.txt`.
- Settings are remembered. Portrait and landscape/tablet layouts.

## Install the prebuilt APK
`release/PP-OCRv6-Scanner.apk` (about 360 MB; Android 9+, arm64 phones and x86_64 emulators; stored with Git LFS).
Most of the size is the bundled models, so it works offline. Build with `-PocrTiers=small,tiny` for an APK about 130 MB smaller.
```powershell
adb install -r release\PP-OCRv6-Scanner.apk
```
Or copy the file to the phone and open it (allow "Install unknown apps" for your file manager).
The APK is signed with a local debug key, so it installs directly. Use your own key before publishing it to a store.

## Build with Android Studio
Toolchain: Android Gradle Plugin 8.7.3, Gradle 8.9, compile/target SDK 35 (build-tools 34.0.0),
**JDK 17 or 21**, Android Studio **Ladybug (2024.2.1) or newer**.

1. Clone with **Git LFS** (`git lfs install` first): the models are in `app/src/main/assets/models`, so the
   project is self-contained.
2. **File > Open** the `Android-ver` folder and let Gradle sync.
   Gradle 8.9 cannot run on Java 23 or newer. Ladybug bundles Java 21 and works as is; newer Android
   Studio versions bundle Java 25, so set **Settings > Build, Execution, Deployment > Build Tools >
   Gradle > Gradle JDK** to a JDK 17 or 21 first, or the sync fails.
3. Run on a device, or **Build > Generate App Bundles or APKs > Build APK(s)**.

Each model folder holds `inference.onnx` (weights) and `inference.yml` (character dictionary); Gradle
packs them into the APK as ordinary assets (kept uncompressed so ONNX Runtime can map them).
Options in `gradle.properties` (or `-P` on the command line):

| property | default | meaning |
|---|---|---|
| `ocrTiers` | `medium,small,tiny` | detector tiers to bundle. `small,tiny` makes the APK about 140 MB smaller. Run `clean` after changing it |
| `nexusUrl` | `http://localhost:8081/repository/maven-offline/` | Nexus repository. When set, plugins and libraries come only from it, not from Google / Maven Central. Pass `-PnexusUrl=` (empty) to use the public repositories instead |
| `nexusUser`, `nexusPassword` | unset | credentials for it, if needed. Keep them in `~/.gradle/gradle.properties` |

**Building through a Nexus repository.** The wrapper downloads Gradle 8.9 from the local Nexus
(`gradle-dist` hosted repo) and the libraries come from the `maven-offline` hosted Maven repo, which
holds this app's dependencies, so no internet is needed. This is the
default in `gradle.properties`, so a plain build works:
```powershell
.\gradlew assembleDebug
```
The Android SDK (platform `android-35`, build-tools 34.0.0) must already be installed; Gradle does
not fetch it from Nexus. Point `sdk.dir` in `local.properties` (or `ANDROID_HOME`) at it.
Anonymous read is enough; add `-PnexusUser=... -PnexusPassword=...` if your Nexus requires a login.
A group repository that proxies Google, Maven Central and the plugin portal works as well.
To use the public Gradle download instead, set `distributionUrl` in
`gradle/wrapper/gradle-wrapper.properties` back to `https://services.gradle.org/distributions/gradle-8.9-bin.zip`.
Two artifacts the Nexus lacks are replaced by close versions it has: Kotlin stdlib/reflect 1.9.23 by
1.9.20 on the build classpath (`build.gradle.kts`), and `androidx.databinding:viewbinding` 8.7.3 by
9.0.1 (`app/build.gradle.kts`).

Command line (needs a JDK 17 or 21; Gradle 8.9 does not run on Java 23+):
```powershell
$env:JAVA_HOME = "C:\path\to\jdk-21"
.\gradlew assembleRelease            # app\build\outputs\apk\release\app-release.apk
.\gradlew connectedDebugAndroidTest  # on-device test vs desktop output (needs a device/emulator)
```

## How it matches the desktop app
`OcrEngine.java` reimplements PaddleX's OCR pipeline step by step, so the same image gives the same
text as the original Python (PaddleX) app:

| step | PaddleX (desktop) | Android |
|---|---|---|
| detection resize / normalize | `DetResizeForTest`, `NormalizeImage` | `TextDetector.resize/normalize` |
| box extraction | `DBPostProcess` (thresh 0.3, box 0.6, unclip 1.5) | `TextDetector.boxesFromBitmap` |
| box expansion | pyclipper `PyclipperOffset` (round joins) | `ClipperOffset` (port of Clipper 6.4.2) |
| box order | `SortQuadBoxes` | `TextDetector.sortQuadBoxes` |
| line crop | `CropByPolys` + `get_rotate_crop_image` | `cropTextLine` |
| recognition | batches of 6 sorted by aspect ratio, height 48 | `TextRecognizer` |
| decoding | `CTCLabelDecode` | `TextRecognizer.decode` |
| reading order | `engine._reading_order` | `OcrEngine.readingOrder` |

The instrumented test (`OcrEngineTest`) runs the app's engine on 12 Korean+English test pages
and 6 pages each of Russian, German and French (clean and camera-like), and compares the result
with the desktop app's output for the same pages (`androidTest/assets/expected`). Results on the MuMu emulator (x86_64, Android 15) on a desktop PC:

| config | pages identical to desktop | mean time / page (emulator) |
|---|---|---|
| Korean, medium / small / tiny | 12 / 12 each | 0.63 / 0.26 / 0.24 s |
| Russian, medium / small / tiny | 6 / 6 each | 0.54 / 0.26 / 0.26 s |
| German, medium / small / tiny | 6 / 6 each | 0.65 / 0.32 / 0.29 s |
| French, medium / small / tiny | 6 / 6 each | 0.51 / 0.23 / 0.26 s |
| Multilingual, tiny | 12 / 12 | 0.10 s |
| camera pages: page detection + flatten + OCR (small) | 6 / 6, corners within 1 px | 0.26 s |
| Auto language (small) vs the matching language mode | Korean 12 / 12, Russian 6 / 6, German 6 / 6, French 0 / 6 (1.4% chars, see below) | 1.2-1.8 s |

The Russian, German and French pages and the goldens were produced with PaddleOCR (the original Python app, since removed from this repo).

**How auto language picks a recognizer.** The usual line confidence (mean probability of the characters
read) can't compare recognizers: a recognizer that doesn't know a script outputs confident blanks there
and keeps only the digits or Latin words it knows, so it scores high. Auto mode instead sums the
confidences of the characters read (Hangul and CJK count double, as they are twice as wide), so the
recognizer that reads more of the line wins. On near ties (within 8%), the recognizer that won most lines
of the page wins; this fixes Cyrillic read as look-alike Latin letters. On the French pages the
multilingual model wins some "OEUVRE" lines, where the Latin model misreads the ligature too, just differently. On the 3
mixed EN/CN/RU/DE/FR sample pages, auto mode has 2.6% character errors against the ground truth,
versus 11.8% for the multilingual model, which can't read Cyrillic.

Emulator timings only show the relative speed of the tiers; the emulator runs on a desktop CPU, so a phone
is usually slower. The app defaults to **small**: it's about 2-3x faster than medium and gave the same text
on these pages.

**Detection size**: the desktop app runs detection at full resolution (up to 4000 px). On a phone the
default is 1920 px for speed. Choose "4000 px (same as desktop)" for identical results on large images.

## Layout
```
app/src/main/java/com/ocrllm/scanner/
  OcrEngine.java        engine API, tiers, model loading, reading order
  Language.java         recognition languages and their models
  OcrLine.java          one recognized line (text, score, box)
  OcrResult.java        lines of one image plus the time taken
  TextDetector.java     PP-OCRv6 detector + DB post-processing
  ClipperOffset.java    port of pyclipper's round-join offset (box expansion)
  TextRecognizer.java   line crop, batched recognition, CTC decoding
  Scanner.java          page detection / perspective warp (port of scanner.py)
  Images.java           Bitmap/Mat conversion, image decoding, box drawing
  OcrSettings.java      language, tier, detection size, minimum score
  UiState.java          screen state (image, text, status, busy, error)
  OcrViewModel.java     runs OCR off the UI thread, keeps state across rotation
  MainActivity.java     CameraX preview/capture, live page outline, auto-capture, settings
  QuadOverlayView.java  page outline overlay
  Samples.java          the bundled sample pages (app/src/main/assets/samples)
app/src/androidTest/  on-device comparison with the desktop app
```
