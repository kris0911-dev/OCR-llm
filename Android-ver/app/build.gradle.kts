plugins {
  alias(libs.plugins.android.application)
}

// The OCR models live in src/main/assets/models (Git LFS), so the project builds on its own,
// with no copy step and no other folder needed. -PocrTiers leaves the other detector tiers
// (and their multilingual recognizers) out of the APK; the dedicated recognizers always stay.
val allTiers = listOf("medium", "small", "tiny")
val ocrTiers = providers.gradleProperty("ocrTiers").get().split(",").map { it.trim() }.filter { it.isNotEmpty() }
val skippedTiers = allTiers - ocrTiers.toSet()

android {
  namespace = "com.ocrllm.scanner"
  compileSdk = 35

  defaultConfig {
    applicationId = "com.ocrllm.scanner"
    minSdk = 28
    targetSdk = 35
    versionCode = 1
    versionName = "1.0"
    testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    ndk {
      // Phones (arm64) + emulators (x86_64). Add "armeabi-v7a" for old 32-bit devices.
      abiFilters += listOf("arm64-v8a", "x86_64")
    }
  }

  buildTypes {
    release {
      isMinifyEnabled = false
      // Signed with the local debug key so the prebuilt APK installs directly.
      // Replace with your own signingConfig before publishing to a store.
      signingConfig = signingConfigs.getByName("debug")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    viewBinding = true
  }
  androidResources {
    // Models are memory-mapped straight from the APK, which requires them uncompressed.
    noCompress += "onnx"
    if (skippedTiers.isNotEmpty()) {
      ignoreAssetsPatterns += skippedTiers.map { "!PP-OCRv6_${it}_*" }
    }
  }
  packaging {
    // Uncompressed native libs map straight from the APK (faster first launch).
    jniLibs.useLegacyPackaging = false
  }
}

dependencies {
  implementation(libs.androidx.core)
  implementation(libs.androidx.appcompat)
  implementation(libs.androidx.activity)
  implementation(libs.androidx.lifecycle.livedata)
  implementation(libs.material)
  implementation(libs.camerax.core)
  implementation(libs.camerax.camera2)
  implementation(libs.camerax.lifecycle)
  implementation(libs.camerax.view)
  implementation(libs.onnxruntime.android)
  implementation(libs.opencv)

  constraints {
    // The app is plain Java, but AndroidX/CameraX pull these in transitively at older
    // versions. Pin them to the versions the Nexus maven-offline repo carries.
    implementation(libs.androidx.core.ktx)
    implementation(libs.kotlinx.coroutines.android)
  }

  androidTestImplementation(libs.androidx.junit)
  androidTestImplementation(libs.androidx.test.runner)
}

configurations.configureEach {
  resolutionStrategy.eachDependency {
    // viewBinding makes AGP add androidx.databinding:viewbinding at the AGP version (8.7.3),
    // which the Nexus maven-offline repo does not have. 9.0.1 is the same single interface.
    if (requested.group == "androidx.databinding" && requested.name == "viewbinding") {
      useVersion("9.0.1")
      because("viewbinding 8.7.3 is not in the Nexus maven-offline repo")
    }
  }
}
