package com.ocrllm.scanner;

/**
 * Recognition language. PP-OCRv6 recognizers cover Chinese, English, Japanese and Latin
 * scripts, but not Korean. Korean mode pairs the PP-OCRv6 detector (language-agnostic) with
 * PaddleOCR's dedicated Korean recognizer, which also reads English and digits. Russian works
 * the same way with the East Slavic recognizer, and German and French with the Latin one
 * (more accurate on them than PP-OCRv6, see the desktop README).
 *
 * <p>New entries go at the end: the settings store the spinner position.
 */
public enum Language {
  KOREAN("Korean (+English)", "Korean", "korean_PP-OCRv5_mobile_rec"),
  /** No dedicated model: uses the PP-OCRv6 recognizer of the selected tier. */
  MULTI("PP-OCRv6 multilingual (CN/EN/JP/Latin)", "multilingual", null),
  RUSSIAN("Russian (+English)", "Russian", "eslav_PP-OCRv5_mobile_rec"),
  GERMAN("German", "Latin", "latin_PP-OCRv5_mobile_rec"),
  FRENCH("French", "Latin", "latin_PP-OCRv5_mobile_rec");

  public final String label;
  /** Short name of the recognizer, for the auto-mode status line. */
  public final String model;
  /** Recognizer model folder, or null for the tier's PP-OCRv6 recognizer. */
  public final String recModel;

  Language(String label, String model, String recModel) {
    this.label = label;
    this.model = model;
    this.recModel = recModel;
  }
}
