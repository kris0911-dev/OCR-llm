package com.ocrllm.scanner;

/**
 * What the user picked in the settings panel. With {@code autoLanguage}, {@code language} is
 * ignored and every line is read by all recognizers (see {@link OcrEngine#auto}).
 */
public record OcrSettings(Language language, boolean autoLanguage, String tier, int detMaxSide, float minScore) {}
