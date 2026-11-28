package com.ocrllm.scanner;

import java.util.List;
import org.opencv.core.Point;

/**
 * One recognized text line, its quad (top-left, top-right, bottom-right, bottom-left), and the
 * language whose recognizer read it (in auto mode, the one with the highest confidence).
 */
public record OcrLine(String text, float score, List<Point> box, Language language) {}
