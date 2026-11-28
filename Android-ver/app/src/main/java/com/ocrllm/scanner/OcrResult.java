package com.ocrllm.scanner;

import java.util.List;

/** Recognized lines in reading order, and the time the whole page took. */
public record OcrResult(List<OcrLine> lines, double seconds) {
  /** The lines joined with newlines. */
  public String text() {
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < lines.size(); i++) {
      if (i > 0) sb.append('\n');
      sb.append(lines.get(i).text());
    }
    return sb.toString();
  }
}
