package com.ocrllm.scanner;

import android.graphics.Bitmap;

/**
 * Everything the screen shows. Immutable; the with* methods return a changed copy.
 *
 * @param image image shown instead of the camera preview (captured or opened), with text boxes once done
 */
public record UiState(Bitmap image, String text, String status, boolean busy, String error) {
  public static final UiState EMPTY = new UiState(null, "", "", false, null);

  public UiState withImage(Bitmap image) {
    return new UiState(image, text, status, busy, error);
  }

  public UiState withText(String text) {
    return new UiState(image, text, status, busy, error);
  }

  public UiState withStatus(String status) {
    return new UiState(image, text, status, busy, error);
  }

  public UiState withBusy(boolean busy) {
    return new UiState(image, text, status, busy, error);
  }

  public UiState withError(String error) {
    return new UiState(image, text, status, busy, error);
  }
}
