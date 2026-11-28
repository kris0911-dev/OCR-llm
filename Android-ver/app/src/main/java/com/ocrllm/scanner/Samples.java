package com.ocrllm.scanner;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ImageDecoder;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Test pages bundled in assets/samples, so the app can be tried without a camera or own images.
 * File names are {@code <prefix>_<n>[_camera].(png|jpg)}; the prefix picks the language the page
 * is meant for (see {@link #PREFIXES}), and "_camera" marks a photo-like copy (tilted page on a
 * background, shading, noise).
 */
public final class Samples {
  private static final String DIR = "samples";

  /** File-name prefix, list label, and the language mode that reads the page. */
  private record Prefix(String prefix, String label, Language language) {}

  private static final List<Prefix> PREFIXES = List.of(
      new Prefix("korean", "Korean + English", Language.KOREAN),
      // Mixed pages with English, Chinese, Russian, German and French lines. The multilingual
      // model reads all but the Russian lines (its dictionary has no Cyrillic letters).
      new Prefix("multi", "Mixed EN/CN/RU/DE/FR", Language.MULTI),
      new Prefix("russian", "Russian", Language.RUSSIAN),
      new Prefix("german", "German", Language.GERMAN),
      new Prefix("french", "French", Language.FRENCH));

  /** One bundled page. */
  public record Sample(String path, String label, Language language) {}

  private Samples() {}

  /** The bundled pages, grouped by {@link #PREFIXES} order, then by number. */
  public static List<Sample> list(Context context) throws IOException {
    String[] files = context.getAssets().list(DIR);
    if (files == null) return List.of();
    Arrays.sort(files);
    List<Sample> out = new ArrayList<>();
    for (Prefix prefix : PREFIXES) {
      List<String> mine = new ArrayList<>();
      for (String file : files) {
        if (file.startsWith(prefix.prefix() + "_")) mine.add(file);
      }
      // Numeric order, so 10 comes after 9.
      mine.sort((a, b) -> Integer.compare(number(a), number(b)));
      for (String file : mine) {
        boolean camera = file.contains("_camera");
        String label = String.format(Locale.US, "%s %d%s",
            prefix.label(), number(file), camera ? " (camera photo)" : "");
        out.add(new Sample(DIR + "/" + file, label, prefix.language()));
      }
    }
    return out;
  }

  /** Decodes a bundled page. */
  public static Bitmap load(Context context, Sample sample) throws IOException {
    ImageDecoder.Source source = ImageDecoder.createSource(context.getAssets(), sample.path());
    return ImageDecoder.decodeBitmap(source, (decoder, info, src) ->
        decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE));
  }

  /** The n in {@code <prefix>_<n>...}, or 0 if missing. */
  private static int number(String file) {
    String[] parts = file.split("[_.]");
    try {
      return parts.length > 1 ? Integer.parseInt(parts[1]) : 0;
    } catch (NumberFormatException e) {
      return 0;
    }
  }
}
