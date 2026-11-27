"""Generate the Russian / German / French test pages and desktop goldens for the
Android instrumented tests (Android-ver/app/src/androidTest/assets).

  python make_android_fixtures.py                 # all three languages
  python make_android_fixtures.py --langs german  # one language

Writes testimg/<lang>/{clean,camera}_<k>.png and expected/<lang>_<tier>_<name>.txt for
every tier (the pages are shared by all tiers), after removing that language's old files.
The goldens come from the ONNX Runtime backend (the one the Android app uses) on
the raw image, exactly what OcrEngineTest.compare() feeds the Android engine.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2

from ocr_app.engine import TIERS, OcrEngine
from ocr_app.evaluation import SENTENCES, synthetic_set

ASSETS = Path(__file__).resolve().parent.parent / "Android-ver/app/src/androidTest/assets"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", nargs="+", default=list(SENTENCES), choices=list(SENTENCES))
    p.add_argument("--pages", type=int, default=3, help="pages per language (x2 with camera copies)")
    p.add_argument("--font", help="TTF covering the language's script")
    args = p.parse_args()

    for lang in args.langs:
        samples = synthetic_set(args.pages, font_path=args.font, lang=lang)
        img_dir = ASSETS / "testimg" / lang
        img_dir.mkdir(parents=True, exist_ok=True)
        for old in [*img_dir.glob("*.png"), *(ASSETS / "expected").glob(f"{lang}_*.txt")]:
            old.unlink()
        named = []
        for k, sample in enumerate(samples):
            name = f"{sample.subset}_{k}"
            if not cv2.imwrite(str(img_dir / f"{name}.png"), sample.image):
                raise SystemExit(f"could not write {img_dir / name}.png")
            named.append((name, sample))
        for tier in TIERS:
            engine = OcrEngine(lang, tier, engine="onnxruntime", device="cpu")
            for name, sample in named:
                text = engine.recognize(sample.image, 0.5).text
                (ASSETS / "expected" / f"{lang}_{tier}_{name}.txt").write_bytes(text.encode("utf-8"))
            print(f"{lang} {tier}: {len(named)} goldens ({engine.det_model} + {engine.rec_model})",
                  flush=True)


if __name__ == "__main__":
    main()
