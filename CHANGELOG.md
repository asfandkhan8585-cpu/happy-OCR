# Changelog

## Unreleased

- Retrained `captcha.onnx` (now 13.3 MB, 3.3M params: added 2 residual blocks and EMA-averaged weights). The generator was corrected to match the real captcha's font (DejaVu Sans Bold only), its ~32-character working set and its glyph size; the trainer now runs on Apple MPS as well as CUDA. On a held-out synthetic test set matched to the real captcha, exact-match error dropped from 43.9% to 3.0% (~14x fewer misreads); on the original broader generator, 13.4% to 8.6%.
- Added `train/evaluate.py` (frozen val/test sets, exact-match error) and `train/score_real.py` (score a folder of your own labelled screenshots).

## v1.0.1

- Removed the optional "custom OCR endpoint" setting: the extension can no longer send images to any server.
- Renamed to "happy-OCR: Local Captcha Reader for AMS" and removed the NUST name from the extension title and description.
- Added a privacy policy (PRIVACY.md).

## v1.0.0

- Chrome (MV3) extension that reads the NUST AMS verification captcha locally and fills the field, with optional auto-submit and retry.
- Custom CRNN+CTC captcha model (`captcha.onnx`, 6.4 MB) trained from scratch on synthetic captchas; tried first.
- PaddleOCR PP-OCRv5 recognizer (ONNX Runtime Web) bundled as a fallback for low-confidence reads.
- Training code: captcha generator (`train/gen.py`) and trainer (`train/train.py`).
- Release downloads: `happy-ocr-extension.zip` and `happy-ocr-model.onnx`.
