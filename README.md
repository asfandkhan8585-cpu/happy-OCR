# happy-OCR

**A Chrome extension and a small trained model that read the 6-character captcha on the NUST AMS verification page, entirely inside your browser.**

[![Download extension](https://img.shields.io/badge/Download-Chrome_extension_(.zip)-2ea44f?style=for-the-badge&logo=googlechrome&logoColor=white)](https://github.com/asfandkhan8585-cpu/happy-OCR/releases/latest/download/happy-ocr-extension.zip)
[![Download model](https://img.shields.io/badge/Download-OCR_model_(.onnx)-1f6feb?style=for-the-badge&logo=onnx&logoColor=white)](https://github.com/asfandkhan8585-cpu/happy-OCR/releases/latest/download/happy-ocr-model.onnx)

Nothing is uploaded anywhere. No account, no API key, no server: the model runs locally on your CPU with WebAssembly.

---

## Who is this for?

- **Students and applicants who log in to the NUST AMS portal** (`ams.nust.edu.pk`) and are tired of retyping a distorted, case-sensitive captcha. The extension reads it and fills the field for you.
- **Developers and researchers** who want a captcha-reading model for this style of distorted text, or a worked example of training a CRNN+CTC recognizer on synthetic data and running it in a browser extension.

This is an independent personal project. It is not affiliated with or endorsed by NUST. See [Responsible use](#responsible-use).

---

## 1. Get the extension

1. Click **Download Chrome extension (.zip)** above (or open the [latest release](https://github.com/asfandkhan8585-cpu/happy-OCR/releases/latest) and download `happy-ocr-extension.zip`).
2. **Unzip it** anywhere you like. Keep the folder; Chrome loads the extension from it.
3. Open `chrome://extensions` in Chrome (or Edge/Brave) and switch on **Developer mode** (top right).
4. Click **Load unpacked** and select the unzipped folder (the one that contains `manifest.json`).
5. Sign in to AMS. On the verification step the extension takes over.

That is the whole install, and it is one-time. Chrome does not let you install an unsigned extension by dropping a `.zip` straight onto it, so unzip + *Load unpacked* is the shortest route outside the Chrome Web Store. Needs Chrome 116 or newer.

### Using it

| Action | How |
|---|---|
| Solve now | `Alt+S`, or the **Solve** button in the panel |
| Fill without submitting | **Fill only** |
| Get a new captcha | **New picture** |
| Pin the captcha image or input by hand | `Alt+click` it (if the page layout ever changes) |
| Settings | Toolbar popup: auto-solve, auto-submit, retry limit, minimum confidence, pre-warm |
| Check accuracy without logging in | Popup → **Run self-test** |

If a submit fails, the page reloads with a fresh captcha and the extension tries again, up to the retry limit (default 3).

---

## 2. Get the model on its own

Download `happy-ocr-model.onnx` ([latest release](https://github.com/asfandkhan8585-cpu/happy-OCR/releases/latest)) if you want to use the recognizer without the extension. It is a 13.3 MB ONNX file that runs with `onnxruntime` (Python, Node, browser/WASM, ...).

**Interface**

| | |
|---|---|
| Input `x` | `float32 [1, 3, 64, 200]`, RGB, values `(pixel/255 - 0.5) * 2`, i.e. in `[-1, 1]` |
| Output `y` | `float32 [1, 50, 63]` logits, 50 time steps |
| Classes | `0` = CTC blank, then `1..62` = `a-z`, `A-Z`, `0-9` (in that order) |
| Decoding | Greedy CTC: argmax per step, collapse repeats, drop blanks |

The captcha image is simply resized to 200x64 (bilinear). Python example:

```python
import numpy as np, onnxruntime as ort
from PIL import Image

CH = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
sess = ort.InferenceSession("happy-ocr-model.onnx")

img = Image.open("captcha.png").convert("RGB").resize((200, 64), Image.BILINEAR)
x = ((np.asarray(img, dtype=np.float32) / 255 - 0.5) * 2).transpose(2, 0, 1)[None]
ids = sess.run(None, {"x": x})[0][0].argmax(-1)

text, prev = "", 0
for k in ids:
    if k and k != prev:
        text += CH[k - 1]
    prev = k
print(text)
```

---

## The model at a glance

| | |
|---|---|
| **File size** | **13.3 MB** (`happy-ocr-model.onnx`) |
| Parameters | 3.3 million |
| Type | CNN (6 conv + 2 residual blocks) + bidirectional GRU, trained with CTC loss (a CRNN) |
| Trained on | synthetic captchas generated on the fly, from random initialization |
| Training time | about 2 hours on an Apple M1 Max (MPS) |
| Accuracy | 97% exact-match on a held-out synthetic test set drawn to match the real captcha's font, character set and glyph size; 91% on the broader original generator (details below) |

Full write-up, including the training setup, the layout bug I found and fixed, and the training curve: **[docs/TRAINING.md](docs/TRAINING.md)**.

---

## What kind of captcha does the model read?

The AMS verification captcha: **6 characters, case-sensitive, letters and digits** (`a-z A-Z 0-9`), drawn as:

- bold, **rotated** glyphs in muted dark colors (maroon, navy, olive, dark green, slate), each letter a different color, often **touching or overlapping**;
- **thick dark wavy lines drawn across the letters**, as dark as the text itself;
- pastel curves, straight lines and rings, plus hundreds of **speckle dots**;
- text that sits in the left ~60% of a tinted, low-resolution image.

Examples (model output in the table below):

| | | |
|:-:|:-:|:-:|
| ![sample 1](docs/samples/sample-1.png) | ![sample 2](docs/samples/sample-2.png) | ![sample 3](docs/samples/sample-3.png) |
| `adfHRY` | `GT3aR2` | `FayDGL` |

All three are read correctly. Lookalike characters are the usual trouble: `i`/`j`/`I`/`l`, `n`/`h`, `Y`/`y`, `r`/`T`. Some captchas are still misread (see the numbers below), which is why the extension retries.

It is built for this one captcha style. It will not read arbitrary text, other sites' captchas, or captchas with a different font/layout.

---

## How the model was trained

(Short version here; the complete record is in [docs/TRAINING.md](docs/TRAINING.md).)

**No labelled dataset exists for this captcha, so the training data is generated.** `train/gen.py` draws fresh synthetic captchas that imitate the real ones: random 6-character strings, six bold fonts, rotation up to ±32°, per-letter muted dark colors, tinted backgrounds, pastel clutter, 2-4 thick dark Bezier lines drawn over the text, 250-600 speckle dots, and random down-scaling and blur to match the pixelated look. Every training step sees brand-new images, so there is no fixed dataset to memorize.

**Network** (`train/train.py`, 3.3 M parameters): 6 convolution layers with batch-norm plus 2 residual blocks (up to 256 channels) that shrink the image to 4x50 features, a linear layer, a 2-layer bidirectional GRU, and a 63-way output trained with **CTC loss** (so no per-character boxes are needed).

**Training**: AdamW, one-cycle learning rate, batch size 128, EMA-averaged weights, on an Apple M1 Max (MPS); it also runs on CUDA. The model started from random weights; it is not a fine-tune of PaddleOCR, Tesseract or any other OCR model.

**What went wrong first, and the fix.** My first generator spread the six letters across the whole image width. The model scored 80% on its own synthetic images and **0 of 22** on real screenshots: it read the first few letters fine and invented the rest. Looking at real captchas showed the text only covers the left ~60% of the image, with tighter spacing. After fixing the layout and training 10,000 more steps from those weights, real-screenshot accuracy went from 0 to about half.

### Results

The current model was retrained after the generator was corrected to match the real captcha's font (DejaVu Sans Bold), its ~32-character working set, and its glyph size. Both tests below are 2,500 held-out synthetic images, scored once by `train/evaluate.py`:

| Test (2,500 held-out synthetic) | Earlier model | **Current model** |
|---|---|---|
| Real-matched generator (font, characters, size as above) | 56.1% exact | **97.0% exact** |
| Original broader generator | 86.6% exact | **91.4% exact** |

The real-matched set is the better proxy for the live captcha: the earlier model's 56% on it is close to its measured 50% on real screenshots. On that set the current model misreads **about 14x less often** (error 43.9% → 3.0%). The remaining errors on the original generator are dominated by `I`/`l`, which are pixel-identical in this font and do not both appear in the real captcha.

**Earlier model, on real screenshots** (not re-measured for the current model — see caveats): 11 / 22 (50%) exact-match; off-the-shelf PaddleOCR PP-OCRv5 read 1 of the 4 screenshots that could be labelled with certainty, even with hand-built image cleaning.

Be careful with the real-world claim: there is no large labelled set of real screenshots in this repo, so the headline numbers above are synthetic. The current model reads the 3 samples below and one further real screenshot correctly (4/4), the same as the earlier model — too few to measure a gain. To check it on your own captchas, save a handful named by their text into `train/real/` and run `python train/score_real.py`, or run the in-extension self-test.

### Why it is original

- The weights are trained from scratch in this repo, on data from this repo's own captcha generator. They are not copied or fine-tuned from another OCR model.
- The CRNN+CTC architecture is standard; what is new is the generator that reproduces *this* captcha family and the model that results. General OCR engines are trained on natural text and fail on rotated, overlapping, line-struck glyphs like these.
- The extension tries the custom model first and keeps a bundled PaddleOCR recognizer (PP-OCRv5, via ONNX Runtime Web) as a fallback for low-confidence reads.

### Retrain it

```bash
pip install -r train/requirements.txt
cd train
python gen.py                       # writes sheet.png: a contact sheet of generated samples
python gen.py 10000 data/set.npz    # writes a fixed, labelled dataset (10k images) to inspect or reuse
python train.py 30000               # trains on freshly generated images, writes captcha.onnx (auto-uses CUDA or Apple MPS)
python train.py 30000 ckpt.pt       # same, starting from an earlier checkpoint
python evaluate.py captcha.onnx test   # exact-match error on a frozen 2,500-image test set
```

Optional: put real captcha screenshots in `train/real/` (or set `REAL_DIR`) to print a real-image score during training; the filenames and labels are listed at the top of `train.py`. `gen.py` uses DejaVu Sans Bold (from matplotlib) plus Verdana/Arial/Tahoma/Trebuchet/Segoe UI Bold when they exist on the machine. The released model used all six.

To ship a new model, copy `captcha.onnx` to `extension/vendor/captcha.onnx` and run `python scripts/build_release.py`.

---

## Privacy and how it works

- The captcha is read from the page by a content script, passed to an offscreen extension document, and recognized there by ONNX Runtime Web. No network request is made for OCR.
- The only site the extension touches is `https://ams.nust.edu.pk/*`.
- Privacy policy: [PRIVACY.md](PRIVACY.md).
- There is no remote-OCR option: the extension has no way to send images to a server.

More design notes (the page's strict CSP, why an offscreen document is used) are in [`extension/README.md`](extension/README.md).

## Repository layout

```
extension/   the Chrome extension (what the release zip contains)
  vendor/      captcha.onnx (custom model), rec.onnx + dict.txt (PaddleOCR), onnxruntime-web
train/       synthetic captcha generator and training script
docs/samples/  example captchas used above
scripts/     build_release.py builds the two release downloads
```

## Responsible use

Use this for your own login on a portal you are allowed to use, to save yourself typing. Do not use it to mass-submit requests, to get around rate limits, or against accounts that are not yours, and follow the portal's terms. The author takes no responsibility for misuse.

## License

[MIT](LICENSE). Bundled third-party files (PaddleOCR PP-OCRv5 model: Apache-2.0, ONNX Runtime Web: MIT) keep their own licenses; see [`extension/vendor/NOTICE.txt`](extension/vendor/NOTICE.txt).
