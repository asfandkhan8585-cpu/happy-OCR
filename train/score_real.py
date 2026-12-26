"""Score a model on your own labelled captcha images: exact-match % and a per-image list.
Label each file by naming it <text>.png (the 6 captcha characters), e.g. DhMtJA.png; a suffix after
a space or '-' is ignored, so DhMtJA 2.png and DhMtJA-2.png are fine for duplicates.
Save the captcha image itself (right-click the captcha -> Save image), not a full-page screenshot.

Usage: python score_real.py [dir] [model.onnx]   (defaults: real/  and the shipped model)
"""
import os, sys, re, numpy as np, onnxruntime as ort
from PIL import Image
import gen, evaluate

d = sys.argv[1] if len(sys.argv) > 1 else "real"
model = sys.argv[2] if len(sys.argv) > 2 else f"{os.path.dirname(os.path.abspath(__file__))}/../extension/vendor/captcha.onnx"
files = sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))
if not files:
    sys.exit(f"no images in {d}/ — name each one <text>.png, e.g. DhMtJA.png")

xs, labels = [], []
for f in files:
    labels.append(re.split(r"[ \-.]", f)[0])  # text before first space/dash/dot
    xs.append(np.asarray(Image.open(f"{d}/{f}").convert("RGB").resize((gen.W, gen.H), Image.BILINEAR)))

pred = evaluate.predict(model, np.stack(xs))
ok = [p == l for p, l in zip(pred, labels)]
for f, l, p, g in zip(files, labels, pred, ok):
    print(f"  {'OK ' if g else 'XX '} {f:>18}  label {l:<8} read {p}")
bad_len = sum(len(l) != 6 for l in labels)
print(f"\n{sum(ok)}/{len(ok)} exact match = {100 * np.mean(ok):.1f}%   (model: {os.path.basename(model)})")
if bad_len:
    print(f"note: {bad_len} filename(s) are not 6 characters — check they are labelled with the captcha text only")
