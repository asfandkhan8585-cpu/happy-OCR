"""Score an ONNX model on frozen synthetic sets, so models stay comparable when gen.py changes.
Usage: python train/evaluate.py [model.onnx] [val|test|real_val|real_test|test10k|real_test10k]
val is for iterating; test is for the final number only. real_*: synthetic too, but drawn with gen.render(real=True). Sets are built once into train/data/."""
import os, random, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, onnxruntime as ort
import gen

HERE = os.path.dirname(os.path.abspath(__file__))
# split: (first seed, images, real-style). Seed ranges are reserved: training never uses them.
SETS = {"val": (1_000_000, 2500, False), "test": (2_000_000, 2500, False),
        "real_val": (6_000_000, 2500, True), "real_test": (7_000_000, 2500, True),
        "test10k": (8_000_000, 10_000, False), "real_test10k": (9_000_000, 10_000, True)}


def one(a):
    seed, real = a
    random.seed(seed)
    return gen.render(real=real)


def load(split):
    path = f"{HERE}/data/{split}.npz"
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with ProcessPoolExecutor() as ex:
            s0, n, real = SETS[split]
            ims, ls = zip(*ex.map(one, [(s, real) for s in range(s0, s0 + n)], chunksize=50))
        np.savez_compressed(path, x=np.stack(ims), y=np.array(ls))
    d = np.load(path)
    return d["x"], d["y"].tolist()


def ctc(ids):
    return "".join(gen.CHARS[k - 1] for i, k in enumerate(ids) if k and (i == 0 or k != ids[i - 1]))


def predict(model, x):
    s = ort.InferenceSession(model)
    f = ((x.astype(np.float32) / 255 - .5) * 2).transpose(0, 3, 1, 2)
    return [ctc(s.run(None, {"x": im[None]})[0][0].argmax(-1)) for im in f]  # shipped model has batch size 1


if __name__ == "__main__":
    assert ctc([0, 1, 1, 0, 1, 2]) == "aab"
    model = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/../extension/vendor/captcha.onnx"
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    x, y = load(split)
    p = predict(model, x)
    acc = np.mean([a == b for a, b in zip(p, y)])
    lower = np.mean([a.lower() == b.lower() for a, b in zip(p, y)])
    z, n = 1.96, len(y)  # 95% Wilson interval on the error rate
    e = 1 - acc; c = (e + z * z / (2 * n)) / (1 + z * z / n); h = z * ((e * (1 - e) + z * z / (4 * n)) / n) ** .5 / (1 + z * z / n)
    print(f"{split} n={n} exact {acc:.4f} error {e:.4f} (95% CI {c - h:.4f}-{c + h:.4f}) | ignoring case {lower:.4f}")
