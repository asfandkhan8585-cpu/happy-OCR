import os, sys, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import IterableDataset, DataLoader
import gen

CH = gen.CHARS
E = os.environ.get("REAL_DIR", "real/")  # folder of real captcha screenshots (optional)
REAL = {  # crop box, label (None = label unsure; printed only)
    "img": ((12, 20, 486, 176), "jMYLRr"), "img_1": ((14, 19, 487, 176), "adfHRY"),
    "img_2": ((12, 10, 486, 166), None), "img_3": ((16, 14, 490, 170), None),
    "img_4": ((22, 16, 495, 172), "JDym3T"), "img_5": ((12, 13, 487, 169), "EnDeeR")}


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
                               nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.f(x))


class Net(nn.Module):
    def __init__(self, hid=192):
        super().__init__()
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]
        self.cnn = nn.Sequential(*blk(3, 32), nn.MaxPool2d(2), *blk(32, 64), nn.MaxPool2d(2),
                                 *blk(64, 128), nn.MaxPool2d((2, 1)), Res(128),
                                 *blk(128, 256), nn.MaxPool2d((2, 1)), Res(256))
        self.proj = nn.Linear(256 * 4, 256)
        self.rnn = nn.GRU(256, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.out = nn.Linear(2 * hid, len(CH) + 1)

    def forward(self, x):  # x: B,3,64,200 in [-1,1]
        f = self.cnn(x)                      # B,256,4,50
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        f, _ = self.rnn(F.relu(self.proj(f)))
        return self.out(f)                   # B,T,C  (logits)


class DS(IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        random.seed()  # OS entropy per worker: never the fixed seeds of the frozen val/test sets
        while True:
            im, t = gen.render(wide=random.random() < .3, real=random.random() < .6)
            yield torch.from_numpy(im.copy()), torch.tensor([CH.index(c) + 1 for c in t])


def prep(u8):  # B,H,W,3 uint8 -> B,3,H,W float
    return (u8.permute(0, 3, 1, 2).float() / 255 - .5) * 2


def bn_recal(m, xs):  # averaged weights need their own BatchNorm statistics
    for b in m.modules():
        if isinstance(b, nn.BatchNorm2d): b.reset_running_stats(); b.momentum = None
    m.train()
    with torch.no_grad():
        for x in xs: m(x)
    m.eval()


def decode(logits):
    out = []
    for row in logits.argmax(-1).cpu().numpy():
        s, p = "", 0
        for k in row:
            if k != p and k != 0: s += CH[k - 1]
            p = k
        out.append(s)
    return out


MINE = {6: 'aJYtr2', 7: 'yLFbNY', 8: 'eE2Erg', 9: 'drENgE', 10: 'YLATrF', 11: '2bETjY', 12: 'FgRkB', 13: 'YyIYg7',
        14: '7mT2Rn', 15: 'Dd2e3Y', 16: 'GT3aR2', 17: 'FayDGL', 18: 'Gf53eN', 19: 'F3rffB', 20: '2ltgGA',
        21: 'j7RrTe', 22: 'nYabL7', 23: 'fTjAHm'}


def real_set():
    xs, ls = [], []
    for k, (box, lab) in REAL.items():
        im = Image.open(E + k + ".png").convert("RGB").crop(box).resize((gen.W, gen.H), Image.BILINEAR)
        xs.append(np.asarray(im)); ls.append(lab)
    for i, lab in MINE.items():
        im = Image.open(f"{E}img_{i}.png").convert("RGB"); w, h = im.size
        xs.append(np.asarray(im.crop((8, 8, w - 8, h - 50)).resize((gen.W, gen.H), Image.BILINEAR))); ls.append(lab)
    return torch.from_numpy(np.stack(xs)), ls


if __name__ == "__main__":
    # usage: train.py [steps] [init.pt]; env LR (peak), BS, WORKERS, OUT (checkpoint/onnx prefix)
    import evaluate
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    lr, bs = float(os.environ.get("LR", 2e-3)), int(os.environ.get("BS", 128))
    out = os.environ.get("OUT", "captcha")
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    net = Net().to(dev).to(memory_format=torch.channels_last)  # channels_last: ~1.3x faster convs on MPS
    if len(sys.argv) > 2: net.load_state_dict(torch.load(sys.argv[2]))
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.999))
    print("params", sum(p.numel() for p in net.parameters()), dev, flush=True)
    dl = DataLoader(DS(), batch_size=bs, num_workers=int(os.environ.get("WORKERS", 8)), prefetch_factor=4, persistent_workers=True)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    vals = {k: evaluate.load(k) for k in ("val", "real_val")}  # frozen 2500-image sets, never trained on
    HAVE_REAL = os.path.isdir(E)
    rx, rl = real_set() if HAVE_REAL else (torch.zeros(1, gen.H, gen.W, 3, dtype=torch.uint8), [None])
    t0 = time.time(); it = iter(dl); recent = []
    for step in range(1, steps + 1):
        x, y = next(it)
        x = prep(x.to(dev)).contiguous(memory_format=torch.channels_last); y = y.to(dev)
        recent = recent[-9:] + [x]
        net.train()
        lp = net(x).log_softmax(-1).permute(1, 0, 2)
        loss = ctc(lp, y, torch.full((x.shape[0],), lp.shape[0], dtype=torch.long), torch.full((x.shape[0],), 6, dtype=torch.long))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sched.step()
        ema.update_parameters(net)
        if step % 100 == 0 and not torch.isfinite(loss): sys.exit(f"loss {loss.item()} at step {step}")
        if step % 1000 == 0 or step == steps:
            bn_recal(ema, recent)
            with torch.no_grad():
                err = {k: np.mean([a != b for i in range(0, len(vx), 500) for a, b in zip(decode(ema(prep(torch.from_numpy(vx[i:i + 500]).to(dev)))), vt[i:i + 500])])
                       for k, (vx, vt) in vals.items()}
                rr = decode(ema(prep(rx).to(dev)))
            rok = sum(a == b for a, b in zip(rr, rl) if b)
            print(f"step {step} loss {loss.item():.3f} val_err {err['val']:.4f} real_val_err {err['real_val']:.4f} real {rok}/{sum(1 for b in rl if b)} {time.time()-t0:.0f}s", flush=True)
            torch.save(ema.module.state_dict(), out + ".pt")  # EMA weights: what gets exported
    net = Net(); net.load_state_dict(torch.load(out + ".pt")); net.eval()
    torch.onnx.export(net, torch.zeros(1, 3, gen.H, gen.W), out + ".onnx", input_names=["x"], output_names=["y"],
                      opset_version=17, dynamo=False)
    print("exported", out + ".onnx")
