"""Learned tennis-ball detector: a small heatmap CNN trained on rendered webcam frames (render_scenes.py), with the
same detect() as the colour detector in rig/cameras/ball_detector.py, so either one can feed the tracker.

The net sees the frame at half resolution. Every 4 half-res px (8 full-res px) it outputs a ball-centre logit, where
the centre sits inside that cell, and log(radius in full-res px), as in CenterNet. Training uses random 256 px crops
(half of them on the ball) with scale, colour, noise and flip jitter. Whole throws are held out: each throw is its own
random room, so the test frames come from rooms the net has never seen.

    python scripts/cameras/ball_net.py runs/camera_data/synth_r3 --name synth_r3    # -> runs/ball_net/synth_r3/ (GPU, ~10 min)
    JAX_PLATFORMS=cpu python scripts/cameras/detector_errors.py runs/camera_data/synth_r3 --net runs/ball_net/synth_r3
"""
import argparse, json, pickle, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STRIDE = 4           # score-map cell, half-res px
CROP = 256           # training crop, half-res px
HELD_OUT = 6         # throws with throw % HELD_OUT == HELD_OUT - 1 are test rooms
THRESH = 0.3         # centre score that counts as a detection


def make_model():
    import flax.linen as nn
    import jax.numpy as jp

    class Net(nn.Module):
        @nn.compact
        def __call__(self, x):                      # (B, H, W, 3) uint8 BGR at half res, H and W multiples of 8
            x = x.astype(jp.float32) / 127.5 - 1.0
            conv = lambda f, s=1: nn.Conv(f, (3, 3), strides=s)
            x = nn.relu(conv(24)(nn.relu(conv(16, 2)(x))))                 # stride 2
            x4 = nn.relu(conv(32)(nn.relu(conv(32, 2)(x))))                # stride 4
            x8 = nn.relu(conv(64, 2)(x4))                                  # stride 8: context for big, blurred balls
            x8 = nn.relu(conv(64)(nn.relu(conv(64)(x8))))
            y = jp.concatenate([x4, jp.repeat(jp.repeat(x8, 2, axis=1), 2, axis=2)], -1)
            y = nn.relu(conv(48)(nn.relu(conv(48)(y))))
            logit = nn.Conv(1, (1, 1), bias_init=nn.initializers.constant(-4.6))(y)   # starts at p = 0.01
            return jp.concatenate([logit, nn.Conv(3, (1, 1))(y)], -1)              # logit, cell offset x, y, log r
    return Net()


def to_half(bgr):
    """Full-res frame -> half res, padded at the bottom/right to multiples of 8."""
    h = cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(h, 0, -h.shape[0] % 8, 0, -h.shape[1] % 8, cv2.BORDER_REPLICATE)


class BallNet:
    """The trained net behind BallDetector's interface: detect(bgr, predict=None, gate=150) -> (u, v, r, score) or None,
    in full-res px. predict = (u, v) from the tracker: only centres inside the +-gate square count."""

    def __init__(self, run_dir, thresh=None):
        import jax
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        self.params = pickle.loads((run_dir / "params.pkl").read_bytes())
        self.thresh = cfg["thresh"] if thresh is None else thresh
        self.held_out = cfg["held_out"]
        model = make_model()
        self.apply = jax.jit(model.apply)

    def detect(self, bgr, predict=None, gate=150.0):
        out = np.asarray(self.apply(self.params, to_half(bgr)[None]))[0]
        logit = out[..., 0]
        if predict is not None:   # cell j holds full-res centres in [8 j, 8 j + 8)
            hc, wc = logit.shape
            u_c, v_c = np.arange(wc) * 8.0 + 4.0, np.arange(hc) * 8.0 + 4.0
            inside = (np.abs(v_c - predict[1]) <= gate)[:, None] & (np.abs(u_c - predict[0]) <= gate)[None, :]
            logit = np.where(inside, logit, -np.inf)
        j = np.unravel_index(np.argmax(logit), logit.shape)
        score = 1.0 / (1.0 + np.exp(-logit[j]))
        if not score >= self.thresh:
            return None
        ox, oy, log_r = out[j][1:]
        half_u, half_v = (j[1] + ox) * STRIDE - 0.5, (j[0] + oy) * STRIDE - 0.5
        return 2 * half_u + 0.5, 2 * half_v + 0.5, float(np.exp(log_r)), float(score)


# ---------------------------------------------------------------- training
def cache_frames(set_dir, labels):
    """All frames at half res in one uint8 .npy under .cache/ball_net/ (decoded once, then memory-mapped)."""
    path = ROOT / ".cache" / "ball_net" / f"{set_dir.name}_{len(labels)}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        mm = np.lib.format.open_memmap(tmp, "w+", np.uint8, (len(labels), 544, 960, 3))
        for i, lab in enumerate(labels):
            mm[i] = to_half(cv2.imread(str(set_dir / lab["image"])))
        mm.flush(); del mm
        tmp.rename(path)
    return np.load(path, mmap_mode="r")


def ball_half(lab):
    """Ball centre in half-res px (pixel k centred at k) and radius in full-res px; visible share."""
    u, v, r = lab["uvr"]
    return (u - 0.5) / 2, (v - 0.5) / 2, r, lab["visible"]


def sample_crop(frames, labels, idx, on_ball, rng):
    """One augmented crop and its targets: heat (C, C) in [0, 1], weight (C, C), reg (3,), cell (2,) or -1."""
    i = rng.choice(idx)
    bu, bv, r, vis = ball_half(labels[i])
    s = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))   # zoom: the ball looks nearer or farther
    c = int(round(CROP * s))
    H, W = 540, 960
    if on_ball:
        x0 = int(np.clip(bu - rng.uniform(16, c - 16), 0, W - c)); y0 = int(np.clip(bv - rng.uniform(16, c - 16), 0, H - c))
    else:
        x0, y0 = int(rng.integers(0, W - c + 1)), int(rng.integers(0, H - c + 1))
    img = cv2.resize(np.asarray(frames[i, y0:y0 + c, x0:x0 + c]), (CROP, CROP), interpolation=cv2.INTER_AREA)
    cu, cv_, cr = (bu - x0 + 0.5) / s - 0.5, (bv - y0 + 0.5) / s - 0.5, r / s
    if rng.random() < 0.5:
        img, cu = img[:, ::-1], CROP - 1 - cu
    img = img.astype(np.float32) * rng.uniform(0.6, 1.4) * rng.uniform(0.85, 1.15, 3) + rng.normal(0, rng.uniform(0, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    C = CROP // STRIDE
    gx, gy = (cu + 0.5) / STRIDE, (cv_ + 0.5) / STRIDE           # continuous cell coordinates
    jx, jy = int(np.floor(gx)), int(np.floor(gy))
    yy, xx = np.mgrid[:C, :C] + 0.5
    d2 = (xx - gx) ** 2 + (yy - gy) ** 2
    heat, weight = np.zeros((C, C), np.float32), np.ones((C, C), np.float32)
    reg, cell = np.zeros(3, np.float32), np.array([-1, -1])
    if vis > 0.3:
        sig = max(0.7, cr / 8 / 2)
        heat = np.exp(-d2 / (2 * sig ** 2)).astype(np.float32)
        if 0 <= jx < C and 0 <= jy < C:
            heat[jy, jx] = 1.0
            reg, cell = np.array([gx - jx, gy - jy, np.log(cr)], np.float32), np.array([jy, jx])
    elif vis > 0:                                                  # mostly hidden: neither ball nor background
        weight[d2 < (cr / 8 + 1) ** 2] = 0.0
    return img, heat, weight, reg, cell


def train(a):
    import jax, jax.numpy as jp, optax
    set_dir = Path(a.set_dir)
    out_dir = ROOT / "runs" / "ball_net" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (out_dir / "train.log").open("w")
    say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
    labels = [json.loads(line) for line in (set_dir / "labels.jsonl").open()]
    frames = cache_frames(set_dir, labels)
    test = np.array([lab["throw"] % HELD_OUT == HELD_OUT - 1 for lab in labels])
    in_frame = lambda lab: 0 < lab["uvr"][0] < 1920 and 0 < lab["uvr"][1] < 1080
    pos = np.array([i for i, lab in enumerate(labels) if not test[i] and lab["visible"] > 0.3 and in_frame(lab)])
    anyf = np.nonzero(~test)[0]
    say(f"{len(labels)} frames: train {len(anyf)} ({len(pos)} with the ball), test {int(test.sum())} "
        f"(throws {sorted({lab['throw'] for lab, t in zip(labels, test) if t})})")
    model = make_model()
    rng = np.random.default_rng(a.seed)
    params = model.init(jax.random.PRNGKey(a.seed), jp.zeros((1, CROP, CROP, 3), jp.uint8))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, 500, a.steps)
    opt = optax.adamw(sched, weight_decay=1e-4)
    opt_state = opt.init(params)

    def loss_fn(p, img, heat, weight, reg, cell):
        out = model.apply(p, img)
        z = out[..., 0]
        prob = jax.nn.sigmoid(z)
        is_pos = heat == 1.0
        n_pos = jp.maximum(is_pos.sum(), 1)
        focal = jp.where(is_pos, (1 - prob) ** 2 * jax.nn.log_sigmoid(z),
                         (1 - heat) ** 4 * prob ** 2 * jax.nn.log_sigmoid(-z))
        l_heat = -jp.sum(focal * weight) / n_pos
        b = jp.arange(img.shape[0])
        has = cell[:, 0] >= 0
        pred = out[b, jp.maximum(cell[:, 0], 0), jp.maximum(cell[:, 1], 0), 1:]
        l_reg = jp.sum(has[:, None] * jp.abs(pred - reg)) / n_pos
        return l_heat + l_reg, (l_heat, l_reg)

    @jax.jit
    def step(p, s, *batch):
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, *batch)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss, aux

    t0 = time.time()
    for k in range(a.steps):
        crops = [sample_crop(frames, labels, pos if n < a.batch // 2 else anyf, n < a.batch // 2, rng) for n in range(a.batch)]
        batch = [jp.asarray(np.stack(x)) for x in zip(*crops)]
        params, opt_state, loss, (lh, lr_) = step(params, opt_state, *batch)
        if k % 500 == 0 or k == a.steps - 1:
            say(f"step {k:6d}  loss {float(loss):.4f}  heat {float(lh):.4f}  reg {float(lr_):.4f}  {time.time() - t0:.0f} s")
    (out_dir / "params.pkl").write_bytes(pickle.dumps(jax.device_get(params)))
    cfg = dict(set=set_dir.name, frames=len(labels), held_out=HELD_OUT, thresh=THRESH, steps=a.steps, batch=a.batch,
               lr=a.lr, seed=a.seed, stride=STRIDE, crop=CROP)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    say(f"saved {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--name", required=True, help="writes runs/ball_net/<name>/")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
