"""Co-design step 3: search the star-cup design with the shape-conditioned policy in the loop (MJX, GPU, closed loop).

Every CMA-ES generation evaluates its whole population in ONE batch: lam designs x n throws, each env reset with
its design (the policy sees the design code and adapts). Same throws for every design within a generation
(common random numbers), new throws each generation. Fitness = full-realism catch rate - mass penalty
(0.02 per 100 g above 100 g; hard cap SC.MAX_MASS_G, 350 g). Mass is the printed mass (--print normal or thin wall,
SC.PRINT_FIT; the policy's env uses it too), or with --print sim the simulator's original, heavier model.
The best designs are re-scored on 2048 held-out throws at the end.
--family loft searches 68-number loft codes (leaning rings, free ring heights; catch/star_cup.py); designs that fail
SC.printable() score -1.

    python scripts/design/star_search.py --run star_sc1_s --gens 60 --lam 16 --n 192
Log: runs/star_search/<tag>.jsonl, best design: runs/star_search/<tag>_best.json  ({"u": [...57 or 68]})
"""
import argparse, json, sys, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()], str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
from catch import star_cup as SC  # noqa: E402
from catch.cam_env import CatchCamMJX  # noqa: E402
from watch_policy import load_policy, newest_params  # noqa: E402
from optimize import CMA  # noqa: E402

STEPS = 260


def make_eval(env, policy):
    def episode(key, u):
        st = env.reset(key, star_u=u)

        def body(c, k):
            st, alive = c
            a, _ = policy(st.obs[None], k)
            st2 = env.step(st, a[0])
            return (st2, alive & (st2.done < 0.5)), st2.metrics["caught"] * alive
        _, caught = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, STEPS))
        return caught.sum() > 0

    @jax.jit
    def run(keys, U):                      # keys (n,), U (lam, 57) -> catch rate per design
        lam, n = U.shape[0], keys.shape[0]
        K = jp.tile(keys, (lam, 1)); UU = jp.repeat(U, n, axis=0)
        ok = jax.vmap(episode)(K, UU)
        return ok.reshape(lam, n).mean(1)
    return run


PRINT = None     # SC.mass_g print_mode (set from --print)


def mass_g(U):
    return np.asarray(jax.vmap(lambda u: SC.mass_g(u, 1.0058, PRINT))(jp.asarray(U)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="shape-conditioned policy run (runs/rl/<run>)")
    ap.add_argument("--params", default=None, help="checkpoint to use (default: the run's params_best.pkl)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gens", type=int, default=60); ap.add_argument("--lam", type=int, default=16)
    ap.add_argument("--n", type=int, default=192); ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--start", default=None, help="JSON with 'u' to start from (default: the middle of the space)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="start instead from a random printable design this far (noise std per number) from --start, drawn with --seed")
    ap.add_argument("--mass_pen", type=float, default=0.02, help="catch-rate cost per 100 g above 100 g (0.05 until 2026-12-25)")
    ap.add_argument("--mass_cap", type=float, default=SC.MAX_MASS_G, help="hard limit (g): heavier designs score -1")
    ap.add_argument("--n_final", type=int, default=2048)
    ap.add_argument("--smooth", type=float, default=0.0, help="penalty per unit roughness above --rough0 (catch_star_cup.roughness)")
    ap.add_argument("--rough0", type=float, default=0.03)
    ap.add_argument("--catcher", default="star", choices=["star", "star_rib"])
    ap.add_argument("--rib_scale", type=float, default=4.0, help="star_rib: rib numbers move this much faster than the wall (CMA step)")
    ap.add_argument("--family", default="radial", choices=["radial", "loft"], help="--catcher star: design family")
    ap.add_argument("--obs", default="v2", choices=["v2", "v3"], help="the policy's observation version")
    ap.add_argument("--aim", default="shortcut", choices=["shortcut", "exact"], help="throw aiming (catch/cam_env.py)")
    ap.add_argument("--print", default="normal", choices=["sim", "normal", "thin"],
                    help="mass model: printed with the normal or thin wall (sim = the original model, until 2026-12-25)")
    a = ap.parse_args()
    global PRINT
    PRINT = None if a.print == "sim" else a.print
    tag = a.tag or f"{a.run}_s{a.seed}"
    out = ROOT / "runs" / "star_search"; out.mkdir(parents=True, exist_ok=True)
    kw = dict(n_cams=2, incup_latch=True, arm="fit", obs=a.obs, aim=a.aim, contact="stiff", tracker="magnus",
              spin_model="magnus", fps=60.0, star_family=a.family, star_print=PRINT)
    env = CatchCamMJX(a.catcher, difficulty="full", **kw)
    ribs, loft = a.catcher == "star_rib", env.star_loft
    path, label = (Path(a.params), Path(a.params).name) if a.params else newest_params(ROOT / "runs/rl" / a.run, "best")
    policy = load_policy(path, env.observation_size, env.action_size)
    run = make_eval(env, policy)
    u0 = np.array(json.loads(Path(a.start).read_text())["u"]) if a.start else np.full(SC.N_CODE, 0.5)
    u0 = SC.to_loft(u0) if loft and len(u0) == SC.N_CODE else u0 if loft else SC.pad_code(u0, ribs)
    if ribs and a.start and np.all(u0[SC.N_CODE:].reshape(SC.NRIB, -1)[:, 2:] == 0):
        u0[SC.N_CODE:] = np.tile([0.5, 0.5] + [0.12] * SC.RIB_NT, SC.NRIB)   # start with small ribs (mass cap)
    if a.jitter > 0:                    # a different starting cup, so separate searches explore separate regions
        jr = np.random.default_rng(a.seed + 7)
        for _ in range(500):
            u = np.clip(u0 + a.jitter * jr.standard_normal(len(u0)), 0, 1)
            if (not loft or SC.printable(u, print_mode=PRINT)[0]) and mass_g(u[None])[0] <= a.mass_cap:
                break
        else:
            sys.exit(f"no printable start within {a.jitter} of {a.start}")
        print(f"[{tag}] start: random printable design, {np.sqrt(np.mean((u - u0) ** 2)):.3f} rms from {a.start}", flush=True)
        u0 = u
    D = np.ones(len(u0)); D[SC.N_CODE:] = a.rib_scale if ribs else 1.0      # search space: u = D * x
    es = CMA(np.clip(u0, 0, 1) / D, a.sigma, a.lam, a.seed)
    rng = np.random.default_rng(a.seed + 100)
    best = None
    print(f"[{tag}] policy {label} | lam {a.lam} x {a.n} throws per generation", flush=True)
    with open(out / f"{tag}.jsonl", "a") as fh:
        for g in range(a.gens):
            t = time.time()
            X = es.ask(); U = np.clip(X * D, 0, 1)
            keys = jax.random.split(jax.random.PRNGKey(int(rng.integers(1 << 30))), a.n)
            c = np.asarray(run(keys, jp.asarray(U, jp.float32)))
            m = mass_g(U)
            rough = np.asarray(jax.vmap(SC.roughness)(jp.asarray(U)))
            unprintable = np.array([loft and not SC.printable(ui, print_mode=PRINT)[0] for ui in U])
            f = c - a.mass_pen * np.maximum(0, m - 100) / 100 - 1.0 * ((m > a.mass_cap) | unprintable) \
                - a.smooth * np.maximum(0, rough - a.rough0)
            es.tell(X, -f + 0.5 * np.sum((X * D - U) ** 2, axis=1))
            for i in range(len(U)):
                rec = dict(gen=g, u=U[i].tolist(), catch=float(c[i]), mass_g=float(m[i]), rough=float(rough[i]), f=float(f[i]),
                           printable=not unprintable[i])
                fh.write(json.dumps(rec) + "\n")
                if best is None or f[i] > best["f"]:
                    best = rec
            fh.flush()
            mean_u = np.clip(es.m * D, 0, 1)
            print(f"[{tag}] gen {g:3d}  catch best {c.max()*100:5.1f}% mean {c.mean()*100:5.1f}%  f best {f.max():.3f}"
                  f"  overall {best['f']:.3f} ({best['catch']*100:.1f}%, {best['mass_g']:.0f} g)  sigma {es.sigma:.3f}"
                  f"  {time.time()-t:.0f}s", flush=True)
            (out / f"{tag}_mean.json").write_text(json.dumps(dict(u=mean_u.tolist(), gen=g)))
    # held-out re-score: CMA mean and the best single sample (noisy winner's curse -> trust the mean more)
    keys = jax.random.split(jax.random.PRNGKey(987654), a.n_final)
    cand = np.stack([np.clip(es.m * D, 0, 1), np.array(best["u"])])
    c = np.concatenate([np.asarray(run(keys[i::4], jp.asarray(cand, jp.float32)))[None] for i in range(4)]).mean(0)
    m = mass_g(cand)
    for name, u, ci, mi in zip(("cma_mean", "best_sample"), cand, c, m):
        print(f"[{tag}] HOLDOUT {name}: catch {ci*100:.1f}%  mass {mi:.0f} g", flush=True)
    rf = np.asarray(jax.vmap(SC.roughness)(jp.asarray(cand)))
    for name, ri in zip(("cma_mean", "best_sample"), rf):
        print(f"[{tag}] HOLDOUT {name}: roughness {ri:.3f}", flush=True)
    bad = np.array([loft and not SC.printable(ui, print_mode=PRINT)[0] for ui in cand])
    k = int(np.argmax(c - a.mass_pen * np.maximum(0, m - 100) / 100 - 1.0 * ((m > a.mass_cap) | bad) - a.smooth * np.maximum(0, rf - a.rough0)))
    (out / f"{tag}_best.json").write_text(json.dumps(dict(u=cand[k].tolist(), catch=float(c[k]), mass_g=float(m[k]), rough=float(rf[k]),
                                                           which=("cma_mean", "best_sample")[k], policy=label, print=a.print)))


if __name__ == "__main__":
    main()
