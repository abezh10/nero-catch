import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), *[str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]]
import jax, mujoco, numpy as np
from catch.mjx_env import CatchMJX
from watch_grid import Tile
from watch_policy import load_policy, newest_params
from watch_throws import draw_extras
env = CatchMJX("v2t"); rng = np.random.default_rng(0)
tiles = [Tile(env, np.random.default_rng(i)) for i in range(9)]
path, _ = newest_params(Path("runs/rl/v2t_gpu"), "latest"); policy = load_policy(path, 48, 7)
key = jax.random.PRNGKey(0)
r = mujoco.Renderer(env.mj_model, 200, 320, max_geom=3000); cam = mujoco.MjvCamera(); cam.lookat[:] = [1.6, 0, 0.8]; cam.distance = 4.2; cam.azimuth = 90
T = {"obs": 0, "policy": 0, "physics": 0, "render": 0}
for k in range(100):
    t = time.time(); obs = np.stack([x.obs() for x in tiles]); T["obs"] += time.time() - t
    t = time.time(); key, sk = jax.random.split(key); a = np.asarray(policy(obs, sk)[0]); T["policy"] += time.time() - t
    t = time.time()
    for i, x in enumerate(tiles):
        if x.step(a[i]): x.reset()
    T["physics"] += time.time() - t
    if k % 5 == 0:
        t = time.time()
        for x in tiles:
            r.update_scene(x.d, camera=cam); r.render()
        T["render"] += time.time() - t
print({k: f"{v:.2f}s" for k, v in T.items()}, "for 100 control steps (1 s of play), 20 grid frames")
