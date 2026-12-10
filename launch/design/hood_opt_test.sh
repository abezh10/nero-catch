#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python - <<'PY'
import sys, time, numpy as np; sys.path.insert(0, "design/legacy")
import hood_opt as ho
from hood_gen import hc
u = ho.from_params(hc.Params(opening_top_at=0.98, opening_top_corner=10.0))
print("roundtrip ok:", np.allclose(ho.to_params(u).opening_top_at, 0.98), "u in box:", bool(((u >= 0) & (u <= 1)).all()), np.round(u, 2))
t = time.time(); o = ho._eval((u, "t_noroof", {})); print("noroof:", o.get("f"), o.get("s"), o.get("mass_g"), o.get("err"), f"{time.time()-t:.0f}s")
o = ho._eval((np.random.default_rng(1).random(len(u)), "t_rand", {})); print("random:", o.get("f"), o.get("s"), o.get("mass_g"), o.get("err"))
PY
