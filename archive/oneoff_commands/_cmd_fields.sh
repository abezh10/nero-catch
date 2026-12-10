ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
python - <<'PY' 2>&1 | grep -v -E "^W0|^I0"
import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path.insert(0,".")
import numpy as np, jax
from catch.mjx_env import CatchMJX
e = CatchMJX("v2t"); m = e.mj_model; mx = e.mx
for f in ["body_mass","body_inertia","actuator_gainprm","actuator_biasprm","dof_damping","geom_solref","body_gravcomp","dof_armature"]:
    v = getattr(mx, f, "MISSING")
    print(f, type(v).__name__, getattr(v,"shape",None))
print("nu", m.nu, "gain kp", m.actuator_gainprm[:7,0], "bias", m.actuator_biasprm[:7,:3].tolist())
print("damping", m.dof_damping[:7], "armature", m.dof_armature[:7])
print("forcerange", m.actuator_forcerange[:7].tolist())
print("cup body", m.body("cup").id, m.body_mass[m.body("cup").id], "ball body", e.ball_body, m.body_mass[e.ball_body])
print("ball geom solref", m.geom_solref[m.geom("ball").id], "fps opt.timestep", m.opt.timestep)
PY
