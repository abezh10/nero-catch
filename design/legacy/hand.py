"""Evaluate reference + hand-made designs:  python design/legacy/hand.py <name> [contact] [liner_e]"""
import sys, time, json
sys.path.insert(0, "design/legacy")
import gen
from objective import score_scene, ROOT
H = {
 "v3like": gen.V3_LIKE, "v2like": gen.V2_LIKE,
 "v3like_noroof": {**gen.V3_LIKE, "cap": False},
 "open_deep": dict(z_rim=110, r_mouth=50, r_floor=20, belly_h=0.5, belly_r=45, lip=0, hood_h=0, hood_wrap=180, hood_lean=0, roof=0),
 "open_lip": dict(z_rim=110, r_mouth=55, r_floor=20, belly_h=0.5, belly_r=55, lip=12, hood_h=0, hood_wrap=180, hood_lean=0, roof=0),
 "hood_open": dict(z_rim=90, r_mouth=50, r_floor=20, belly_h=0.4, belly_r=45, lip=0, hood_h=80, hood_wrap=180, hood_lean=0, roof=0),
 "hood_lip": dict(z_rim=90, r_mouth=55, r_floor=20, belly_h=0.5, belly_r=60, lip=12, hood_h=80, hood_wrap=180, hood_lean=-10, roof=0),
}
name = sys.argv[1]; contact = sys.argv[2] if len(sys.argv) > 2 else "stiff"
liner = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "none" else None
t = time.time()
if name in ("v3", "v2t"):
    scene, info = ROOT / f"models/scene_{name}.xml", {}
else:
    scene, info = gen.write_mjcf(H[name], name)
s, res = score_scene(scene, contact=contact, liner=liner)
print(f"{name:14s} contact={contact} liner={liner} score(top3)={s:.3f}  {info}  [{time.time()-t:.0f}s]")
for k, (c, r, n) in res.items(): print(f"   tilt {k[0]:3.0f} aim {k[1]:+3.0f}: {c:2d}/{n} (reach {r})")
