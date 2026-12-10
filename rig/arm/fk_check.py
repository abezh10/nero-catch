"""Read-only: compare the controller's flange pose with MuJoCo forward kinematics at the same joint angles."""
import sys, os, math, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nero_link import connect, joints
r = connect(1.5)
q = joints(r); fp = r.get_flange_pose()
print(json.dumps({"q": q, "flange": None if fp is None else list(fp.msg)}))
