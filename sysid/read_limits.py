"""Read-only: ask the controller for its configured joint angle/speed/acceleration limits."""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nero_link import connect
r = connect(1.5)
for j in range(1, 8):
    lim = acc = None
    for _ in range(3):
        lim = lim or r.get_joint_angle_vel_limits(j, timeout=3.0, min_interval=0.0)
        acc = acc or r.get_joint_acc_limits(j, timeout=3.0, min_interval=0.0)
        if lim and acc: break
    print(f"J{j}: angle " + ("?" if lim is None else f"{math.degrees(lim.msg.min_angle_limit):7.1f}..{math.degrees(lim.msg.max_angle_limit):6.1f} deg")
          + "  max speed " + ("?" if lim is None else f"{lim.msg.max_joint_spd:5.2f} rad/s")
          + "  max accel " + ("?" if acc is None else f"{acc.msg.max_joint_acc:6.2f} rad/s^2"), flush=True)
st = r.get_arm_status(); print("ctrl mode:", None if st is None else st.msg.ctrl_mode)
