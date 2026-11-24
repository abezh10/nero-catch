"""Read-only check of the arm over CAN. Sends no enable or motion commands."""
import math, time, sys
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
from nero_link import connect, joints, motor

r = connect(1.5)
print("firmware:", r.get_firmware(timeout=1.0))
st = r.get_arm_status()
print("arm status:", None if st is None else st.msg)
q = joints(r)
print("joint angles (deg):", None if q is None else [round(math.degrees(x), 2) for x in q])
ja = r.get_joint_angles()
print("joint feedback rate (Hz):", None if ja is None else round(ja.hz, 1))
print("enable status:", r.get_joints_enable_status_list())
for j in range(1, 8):
    m = motor(r, j)
    d = r.get_driver_states(j)
    lim = r.get_joint_angle_vel_limits(j, timeout=1.0)
    acc = r.get_joint_acc_limits(j, timeout=1.0)
    print(f"J{j}: motor(pos,vel,cur,torque)={None if m is None else tuple(round(x,3) for x in m[:4])} hz={None if m is None else round(m[5],1)}"
          f" | temp={None if d is None else (d.msg.foc_temp, d.msg.motor_temp)} vol={None if d is None else d.msg.vol}"
          f" | limits deg=({None if lim is None else round(math.degrees(lim.msg.min_angle_limit),1)}, {None if lim is None else round(math.degrees(lim.msg.max_angle_limit),1)})"
          f" maxspd={None if lim is None else round(lim.msg.max_joint_spd,2)} rad/s acc={None if acc is None else round(acc.msg.max_joint_acc,2)} rad/s^2")
# timing: how often do joint-angle and motor feedback timestamps change over 1 s
t0 = time.perf_counter(); seen_q = set(); seen_m = set()
while time.perf_counter() - t0 < 1.0:
    ja = r.get_joint_angles(); m = r.get_motor_states(1)
    if ja is not None: seen_q.add(ja.timestamp)
    if m is not None: seen_m.add(m.timestamp)
    time.sleep(0.0005)
print(f"distinct updates in 1 s: joint angles {len(seen_q)}, motor 1 {len(seen_m)}")
