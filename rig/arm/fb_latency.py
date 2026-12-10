"""Read-only: how stale is the SDK's joint feedback under different control-loop styles?
Uses the adapter's hardware receive timestamp vs host time when we read the value."""
import ctypes, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nero_link import connect
ctypes.windll.winmm.timeBeginPeriod(1)
r = connect(1.5)

def run(style, secs=5.0):
    offs = []; nxt = time.perf_counter()
    while len(offs) < secs * 100:
        r.get_joint_angles(); r.get_arm_status(); ja = r.get_joint_angles()
        if ja is not None: offs.append(time.perf_counter() - ja.timestamp)
        nxt += 0.01
        if style == "busy":
            while time.perf_counter() < nxt: pass
        else:
            while True:
                rem = nxt - time.perf_counter()
                if rem <= 0: break
                time.sleep(min(rem, 0.001) if style == "sleep1ms" else rem)
    o = np.array(offs); lag = (o - o.min()) * 1e3
    print(f"{style:9s}: feedback age above best case  median {np.median(lag):6.1f} ms  p90 {np.percentile(lag,90):6.1f} ms  max {lag.max():6.1f} ms  (drift over run {lag[-50:].mean()-lag[:50].mean():+.1f} ms)", flush=True)

for s in ["sleep", "busy", "sleep1ms", "busy"]:
    run(s)
