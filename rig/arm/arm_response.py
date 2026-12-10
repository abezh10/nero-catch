"""Arm-response (system-identification) tests for the Nero over CAN.

Streams joint targets at 100 Hz with move_js (the same way the catching policy will drive the arm) and
logs every 200 Hz feedback frame: joint angles plus each motor's position, velocity, current and torque.

Sequence:
  1. Enable, then move slowly (move_j, low speed) to home (all joints zero), then to the sim's ready pose.
  2. For each selected joint, run that level's tests around the ready pose, holding all other joints.
  3. Move slowly back through home to the starting pose and disable (restores the state the arm was found in).

Levels (each includes the ones below it):
  1  gentle:  +-0.05 rad steps, 1 rad/s ramps over 0.15 rad, 0.02 rad chirp 0.5-4 Hz
  2  medium:  +-0.15 rad steps, 2 rad/s ramps over 0.25 rad, 0.03 rad chirp 0.5-6 Hz
  3  full:    +-0.25 rad steps, vmax ramps over 0.3 rad (the policy's top commanded speed)

Safety: aborts (holds the current pose) if a non-tested joint drifts > 0.08 rad, the tested joint lags its
command by > 0.35 rad, the controller reports an error, or on Ctrl-C.

    python rig/arm/arm_response.py --dry-run              # print the plan, send nothing
    python rig/arm/arm_response.py --level 1               # gentle tests on all joints
    python rig/arm/arm_response.py --level 2 --joints 1 2  # medium tests on J1 and J2
"""
import argparse, ctypes, json, math, os, signal, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

Q_READY = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])          # catch/mjx_env.py
LO = np.array([-2.70526, -1.74, -2.75, -1.01, -2.75, -0.7330383, -1.5707963])   # URDF limits
HI = -LO.copy(); HI[3] = 2.14; HI[5] = 0.8726646
VMAX = np.array([3.14, 3.14, 3.14, 3.14, 3.92, 3.92, 3.92])      # models/build_model.py
DT = 0.01                                                          # 100 Hz, the policy's control rate

LEVELS = {
    1: dict(step=0.05, ramp_v=1.0, ramp_a=0.15, chirp_a=0.02, chirp_f=(0.5, 4.0)),
    2: dict(step=0.15, ramp_v=2.0, ramp_a=0.25, chirp_a=0.03, chirp_f=(0.5, 6.0)),
    3: dict(step=0.25, ramp_v=None, ramp_a=0.30, chirp_a=None, chirp_f=None),   # ramp_v None = vmax
}


def segments(j, lvl):
    """List of (name, offsets[array over time, rad]) for joint j (0-based) at one level."""
    p = LEVELS[lvl]; out = []
    hold = lambda s: np.zeros(int(round(s / DT)))
    for sgn in (+1, -1):
        a = sgn * p["step"]
        out.append((f"step{a:+.2f}", np.concatenate([hold(0.3), np.full(int(0.8 / DT), a), hold(0.8)])))
    v = VMAX[j] if p["ramp_v"] is None else p["ramp_v"]
    for sgn in (+1, -1):
        n = max(2, int(round(p["ramp_a"] / v / DT)))
        up = sgn * np.linspace(0, p["ramp_a"], n + 1)[1:]
        out.append((f"ramp{sgn * v:+.2f}", np.concatenate([hold(0.3), up, np.full(int(0.6 / DT), up[-1]), up[::-1], hold(0.8)])))
    if p["chirp_a"]:
        f0, f1 = p["chirp_f"]; T = 5.0; t = np.arange(0, T, DT)
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * T))
        env = np.minimum(1, np.minimum(t, T - t) / 0.5)              # 0.5 s fade in/out
        out.append((f"chirp{f0:g}-{f1:g}Hz", np.concatenate([hold(0.3), p["chirp_a"] * env * np.sin(phase), hold(0.8)])))
    return out


SPEED_RATES = [2.0, 3.0, 4.0, 5.0]      # commanded cruise speed, rad/s
SPEED_ACC = 60.0                          # commanded acceleration, rad/s^2 (bounded, unlike an instant step)
SPEED_AMP = 0.50                          # rad travelled each way (enough to reach 5 rad/s at 60 rad/s^2)


def trapezoid(A, v, acc):
    """Offsets (rad, at 100 Hz) for a 0 -> A move with cruise speed v and acceleration acc."""
    out, x, vel = [], 0.0, 0.0
    while x < A - 1e-6:
        stop = vel * vel / (2 * acc)
        vel = max(min(vel + acc * DT, v) if A - x > stop else vel - acc * DT, acc * DT)
        x = min(A, x + vel * DT); out.append(x)
    return np.array(out)


def plan_speed(joints):
    """Top-speed test: out-and-back ramps at rising cruise speeds. If the measured peak stops rising, that's the limit.
    Ramps, not instant steps: an instant 20 deg step on J2 caused the 2026-11-22 drop (driver cut-out)."""
    segs = []
    for j in joints:
        for v in SPEED_RATES:
            for sgn in (+1, -1):
                ramp = trapezoid(SPEED_AMP, v, SPEED_ACC)
                off = sgn * np.concatenate([np.zeros(30), ramp, np.full(60, SPEED_AMP), ramp[::-1], np.zeros(80)])
                segs.append((j, f"J{j + 1}_speed{sgn * v:+.1f}", off))
    return segs


def plan(joints, level):
    segs = []
    for j in joints:
        for lvl in range(1, level + 1):
            for name, off in segments(j, lvl):
                segs.append((j, f"J{j + 1}_L{lvl}_{name}", off))
    return segs


class Logger(threading.Thread):
    """Records every new feedback frame (joint angles + all motor states) with host timestamps."""
    def __init__(self, robot):
        super().__init__(daemon=True); self.r = robot; self.rows = []; self.stop = False; self.cmd = None; self.seg = -1

    def run(self):
        last = None
        while not self.stop:
            ja = self.r.get_joint_angles()
            if ja is not None and ja.timestamp != last:
                last = ja.timestamp
                row = [time.perf_counter(), ja.timestamp, self.seg] + list(ja.msg)
                for k in range(1, 8):
                    m = self.r.get_motor_states(k)
                    row += [np.nan] * 5 if m is None else [m.msg.position, m.msg.velocity, m.msg.current, m.msg.torque, m.timestamp]
                row += list(self.cmd) if self.cmd is not None else [np.nan] * 7
                self.rows.append(row)
            time.sleep(0.001)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--joints", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--speed", type=int, default=15, help="speed %% for the slow moves to/from the ready pose")
    ap.add_argument("--payload", default="catcher cup only, ~110 g", help="what is mounted on the flange (saved with the log)")
    ap.add_argument("--speed-test", action="store_true", help="top-speed test instead of the response levels")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-return", action="store_true", help="stay enabled at the ready pose afterwards")
    a = ap.parse_args()
    joints = [j - 1 for j in a.joints]
    if a.speed_test and "--joints" not in sys.argv:
        joints = [4, 5, 6]          # wrist joints only by default; shoulder joints (J1-J4) must be named explicitly
    segs = plan_speed(joints) if a.speed_test else plan(joints, a.level)
    if a.speed_test:
        a.level = 0
    for j, name, off in segs:
        tgt = Q_READY[j] + off
        assert np.all(tgt > LO[j] + 0.05) and np.all(tgt < HI[j] - 0.05), f"{name} leaves joint limits"
    total = sum(len(o) for _, _, o in segs) * DT
    print(f"{len(segs)} test segments on joints {[j + 1 for j in joints]}, level {a.level}: {total:.0f} s of streaming")
    for j, name, off in segs:
        print(f"  {name:28s} {len(off) * DT:5.1f} s  range {off.min():+.3f}..{off.max():+.3f} rad  peak rate {np.abs(np.diff(off)).max() / DT:.2f} rad/s")
    if a.dry_run:
        return

    from nero_link import connect, joints as read_q
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass
    r = connect(1.5)
    q_start = np.array(read_q(r))
    print("start pose (deg):", np.round(np.degrees(q_start), 1))
    # Remember the parked pose (where the arm sits disabled) so a run started from a held pose still parks it.
    park_file = os.path.join(HERE, "parked_pose.json")
    if not any(r.get_joints_enable_status_list()):
        json.dump(q_start.tolist(), open(park_file, "w"))
    elif os.path.exists(park_file):
        q_start = np.array(json.load(open(park_file)))
        print("arm already enabled; will return to the saved parked pose (deg):", np.round(np.degrees(q_start), 1))

    abort = {"why": None, "bad_fb": False}
    signal.signal(signal.SIGINT, lambda *_: abort.update(why="Ctrl-C"))

    def wait_motion(timeout):
        time.sleep(0.5); t0 = time.time()
        while time.time() - t0 < timeout:
            st = r.get_arm_status()
            if st is not None and st.msg.motion_status == 0:
                return True
            if abort["why"]:
                return False
            time.sleep(0.05)
        return False

    def stream_to(target, vel=0.4):
        """Slow joint-space move by streaming move_js targets (cosine-eased, peak speed `vel` rad/s).
        Used instead of move_j, which the controller refuses from 'singular' poses such as the ready pose."""
        q0 = np.array(read_q(r)); target = np.asarray(target, float)
        dist = np.abs(target - q0).max(); T = max(1.0, 1.6 * dist / vel)
        n = int(T / DT); nxt = time.perf_counter()
        for i in range(1, n + 1):
            s_ = 0.5 - 0.5 * np.cos(np.pi * i / n)
            cmd = q0 + s_ * (target - q0)
            r.move_js([float(x) for x in cmd])
            q = np.array(read_q(r))
            if np.abs(q - cmd).max() > 0.25 or abort["why"]:
                for _ in range(30):
                    r.move_js([float(x) for x in q]); time.sleep(DT)
                print("move stopped:", abort["why"] or f"tracking error {np.abs(q - cmd).max():.2f} rad", "; holding at (deg)",
                      np.round(np.degrees(q), 1))
                return False
            nxt += DT
            while (rem := nxt - time.perf_counter()) > 0:
                time.sleep(min(rem, 0.001))
        for _ in range(50):                    # settle on the final target
            r.move_js([float(x) for x in target]); time.sleep(DT)
        return np.abs(np.array(read_q(r)) - target).max() < 0.03

    t0 = time.time()
    while not r.enable():
        if time.time() - t0 > 5:
            sys.exit("could not enable the arm")
        time.sleep(0.05)
    print("enabled")
    if not stream_to(np.zeros(7)):             # home (all joints zero) first, then the ready pose
        print("did not reach home; holding here. Current (deg):", np.round(np.degrees(read_q(r)), 1))
        return
    print("at home")
    if not stream_to(Q_READY) or np.abs(np.array(read_q(r)) - Q_READY).max() > 0.03:
        print("did not reach the ready pose; holding here. Current (deg):", np.round(np.degrees(read_q(r)), 1))
        return
    print("at ready pose")

    log = Logger(r); log.start()
    hold = np.array(read_q(r))
    meta = {"payload": a.payload, "level": a.level, "joints": a.joints, "dt": DT, "q_ready": Q_READY.tolist(), "hold": hold.tolist(),
            "segments": [], "columns": ["t_host", "t_fb", "seg"] + [f"q{k}" for k in range(1, 8)]
            + [f"m{k}_{f}" for k in range(1, 8) for f in ("pos", "vel", "cur", "tau", "ts")] + [f"cmd{k}" for k in range(1, 8)]}

    def send(q):
        log.cmd = q.copy(); r.move_js([float(x) for x in q])

    for _ in range(20):                       # settle into streaming mode at the current pose
        send(hold); time.sleep(DT)
    last_fb = [None, time.perf_counter()]; last_q = [None]
    try:
        for si, (j, name, off) in enumerate(segs):
            lag_ok = max(0.35, float(np.abs(off).max()) + 0.1)   # a step out OR back can briefly lag by its full size
            log.seg = si; meta["segments"].append({"index": si, "joint": j + 1, "name": name, "t_start": time.perf_counter()})
            print(f"  {name}", flush=True)
            nxt = time.perf_counter()
            for o in off:
                cmd = hold.copy(); cmd[j] += o
                send(cmd)
                q = np.array(read_q(r)); dev = np.abs(q - hold); dev[j] = 0
                st = r.get_arm_status()
                ja = r.get_joint_angles()
                fb_age = time.perf_counter() - last_fb[1] if ja is None or ja.timestamp == last_fb[0] else 0.0
                if ja is not None and ja.timestamp != last_fb[0]:
                    last_fb[:] = [ja.timestamp, time.perf_counter()]
                jump = np.abs(q - last_q[0]).max() if last_q[0] is not None else 0.0
                last_q[0] = q
                if fb_age > 0.05 or jump > 0.15:
                    abort["why"] = (f"feedback stalled {fb_age * 1e3:.0f} ms" if fb_age > 0.05 else f"feedback jumped {jump:.2f} rad in one step")
                    abort["bad_fb"] = True
                elif dev.max() > 0.08:
                    abort["why"] = f"joint {int(dev.argmax()) + 1} drifted {dev.max():.3f} rad"
                elif abs(q[j] - cmd[j]) > lag_ok:
                    abort["why"] = f"joint {j + 1} lagged its command by {abs(q[j] - cmd[j]):.3f} rad"
                elif st is not None and any(getattr(st.msg.err_status, f"joint_{k}_angle_limit", False)
                                            or getattr(st.msg.err_status, f"communication_status_joint_{k}", False) for k in range(1, 8)):
                    abort["why"] = "controller reported a joint error"
                if abort["why"]:
                    raise RuntimeError(abort["why"])
                nxt += DT
                # Sleep, never busy-wait: spinning starves the SDK's CAN receive thread and makes the
                # feedback ~370 ms stale (measured with rig/arm/fb_latency.py).
                while (rem := nxt - time.perf_counter()) > 0:
                    time.sleep(min(rem, 0.001))
            meta["segments"][-1]["t_end"] = time.perf_counter()
    except RuntimeError as e:
        if abort.get("bad_fb"):
            # Feedback can't be trusted, so don't command a "hold" at it (that is how the 2026-11-22 abort sent J2
            # toward 0). Keep re-sending the last command that was sent before the fault, then stop sending.
            for _ in range(30):
                send(log.cmd); time.sleep(DT)
            print(f"ABORTED: {e}. Feedback unreliable: re-sent the last command and stopped. CHECK THE ARM.")
        else:
            q = np.array(read_q(r))
            for _ in range(30):
                send(q); time.sleep(DT)
            print(f"ABORTED: {e}. Holding at (deg): {np.round(np.degrees(q), 1)}")
    finally:
        log.stop = True; log.join(1)
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        stem = os.path.join(HERE, "logs", time.strftime("%Y%m%d_%H%M%S") + ("_speed" if a.speed_test else f"_L{a.level}"))
        np.save(stem + ".npy", np.array(log.rows, dtype=float))
        json.dump(meta, open(stem + ".json", "w"), indent=1)
        print(f"saved {len(log.rows)} feedback frames to {stem}.npy")

    if abort["why"] or a.no_return:
        print("arm left enabled, holding position")
        return
    if stream_to(Q_READY) and stream_to(np.zeros(7)) and stream_to(q_start):
        r.disable(); print("returned to the starting pose and disabled")
    else:
        print("did not reach the starting pose; left enabled")


if __name__ == "__main__":
    main()
