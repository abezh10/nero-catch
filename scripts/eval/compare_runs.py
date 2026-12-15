"""Compare two records of scripts/eval/record_catches.py: catch rate with a paired test, and how calmly each catches.

On the same throws (same --seed and --n, and an env change that doesn't alter the throws) the catch rates are
compared pair by pair (McNemar's exact test on the throws only one of them catches). Records on different throws
(e.g. a new throw-aiming rule) are compared unpaired, and the output says so.

    python scripts/eval/compare_runs.py runs/catch_records/star_spec3_s_r3.npz runs/catch_records/star_calm1_s_r3.npz
Prints a side-by-side table and appends it to runs/eval/compare.out.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calm_metrics import KEYS, calm_metrics  # noqa: E402


def main():
    pa, pb = Path(sys.argv[1]), Path(sys.argv[2])
    ra, rb = dict(np.load(pa)), dict(np.load(pb))
    ma, mb = calm_metrics(ra), calm_metrics(rb)
    paired = len(ra["caught"]) == len(rb["caught"]) and np.allclose(ra["bp"][:, 0], rb["bp"][:, 0], atol=1e-5)
    lines = [f"== {pa.stem}  vs  {pb.stem}", f"   A: {ra['policy']}  env '{ra.get('env', '')}'",
             f"   B: {rb['policy']}  env '{rb.get('env', '')}'"]
    ca, cb = ra["caught"], rb["caught"]
    if paired:
        only_a, only_b = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
        p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        test = f"paired on {len(ca)} identical throws: only A caught {only_a}, only B caught {only_b}, McNemar p = {p:.3g}"
    else:
        test = "DIFFERENT throws: unpaired comparison (about +-1 point standard error per rate)"
    lines.append(f"   catch  A {ma['catch'] * 100:5.1f}%   B {mb['catch'] * 100:5.1f}%   ({test})")
    lines.append(f"   bounced out  A {ma['bounced_out'] * 100:4.1f}%  B {mb['bounced_out'] * 100:4.1f}%   never in  "
                 f"A {ma['never_in'] * 100:4.1f}%  B {mb['never_in'] * 100:4.1f}%")
    lines.append(f"   {'metric':16s} {'A median':>9s} {'B median':>9s} {'A p90':>8s} {'B p90':>8s}")
    lines += [f"   {k:16s} {ma[k][0]:9.3f} {mb[k][0]:9.3f} {ma[k][1]:8.3f} {mb[k][1]:8.3f}" for k in KEYS]
    text = "\n".join(lines)
    print(text)
    with (ROOT / "runs" / "eval" / "compare.out").open("a") as f:
        f.write(text + "\n\n")


if __name__ == "__main__":
    main()
