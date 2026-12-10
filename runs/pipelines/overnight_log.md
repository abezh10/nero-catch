# Overnight RL log (started 2026-11-20 03:09, deadline ~11:25)

- 04:20 - v1: 6.50M steps, eval success 0%, return 2.69 (rising) | v2: 6.34M steps, eval success 1-2%, return 5.4 | both healthy, keep-awake on
- 05:20 - v1: 12.05M steps, eval success 2-3% (first catches), return ~6 | v2: 11.72M steps, eval success 3%, train success 4%, train return 14.9 (rising) | both healthy, keep-awake on
- 06:20 - v1: 17.63M steps, eval success 0-1%, return ~4.4 (flat) | v2: 17.07M steps, eval success 3-8% (best 8% @16M), train success 7%, train return 20.9 (rising) | both healthy, keep-awake on
- 07:20 - v1: 23.30M steps, eval success 0-1%, return ~1.8 (flat/declining) | v2: 22.59M steps, eval success 5-9% (best 9% @22M), touch 11%, train success 8% (rising) | both healthy, keep-awake on
- 08:20 - v1: 29.05M steps, eval success 0-1% (flat) | v2: 28.20M steps, eval success 4-10% (best 10% @27M, noisy), train success 6% | both healthy, keep-awake on
- 09:20 - v1: 34.81M steps, eval success 0% (flat, plateaued) | v2: 33.82M steps, eval success 2-4%, train success 2%, train return fell 17 -> 6.8 (policy regressed; best_model at 10% @27M is saved) | both healthy, keep-awake on
- 10:20 - v1: 40.59M steps, eval success 0-1% (plateaued) | v2: 39.44M steps, eval success 4-6%, train success 6%, train return recovered to 15.1 | both healthy, keep-awake on
- 11:24 - both runs finished cleanly (v1 46.7M steps, v2 45.4M). Final eval of best policies on 300 fresh throws: v1 caught 1.3%, reached 24.7%; v2 caught 4.3%, reached 24.0%. Videos: runs/rl_v1_best.mp4, runs/rl_v2_best.mp4
