"""Delta4 (mean over T-LESS/TUD-L/ITODD/YCB-V) of paired level-0 differences wrong-full, wrong-absent, absent-full.

Reads revision/results/rev3/wrong_paired/<ds>.json written by lab/paired_bootstrap.py (1000 resamples, seed 0).
Delta4 CI: per-replicate differences averaged across datasets (datasets resampled independently), as in
lab/aggregate_revision2.py.
"""
import json, os.path as osp, sys
import numpy as np

D = ["tless", "tudl", "itodd", "ycbv"]
PAIRS = [("wrong", "full"), ("wrong", "absent"), ("absent", "full")]
src = sys.argv[1] if len(sys.argv) > 1 else "revision/results/rev3/wrong_paired"
js = {d: json.load(open(osp.join(src, f"{d}.json"))) for d in D}
q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
out = {"datasets": D, "ap": {}, "diff": {}}
for v in ["full", "wrong", "absent"]:
    row = {d: (100 * js[d]["variants"][v]["ap"], q(100 * np.asarray(js[d]["replicates"][v]))) for d in D}
    r = np.mean([100 * np.asarray(js[d]["replicates"][v]) for d in D], axis=0)
    row["delta4"] = (float(np.mean([row[d][0] for d in D])), q(r))
    out["ap"][v] = row
for a, b in PAIRS:
    row = {}
    for d in D:
        r = 100 * (np.asarray(js[d]["replicates"][a]) - np.asarray(js[d]["replicates"][b]))
        row[d] = (100 * (js[d]["variants"][a]["ap"] - js[d]["variants"][b]["ap"]), q(r), float(np.mean(r > 0)))
    r = np.mean([100 * (np.asarray(js[d]["replicates"][a]) - np.asarray(js[d]["replicates"][b])) for d in D], axis=0)
    row["delta4"] = (float(np.mean([row[d][0] for d in D])), q(r), float(np.mean(r > 0)))
    out["diff"][f"{a} - {b}"] = row
meta = {d: {k: js[d][k] for k in ("n_images", "n_bootstrap", "seed")} for d in D}
out["meta"] = meta
print(json.dumps(meta))
for v, row in out["ap"].items():
    print(v, " | ".join(f"{k} {p:.2f} [{c[0]:.2f}, {c[1]:.2f}]" for k, (p, c) in row.items()))
for k, row in out["diff"].items():
    print(k, " | ".join(f"{d} {p:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]" for d, (p, c, _) in row.items()))
json.dump(out, open(osp.join(src, "delta4_summary.json"), "w"), indent=1)
