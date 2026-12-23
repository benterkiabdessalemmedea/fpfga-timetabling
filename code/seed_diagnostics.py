#!/usr/bin/env python3
"""Diagnostics of the seeding distributions on the 45 replicates of the study (Section 5.2.7): how concentrated is the
relaxed solution xbar compared with the availability prior, how far apart are they, and how good is a randomized
rounding of each as a starting timetable.  Reads the Stage-1 checkpoint written by fpfga_timetabling_cv.py.
Run:  python3 seed_diagnostics.py --out out_study --data ../data/real_sources  ->  out_study/seed_diagnostics.csv + printed summary"""
import argparse, os, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import fpfga_timetabling_cv as M

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out_study"); ap.add_argument("--data", default="../data/real_sources")
a = ap.parse_args()
srcs = [M.load_source(os.path.join(a.data, nm), nm, {}, []) for nm in ("D1", "D2", "D3")]
st = pickle.load(open(os.path.join(a.out, "_checkpoint", "stage1.pkl"), "rb"))
rel_out = st["rel_out"]
reps, source_of = [], []
for s, src in enumerate(srcs):
    for r in range(15):
        reps.append(M.make_replicate(src, r, s)); source_of.append(s)
rows = []
for g, inst in enumerate(reps):
    xbar = rel_out[g][0]
    fp = M.FPData(inst, xbar)
    av = M.FPData(inst, M.availability_prior(inst))
    ent = lambda x: np.mean([np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
                             for p in (x[fp.ptr[i]:fp.ptr[i + 1]] for i in range(inst.n))])
    top = lambda x: np.mean([x[fp.ptr[i]:fp.ptr[i + 1]].max() for i in range(inst.n)])
    tv = np.mean([0.5 * np.abs(xbar[fp.ptr[i]:fp.ptr[i + 1]] - av.xbar[fp.ptr[i]:fp.ptr[i + 1]]).sum() for i in range(inst.n)])
    rng = M.rng_for(0, 81, g)
    S_fp = np.mean([M.evaluate(inst, *fp.sample_solution(rng))[0] for _ in range(60)])
    S_av = np.mean([M.evaluate(inst, *av.sample_solution(rng))[0] for _ in range(60)])
    S_rd = np.mean([M.evaluate(inst, *M.random_solution(inst, rng))[0] for _ in range(60)])
    H_fp = np.mean([M.evaluate(inst, *fp.sample_solution(rng))[1] for _ in range(60)])
    H_av = np.mean([M.evaluate(inst, *av.sample_solution(rng))[1] for _ in range(60)])
    H_rd = np.mean([M.evaluate(inst, *M.random_solution(inst, rng))[1] for _ in range(60)])
    rows.append(dict(gid=g, source=srcs[source_of[g]].name, n=inst.n, support_xbar=ent(xbar), support_av=ent(av.xbar),
                     top_xbar=top(xbar), top_av=top(av.xbar), tv_xbar_av=tv, S_fp=S_fp, S_av=S_av, S_random=S_rd,
                     H_fp=H_fp, H_av=H_av, H_random=H_rd))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "seed_diagnostics.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby("source").mean(numeric_only=True).drop(columns="gid").round(3).T.to_string())
print("all replicates:"); print(df.mean(numeric_only=True).drop("gid").round(3).to_string())

# paired comparison of the three starting distributions over the 45 replicates (replicate means of 60 roundings each);
# two-sided Wilcoxon signed-rank test, Holm over the four tests; written to seed_diagnostics_tests.csv
pairs = [("S", "S_fp", "S_av"), ("S", "S_av", "S_random"), ("H", "H_fp", "H_av"), ("H", "H_av", "H_random")]
tests = []
for metric, x, y in pairs:
    d = df[x] - df[y]
    tests.append(dict(metric=metric, X=x, Y=y, mean_diff=d.mean(), replicates_x_better=int((d > 0).sum() if metric == "S" else (d < 0).sum()),
                      p_wilcoxon=wilcoxon(d, zero_method="wilcox", method="auto").pvalue))
tt = pd.DataFrame(tests)
order = np.argsort(tt.p_wilcoxon.values); m = len(tt); holm = np.empty(m); run = 0.0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * tt.p_wilcoxon.values[i]); holm[i] = min(1.0, run)
tt["p_holm"] = holm
tt.to_csv(os.path.join(a.out, "seed_diagnostics_tests.csv"), index=False)
print(tt.to_string(index=False))
