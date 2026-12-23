#!/usr/bin/env python3
"""Pilot used to set the load level nu of the relaxation (Section 4.8).  Three generated instances with the
generator keys 101, 102 and 106 (none of them is a source of the study, whose keys are 1, 2 and 104).  For each nu in
{1, 0.5, 0.3, 0.2, 0.1, 0.05}: solve the relaxation by ASV-FP, then report the mean satisfaction S of 100 randomized
roundings (Eq. 28) and the S of the argmax rounding of the relaxed solution, next to the mean S of 200 random timetables.
Run:  python3 pilot/pilot_nu.py  (from the folder of fpfga_timetabling_cv.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import fpfga_timetabling_cv as M

insts = [M.make_synthetic_source("pilot-A", 123, 10, 101, 0.15), M.make_synthetic_source("pilot-B", 208, 24, 102, 0.15),
         M.make_synthetic_source("pilot-C", 208, 10, 106, 0.30)]
rng = M.rng_for(0, 77)
rand = [np.mean([M.evaluate(i, *M.random_solution(i, rng))[0] for _ in range(200)]) for i in insts]
print("mean S of 200 random timetables (A, B, C):", [round(x, 2) for x in rand])
print("nu | S of the argmax rounding / mean S of 100 randomized roundings (ASV-FP outer iterations), per instance | mean of the three mean S")
for nu in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05):
    row, svals = [], []
    for inst in insts:
        x, st = M.solve_relaxation(inst, 2, nu=nu)
        fp = M.FPData(inst, x)
        r = M.rng_for(0, 78)
        s = float(np.mean([M.evaluate(inst, *fp.sample_solution(r))[0] for _ in range(100)]))
        sm = M.evaluate(inst, fp.mode[0], fp.mode[1])[0]
        svals.append(s)
        row.append(f"{sm:6.2f} / {s:6.2f} ({st['outer']} its, conv {st['converged']})")
    print(f"{nu:4.2f} | " + " | ".join(row) + f" | {np.mean(svals):.3f}", flush=True)
