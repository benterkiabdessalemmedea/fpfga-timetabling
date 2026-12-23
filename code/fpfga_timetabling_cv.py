#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fpfga_timetabling_cv.py
=======================

Fixed-point-guided forced genetic algorithm (FP-FGA) for university timetabling, evaluated with the
budget-matched, stratified, cross-validated protocol of the manuscript.  Equation numbers in the docstrings
refer to the manuscript "A Set-Valued Fixed-Point Guided Forced Genetic Algorithm for University Timetabling".

Stage 1 solves a relaxed timetabling model, the inclusion 0 in f(x) + N_C(x) of Eq. (13), with the
accelerated set-valued fixed-point method (ASV-FP, Eqs. (15)-(18)); Newton's method is run on the same
models as a reference.  Stage 2 is a genetic algorithm whose initial population is sampled from the relaxed
solution (Eq. (28)) and whose bounded exhaustive "forced" operator takes its extra candidate values from
that solution and orders genes by their disagreement with it (Eqs. (29)-(30)).  Stage 1 uses no fitness
evaluation; Stage 2 is charged to the evaluation budget B exactly as every other algorithm.

Fourteen algorithms are compared: RS, SA, GA, MA, LNS, BBF, FGA, FGA-V, GFGA and
SA-S, GA-S, FGA-V-S, FP-FGA, AV-FGA.  The suffix -S means "initial solutions sampled from the relaxed solution".
AV-FGA is the control of FP-FGA: the same code path with the relaxed solution replaced by the uniform
distribution on the values at which the instructor is available (no solve, no load information).

IMPORTANT
---------
* The study needs three CSV tables per source (see ``load_source``).  ``build_real_tables.py`` writes them from the two
  timetables of the Department (bdd 1 and bdd 2): the sessions, their types, sections, groups and instructors are real;
  the session sizes, the rooms and the instructor availability are not in those timetables and are generated.
  ``--example-csv DIR`` writes three fully GENERATED demonstration sources in the same format; any number computed from
  them is not a result, and the outputs are stamped "SYNTHETIC EXAMPLE TABLES - NOT RESULTS" when a SYNTHETIC.txt marker
  is present in a source folder.
* Every random stream is derived from the key (seed, kind, replicate, run, algorithm), so the output does not
  depend on the number of workers (only wall-clock times do).

Usage
-----
    python fpfga_timetabling_cv.py --selftest
    python fpfga_timetabling_cv.py --smoke --out smoke_out [--workers 2]
    python fpfga_timetabling_cv.py --example-csv example_data
    python fpfga_timetabling_cv.py --source D1=../data/real_sources/D1 D2=../data/real_sources/D2 \
                                   D3=../data/real_sources/D3 --out out [--config config.json] [--workers 2]

Input tables of one source directory
------------------------------------
sessions.csv      session_id, groups (separated by ';'), instructor, size, room_type, level, session_type
rooms.csv         room_id, type, capacity
availability.csv  instructor, slot, available (0/1)        (optional, Eq. (A1))

Calendar (optional, Section 3.1): a JSON file {"days": 5, "slots_per_day": 6}, passed with --config.  It is NOT
read from the source directories, and one calendar applies to all sources.  Slots are numbered day by day:
slot = day * slots_per_day + period.

Requirements: Python >= 3.10, numpy, pandas, scipy, scikit-learn, matplotlib.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker: wall-clock times stay comparable

import argparse
import concurrent.futures as cf
import dataclasses
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.special import expit

SEED = 2026
BASE_ALGS = ["RS", "SA", "GA", "MA", "LNS", "BBF", "FGA", "FGA-V", "GFGA"]
SEED_KIND = {"SA-S": "fp", "GA-S": "fp", "FGA-V-S": "fp", "FP-FGA": "fp", "AV-FGA": "av"}   # prior used by each
FP_ALGS = list(SEED_KIND)          # initial solutions sampled from "fp" (relaxed solution) or "av" (availability)
ALGS = BASE_ALGS + FP_ALGS         # the first nine keep their identifiers (random streams)
ALG_ID = {a: i for i, a in enumerate(ALGS)}
BASELINES = ["RS", "SA", "GA", "MA", "LNS", "BBF"]
# Table 2 (tuned and fixed settings)
GRID = {
    "SA": ("T0", [0.02, 0.1, 0.5]),
    "GA": ("c", [0.5, 1.0, 2.0]),
    "MA": ("c", [0.5, 1.0, 2.0]),
    "LNS": ("rho_L", [0.02, 0.05, 0.10]),
    "FGA": ("P", [0.15, 0.25, 0.35, 0.50]),
    "FGA-V": ("P", [0.15, 0.25, 0.35, 0.50]),
    "GFGA": ("P", [0.15, 0.25, 0.35, 0.50]),
    "SA-S": ("T0", [0.02, 0.1, 0.5]),
    "GA-S": ("c", [0.5, 1.0, 2.0]),
    "FGA-V-S": ("P", [0.15, 0.25, 0.35, 0.50]),
    "FP-FGA": ("P", [0.15, 0.25, 0.35, 0.50]),
    "AV-FGA": ("P", [0.15, 0.25, 0.35, 0.50]),
}
FIXED = dict(budget=30000, checkpoints=20, runs=3, pop_ga=60, pop_ma=20, T_end=0.002,
             tournament=3, block_m=2, pool_q=4, parents_kappa=3, L_max=60,
             lns_K=8, ma_moves=5, weights=(0.4, 0.2, 0.2, 0.2), n_types=4, n_features=17,
             lam=0.05, mu=0.1, nu=0.1, w_unav=0.5, fp_tol=1e-10, fp_maxit=40, n_tune=6)


def rng_for(*key) -> np.random.Generator:
    """Independent random stream keyed by (SEED, *key); identical for any worker count."""
    return np.random.default_rng([SEED, *[int(k) for k in key]])


# =====================================================================================
# Data loading and preprocessing  (Sections 3.1 and 5.1.1, Appendix B, Eqs. (A1)-(A2))
# =====================================================================================
@dataclass
class Instance:
    """One timetabling instance (a source timetable or a replicate of it)."""
    name: str
    n: int
    T: int
    D: int
    Pd: int
    R: int
    J: int
    G: int
    inc_sess: np.ndarray
    inc_grp: np.ndarray
    inst: np.ndarray
    size: np.ndarray
    type_idx: np.ndarray
    level_idx: np.ndarray
    need: np.ndarray
    room_type: np.ndarray
    cap: np.ndarray
    unav: np.ndarray          # u_{j,t} of Eq. (A1), shape (J, T)
    suit: np.ndarray          # S_i of Eq. (4) as a boolean matrix (n, R)
    adm_pad: np.ndarray       # padded admissible rooms per session
    adm_len: np.ndarray
    n_grp_sess: np.ndarray
    n_no_suitable: int
    ar: np.ndarray            # arange(n)
    gT: np.ndarray            # incidence cell offsets for groups
    iT: np.ndarray            # cell offsets for instructors
    rbase: int
    ncells: int
    nchk: int                 # N_chk of Eq. (2)


def _build_suit(cap, room_type, size, need):
    return (cap[None, :] >= size[:, None]) & (room_type[None, :] == need[:, None])


def _finalize(name, T, D, Pd, R, J, inc_sess, inc_grp, inst, size, type_idx, level_idx, need,
              room_type, cap, unav) -> Instance:
    n = len(inst)
    ug, inc_grp2 = np.unique(inc_grp, return_inverse=True)
    G = len(ug)
    suit = _build_suit(cap, room_type, size, need)
    adm = [np.nonzero(suit[i])[0] for i in range(n)]
    n_no = int(sum(len(a) == 0 for a in adm))
    adm = [a if len(a) else np.arange(R) for a in adm]  # no suitable room: any room, always penalised
    m = max(len(a) for a in adm)
    pad = np.zeros((n, m), dtype=np.int64)
    ln = np.zeros(n, dtype=np.int64)
    for i, a in enumerate(adm):
        pad[i, :len(a)] = a
        ln[i] = len(a)
    ngs = np.bincount(inc_sess, minlength=n)
    return Instance(name, n, T, D, Pd, R, J, G, inc_sess.astype(np.int64), inc_grp2.astype(np.int64),
                    inst.astype(np.int64), size.astype(float), type_idx.astype(np.int64),
                    level_idx.astype(np.int64), need.astype(np.int64), room_type.astype(np.int64),
                    cap.astype(float), unav.astype(np.int64), suit, pad, ln, ngs, n_no,
                    np.arange(n), inc_grp2.astype(np.int64) * T, G * T + inst.astype(np.int64) * T,
                    G * T + J * T, G * T + J * T + R * T, len(inc_sess) + 2 * n)


def load_source(path: str, name: str, cfg: dict, log: list) -> Instance:
    """Read sessions.csv / rooms.csv / availability.csv from ``path`` (see the module docstring)."""
    ses = pd.read_csv(os.path.join(path, "sessions.csv"), dtype=str).fillna("")
    rooms = pd.read_csv(os.path.join(path, "rooms.csv"), dtype=str).fillna("")
    avp = os.path.join(path, "availability.csv")
    av = pd.read_csv(avp) if os.path.exists(avp) else pd.DataFrame(columns=["instructor", "slot", "available"])
    return instance_from_tables(ses, rooms, av, name, cfg, log)


def instance_from_tables(ses: pd.DataFrame, rooms: pd.DataFrame, av: pd.DataFrame, name: str, cfg: dict,
                         log: list) -> Instance:
    """Apply the cleaning and imputation rules of Section 3.1 and build the instance.

    Duplicate session ids and rows without groups, instructor or room type are removed and logged;
    missing sizes are imputed by the median of the session type, Eq. (A2); missing availability is 1, Eq. (A1)."""
    D, Pd = int(cfg.get("days", 5)), int(cfg.get("slots_per_day", 6))
    T = D * Pd                                              # Section 3.1
    n0 = len(ses)
    dup = ses.duplicated("session_id", keep="first")
    if dup.any():
        log.append(f"{name}: removed {int(dup.sum())} duplicate session ids")
    ses = ses[~dup]
    bad = (ses["groups"].str.strip() == "") | (ses["instructor"].str.strip() == "") | (ses["room_type"].str.strip() == "")
    if bad.any():
        log.append(f"{name}: removed {int(bad.sum())} rows without groups, instructor or room type")
    ses = ses[~bad].reset_index(drop=True)
    log.append(f"{name}: {n0} rows read, {len(ses)} sessions kept")
    size_obs = pd.to_numeric(ses["size"], errors="coerce")
    med_by_type = size_obs.groupby(ses["session_type"]).transform("median")   # Eq. (A2)
    size = size_obs.fillna(med_by_type).fillna(size_obs.median())
    log.append(f"{name}: {int(size_obs.isna().sum())} missing sizes imputed (Eq. A2)")
    instr = {k: i for i, k in enumerate(sorted(ses["instructor"].unique()))}
    types = {k: i for i, k in enumerate(sorted(ses["session_type"].unique()))}
    levels = {k: i for i, k in enumerate(sorted(ses["level"].unique()))}
    rtypes = {k: i for i, k in enumerate(sorted(set(rooms["type"]) | set(ses["room_type"])))}
    grp = {}
    inc_s, inc_g = [], []
    for i, g in enumerate(ses["groups"]):
        for token in [t.strip() for t in g.split(";") if t.strip()]:
            inc_s.append(i)
            inc_g.append(grp.setdefault(token, len(grp)))
    cap = pd.to_numeric(rooms["capacity"]).to_numpy(float)
    unav = np.zeros((len(instr), T), dtype=np.int64)
    for _, r in av.iterrows():                               # Eq. (A1): unobserved pairs stay available
        if r["instructor"] in instr and 0 <= int(r["slot"]) < T:
            unav[instr[r["instructor"]], int(r["slot"])] = 1 - int(r["available"])
    return _finalize(name, T, D, Pd, len(rooms), len(instr), np.array(inc_s), np.array(inc_g),
                     ses["instructor"].map(instr).to_numpy(), size.to_numpy(float),
                     ses["session_type"].map(types).to_numpy(), ses["level"].map(levels).to_numpy(),
                     ses["room_type"].map(rtypes).to_numpy(),
                     rooms["type"].map(rtypes).to_numpy(), cap, unav)


def make_replicate(src: Instance, r: int, s: int) -> Instance:
    """Stratified session subsampling, Eq. (31): keep ceil(rho_r N_h) sessions per (level, type) stratum.

    Rooms and instructors are unchanged; groups without any kept session disappear."""
    rng = rng_for(1, s, r)
    rho = rng.uniform(0.70, 0.95)
    strata = src.level_idx * 100 + src.type_idx
    keep = []
    for h in np.unique(strata):
        idx = np.nonzero(strata == h)[0]
        m = int(math.ceil(rho * len(idx)))
        keep.extend(rng.choice(idx, size=min(m, len(idx)), replace=False).tolist())
    keep = np.array(sorted(keep))
    newpos = -np.ones(src.n, dtype=np.int64)
    newpos[keep] = np.arange(len(keep))
    mask = newpos[src.inc_sess] >= 0
    # re-create the group ids from the source's inc_grp (they are re-indexed in _finalize)
    inst = _finalize(f"{src.name}-rep{r}", src.T, src.D, src.Pd, src.R, src.J, newpos[src.inc_sess][mask],
                     src.inc_grp[mask], src.inst[keep], src.size[keep], src.type_idx[keep],
                     src.level_idx[keep], src.need[keep], src.room_type, src.cap, src.unav)
    return inst


def make_synthetic_tables(n_sessions: int, n_rooms: int, key: int, p_unavailable: float = 0.15):
    """Synthetic sessions/rooms/availability tables in the input format.  Used ONLY by the self-test, the
    smoke test and ``--example-csv``; a few rows are deliberately dirty to exercise the cleaning rules."""
    rng = rng_for(99, key)
    T = 30
    n_groups = max(6, n_sessions // 6)
    J = max(6, n_sessions // 5)
    names = ["lecture", "tutorial", "lab"]
    rows = []
    for i in range(n_sessions):
        t = int(rng.integers(0, 3))
        g0 = int(rng.integers(0, n_groups))
        groups = [f"G{g0}"] + ([f"G{(g0 + 1) % n_groups}"] if t == 0 and rng.random() < 0.5 else [])
        size = int(rng.integers(50, 120)) if t == 0 else int(rng.integers(15, 36))
        rows.append(dict(session_id=f"S{i}", groups=";".join(groups), instructor=f"I{int(rng.integers(0, J))}",
                         size=str(size), room_type="lab" if t == 2 else "classroom", level=f"L{int(rng.integers(1, 4))}",
                         session_type=names[t]))
    ses = pd.DataFrame(rows)
    ses.loc[rng.choice(n_sessions, 3, replace=False), "size"] = ""               # missing sizes
    ses = pd.concat([ses, ses.iloc[[0]], ses.iloc[[1]].assign(session_id="Sbad", instructor="")], ignore_index=True)
    rooms = pd.DataFrame(dict(room_id=[f"R{i}" for i in range(n_rooms)],
                              type=["lab" if i % 2 else "classroom" for i in range(n_rooms)],
                              capacity=[str(int(c)) for c in rng.integers(30, 130, n_rooms)]))
    av = pd.DataFrame([dict(instructor=f"I{j}", slot=t, available=int(rng.random() >= p_unavailable))
                       for j in range(J) for t in range(T) if rng.random() < 0.95])   # 5% not observed
    return ses, rooms, av


# generated example sources: (sessions, rooms, generator key, share of unavailable instructor-slot pairs)
EXAMPLE_SOURCES = {"D1": (123, 10, 1, 0.15), "D2": (208, 24, 2, 0.15), "G3": (208, 10, 104, 0.30)}


def make_synthetic_source(name: str, n_sessions: int, n_rooms: int, key: int, p_unavailable: float = 0.15) -> Instance:
    ses, rooms, av = make_synthetic_tables(n_sessions, n_rooms, key, p_unavailable)
    return instance_from_tables(ses, rooms, av, name, {}, [])


# =====================================================================================
# Objective function (Section 3.1, Eqs. (1)-(7))
# =====================================================================================
def evaluate(inst: Instance, tau: np.ndarray, rho: np.ndarray, weights=FIXED["weights"]):
    """Return (S, H) for the solution (tau, rho): satisfaction S, Eq. (6), and hard violations H, Eq. (7).

    The clash excess of Eq. (1) is computed from one bincount: E_g + E_i + E_r =
    N_chk - (number of occupied (resource, slot) cells), which gives s_1 of Eq. (2) directly.
    s_2, s_3 and s_4 follow Eqs. (8), (9) and (10)."""
    cells = np.concatenate((inst.gT + tau[inst.inc_sess], inst.iT + tau, inst.rbase + rho * inst.T + tau))
    nz = np.count_nonzero(np.bincount(cells, minlength=inst.ncells))
    E = inst.nchk - nz                                              # Eq. (1) summed over f in {g, i, r}
    u = int(inst.unav[inst.inst, tau].sum())
    bad = int(inst.n - inst.suit[inst.ar, rho].sum())
    dcnt = np.bincount(inst.inc_grp * inst.D + tau[inst.inc_sess] // inst.Pd, minlength=inst.G * inst.D)
    s4 = float(((dcnt.reshape(inst.G, inst.D) > 0).sum(1) < inst.D).mean())    # Eq. (5)
    s1 = 1.0 - E / inst.nchk                                         # Eq. (2)
    s2 = 1.0 - u / inst.n                                            # Eq. (3)
    s3 = 1.0 - bad / inst.n                                          # Eq. (4)
    w = weights
    S = 100.0 * (w[0] * s1 + w[1] * s2 + w[2] * s3 + w[3] * s4) / sum(w)   # Eq. (6)
    return S, int(E + u + bad)                                       # Eq. (7)


def evaluate_reference(inst: Instance, tau, rho, weights=FIXED["weights"]):
    """Independent pure-Python implementation of Eqs. (1)-(7), used only by the self-test."""
    n = inst.n
    cg, ci, cr = {}, {}, {}
    days = {}
    for s, g in zip(inst.inc_sess, inst.inc_grp):
        cg[(g, tau[s])] = cg.get((g, tau[s]), 0) + 1
        days.setdefault(g, set()).add(tau[s] // inst.Pd)
    for i in range(n):
        ci[(inst.inst[i], tau[i])] = ci.get((inst.inst[i], tau[i]), 0) + 1
        cr[(rho[i], tau[i])] = cr.get((rho[i], tau[i]), 0) + 1
    E = sum(max(0, c - 1) for d in (cg, ci, cr) for c in d.values())
    u = sum(int(inst.unav[inst.inst[i], tau[i]]) for i in range(n))
    bad = sum(0 if inst.suit[i, rho[i]] else 1 for i in range(n))
    s4 = sum(1 for g in range(inst.G) if len(days.get(g, ())) < inst.D) / inst.G
    s1 = 1 - E / (len(inst.inc_sess) + 2 * n)
    s2 = 1 - u / n
    s3 = 1 - bad / n
    S = 100 * (weights[0] * s1 + weights[1] * s2 + weights[2] * s3 + weights[3] * s4) / sum(weights)
    return S, E + u + bad


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Counted evaluator: every call costs one unit of the budget B (Section 3.3).

    Tracks the best solution found and records S*(e) at the L checkpoints ceil(l B / L) of Eq. (33)."""

    def __init__(self, inst: Instance, B: int, L: int = FIXED["checkpoints"]):
        self.inst, self.B, self.L = inst, int(B), L
        self.used = 0
        self.best_S = -1.0
        self.best_x = None
        self.cps = [int(math.ceil(l * self.B / L)) for l in range(1, L + 1)]
        self.trace = np.full(L, np.nan)
        self._ci = 0

    def __call__(self, x):
        if self.used >= self.B:
            raise BudgetExhausted
        self.used += 1
        S, H = evaluate(self.inst, x[0], x[1])
        if S > self.best_S:
            self.best_S, self.best_x = S, x.copy()
        while self._ci < self.L and self.used >= self.cps[self._ci]:
            self.trace[self._ci] = self.best_S
            self._ci += 1
        return S

    @property
    def left(self):
        return self.B - self.used


# =====================================================================================
# Random admissible values and initial solutions
# =====================================================================================
def rand_value(inst: Instance, i: int, rng) -> tuple:
    """A random admissible (slot, room) value for gene i: any slot, a room of S_i (Section 3.2)."""
    return int(rng.integers(inst.T)), int(inst.adm_pad[i, int(rng.integers(inst.adm_len[i]))])


def random_solution(inst: Instance, rng) -> np.ndarray:
    tau = rng.integers(0, inst.T, inst.n)
    rho = inst.adm_pad[inst.ar, (rng.random(inst.n) * inst.adm_len).astype(np.int64)]
    return np.stack((tau, rho)).astype(np.int64)


def initial_solutions(inst: Instance, gid: int, run: int, k: int = FIXED["pop_ga"]):
    """The same initial solutions are given to all algorithms of one (replicate, run) pair."""
    rng = rng_for(3, gid, run)
    return [random_solution(inst, rng) for _ in range(k)]


# =====================================================================================
# Gene features and learned gene selection (Section 4.7 and Appendix D, Eqs. (A5)-(A7))
# =====================================================================================
def gene_features(inst: Instance, x: np.ndarray) -> np.ndarray:
    """The 17 features phi_i(x) of every gene (Section 3.4)."""
    tau, rho = x[0], x[1]
    n, T = inst.n, inst.T
    cg = np.bincount(inst.gT + tau[inst.inc_sess], minlength=inst.G * T)
    clash_g = np.bincount(inst.inc_sess, weights=(cg[inst.gT + tau[inst.inc_sess]] - 1).astype(float), minlength=n)
    ci = np.bincount(inst.inst * T + tau, minlength=inst.J * T)
    clash_i = ci[inst.inst * T + tau] - 1
    cr = np.bincount(rho * T + tau, minlength=inst.R * T)
    clash_r = cr[rho * T + tau] - 1
    unavail = inst.unav[inst.inst, tau]
    unsuit = (~inst.suit[inst.ar, rho]).astype(float)
    dcnt = np.bincount(inst.inc_grp * inst.D + tau[inst.inc_sess] // inst.Pd, minlength=inst.G * inst.D)
    full = (dcnt.reshape(inst.G, inst.D) > 0).sum(1) == inst.D
    every_day = (np.bincount(inst.inc_sess, weights=full[inst.inc_grp].astype(float), minlength=n) > 0).astype(float)
    slack = (inst.cap[rho] - inst.size) / inst.cap[rho]
    nsize = inst.size / inst.size.max()
    slot_load = np.bincount(tau, minlength=T)[tau] * T / n
    day = (tau // inst.Pd) / max(inst.D - 1, 1)
    pos = (tau % inst.Pd) / max(inst.Pd - 1, 1)
    inst_load = np.bincount(inst.inst, minlength=inst.J)[inst.inst] / n
    onehot = np.zeros((n, FIXED["n_types"]))
    onehot[inst.ar, np.minimum(inst.type_idx, FIXED["n_types"] - 1)] = 1.0
    F = np.column_stack([clash_g, clash_i, clash_r, unavail, unsuit, every_day, slack, nsize, slot_load,
                         day, pos, inst_load, inst.n_grp_sess.astype(float), onehot])
    assert F.shape[1] == FIXED["n_features"]
    return F


def violation_counts(inst: Instance, x: np.ndarray) -> np.ndarray:
    """Number of violated checks per gene (clashes, unavailability, unsuitable room): ordering of FGA-V."""
    F = gene_features(inst, x)
    return (F[:, 0] > 0).astype(float) + (F[:, 1] > 0) + (F[:, 2] > 0) + F[:, 3] + F[:, 4]


def label_parents(inst: Instance, gid: int, tag: int, run_sa) -> tuple:
    """Gene labels of Eq. (A5) on six parents: two random, two SA(1500) and two SA(6000) outputs (T0 = 0.1).

    Offline: these evaluations are charged to no algorithm."""
    rng = rng_for(7, gid, tag)
    parents = [random_solution(inst, rng) for _ in range(2)]
    for budget in (1500, 1500, 6000, 6000):
        ev = Evaluator(inst, budget)
        run_sa(inst, ev, rng, random_solution(inst, rng), T0=0.1)
        parents.append(ev.best_x)
    X, y = [], []
    for x in parents:
        S0, _ = evaluate(inst, x[0], x[1])
        F = gene_features(inst, x)
        lab = np.zeros(inst.n, dtype=int)
        for i in range(inst.n):
            best = -1.0
            for _ in range(8):                          # V_i: 8 random admissible values
                v = rand_value(inst, i, rng)
                cand = x.copy()
                cand[0, i], cand[1, i] = v
                best = max(best, evaluate(inst, cand[0], cand[1])[0])
            lab[i] = int(best > S0)                     # Eq. (A5)
        X.append(F)
        y.append(lab)
    return np.vstack(X), np.concatenate(y)


class GeneClassifier:
    """Logistic regression of Eqs. (A6)-(A7) on features standardised with training statistics, Appendix D."""

    def __init__(self):
        self.mean = self.std = self.w = None
        self.b = 0.0
        self.constant = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.mean = X.mean(0)
        self.std = X.std(0)
        self.std[self.std == 0] = 1.0                    # Appendix D
        if len(np.unique(y)) < 2:
            self.constant = float(y.mean())              # degenerate training labels: constant score
            self.w = np.zeros(X.shape[1])
            return self
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)   # Eq. (A7)
        lr.fit((X - self.mean) / self.std, y)
        self.w, self.b = lr.coef_[0].copy(), float(lr.intercept_[0])
        return self

    def proba(self, X):
        if self.constant is not None:
            return np.full(len(X), self.constant)
        a = ((X - self.mean) / self.std) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-a))                  # Eq. (A6)

    def state(self):
        return dict(mean=self.mean, std=self.std, w=self.w, b=self.b, constant=self.constant)

    @staticmethod
    def from_state(s):
        c = GeneClassifier()
        c.mean, c.std, c.w, c.b, c.constant = s["mean"], s["std"], s["w"], s["b"], s["constant"]
        return c


# =====================================================================================
# Stage 1 - relaxed timetabling and its set-valued fixed-point solution (Sections 3.2 and 4.8, Eqs. (8)-(18) and (27))
# =====================================================================================
def relax_ptr(inst: "Instance") -> np.ndarray:
    """Offsets of the variable blocks: session i owns the indices ptr[i] .. ptr[i + 1] - 1 (T * |S_i| of them)."""
    return np.concatenate(([0], np.cumsum(inst.adm_len * inst.T))).astype(np.int64)


def room_index(inst: "Instance") -> np.ndarray:
    """kidx[i, r] = position of room r in the admissible list S_i of session i (-1 if r is not admissible)."""
    kidx = -np.ones((inst.n, inst.R), dtype=np.int64)
    for i in range(inst.n):
        kidx[i, inst.adm_pad[i, :inst.adm_len[i]]] = np.arange(inst.adm_len[i])
    return kidx


class RelaxModel:
    """Relaxed timetabling model of Eqs. (8)-(10).

    Variable (i, t, k) is the weight of placing session i in slot t and in the k-th admissible room of S_i; its
    index is ptr[i] + t |S_i| + k.  Row c of the incidence matrix A, Eq. (9), is a (group, slot),
    (instructor, slot) or (room, slot) cell, numbered as the cells of ``evaluate``.  c is the linear
    unavailability cost of Eq. (10).

    Consistency with the objective, Eq. (21): at the vertex e(x) of C that encodes a discrete timetable x,
    sum_c max((A e)_c - 1, 0) equals the clash excess E of Eq. (1) and c^T e = w u, with u the number of sessions
    placed at a slot where their instructor is unavailable (checked by the self-test).  The penalty of the
    relaxation uses the lower load level nu = FIXED['nu'] instead of the capacity 1, which keeps the model
    sensitive to loads well below capacity (Section 3.5)."""

    def __init__(self, inst: "Instance", w_unav: float = FIXED["w_unav"]):
        T = inst.T
        self.ptr = relax_ptr(inst)
        self.N = N = int(self.ptr[-1])
        self.var_s = np.repeat(inst.ar, np.diff(self.ptr))
        loc = np.arange(N) - self.ptr[self.var_s]
        self.var_t = loc // inst.adm_len[self.var_s]
        self.var_k = loc % inst.adm_len[self.var_s]
        self.var_r = inst.adm_pad[self.var_s, self.var_k]
        rows, cols = [], []
        for s, g in zip(inst.inc_sess, inst.inc_grp):                         # (group, slot) cells
            v = np.arange(self.ptr[s], self.ptr[s + 1])
            rows.append(g * T + self.var_t[v])
            cols.append(v)
        allv = np.arange(N)
        rows.append(inst.G * T + inst.inst[self.var_s] * T + self.var_t)      # (instructor, slot) cells
        cols.append(allv)
        rows.append(inst.rbase + self.var_r * T + self.var_t)                 # (room, slot) cells
        cols.append(allv)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(inst.ncells, N))
        self.c = w_unav * inst.unav[inst.inst[self.var_s], self.var_t].astype(float)   # Eq. (10)
        self.kidx = room_index(inst)
        self.inst = inst

    def vertex(self, x: np.ndarray) -> np.ndarray:
        """0/1 vector e(x) of the discrete solution x = (tau, rho): the vertex of C that encodes it."""
        inst = self.inst
        idx = self.ptr[:-1] + x[0] * inst.adm_len + self.kidx[inst.ar, x[1]]
        v = np.zeros(self.N)
        v[idx] = 1.0
        return v


class Relaxation:
    """Smooth relaxation 0 in f(x) + N_C(x) of the timetabling problem, Eq. (13).

    Variables x >= 0 with one simplex per session (set C, Eq. (8)).  ``b`` is a constant cell load; it is zero
    here because every session is free.  The solver implements the Newton scheme (order 1, Eq. (16) with w = 0)
    and the cubic scheme realised by the set-valued fixed-point iteration of Eqs. (17)-(18) (order 2, ASV-FP).
    The study uses mu = 0.1, lambda = 0.05, nu = 0.1 and w_u = 0.5 (FIXED; Section 4.8 of the article); the
    default nu = 1.0 of this constructor is not used by the pipeline, which passes FIXED["nu"].
    """

    def __init__(self, inst, free, load_fixed, lam=0.05, mu=0.1, nu=1.0):
        self.inst, self.lam, self.mu, self.nu = inst, lam, mu, nu
        free = np.asarray(free)
        segs = [np.arange(inst.ptr[s], inst.ptr[s + 1]) for s in free]
        self.cols = np.concatenate(segs)
        lens = np.array([len(s) for s in segs])
        self.ptr = np.concatenate([[0], np.cumsum(lens)])
        self.m, self.N = len(free), len(self.cols)
        self.A = inst.A[:, self.cols].tocsr()
        self.At = self.A.T.tocsr()
        self.c = inst.c[self.cols]
        self.b = load_fixed
        self.sess_of = np.repeat(np.arange(self.m), lens)
        self.kmax = lens.max()
        self.mask = np.arange(self.kmax)[None, :] < lens[:, None]
        self.stats = dict(fista=0, factor=0, backsolve=0, qp=0, fallback=0, safeguard=0)

    # ---- projection onto the product of simplices (normal cone N_C, Eq. (13))
    def proj(self, y):
        """Euclidean projection P_C(y) onto C (sorting algorithm per simplex)."""
        M = np.full((self.m, self.kmax), -1e18)
        M[self.mask] = y
        U = -np.sort(-M, axis=1)
        css = np.cumsum(U, axis=1) - 1.0
        ind = np.arange(1, self.kmax + 1)[None, :]
        rho = (U - css / ind > 0).sum(1)
        theta = css[np.arange(self.m), rho - 1] / rho
        return np.maximum(M - theta[:, None], 0.0)[self.mask]

    # ---- smooth penalty and its derivatives, Eq. (11)
    def phi(self, u):
        """phi_mu(u) = (1/2) (mu ln(1+e^{u/mu}))^2 and derivatives, Eq. (11)."""
        mu = self.mu
        z = u / mu
        s = mu * np.logaddexp(0.0, z)
        sg = expit(z)
        s2 = sg * (1 - sg) / mu
        s3 = sg * (1 - sg) * (1 - 2 * sg) / mu ** 2
        return s * sg, sg * sg + s * s2, 3 * sg * s2 + s * s3

    def load(self, x):
        """Cell loads L(x) = A x + b, Eq. (9)."""
        return self.A @ x + self.b

    def f(self, x):
        """f(x) = grad Phi(x) = A^T phi'(Ax + b - nu) + c + lam x, Eq. (13)."""
        return self.At @ self.phi(self.load(x) - self.nu)[0] + self.c + self.lam * x

    def residual(self, x):
        """Natural residual ||x - P_C(x - f(x))||_inf, Definition 3 and Eq. (27)."""
        return float(np.max(np.abs(x - self.proj(x - self.f(x)))))

    def make_op(self, x):
        """Derivative data at x: phi'' and phi''' (derivatives of Eq. (11)), H x."""
        p1, p2, p3 = self.phi(self.load(x) - self.nu)
        op = dict(p2=p2, p3=p3, fx=self.At @ p1 + self.c + self.lam * x, x=x, cache=None)
        op["Hx"] = self.Hmv(op, x)
        return op

    def Hmv(self, op, d):
        """Hessian-vector product grad f(x) d = A^T (phi'' * A d) + lam d (derivative of Eq. (13))."""
        return self.At @ (op["p2"] * (self.A @ d)) + self.lam * d

    def Q(self, op, d):
        """Second-order term (1/2) grad^2 f(x)[d, d] = (1/2) A^T(phi''' (A d)^2) (second derivative of Eq. (13))."""
        Ad = self.A @ d
        return 0.5 * (self.At @ (op["p3"] * Ad * Ad))

    # ---- linear sub-problem  y in S_k(w), Eq. (16)
    def _lipschitz(self, op):
        v = np.ones(self.N) / math.sqrt(self.N)
        for _ in range(25):
            w = self.Hmv(op, v)
            lam = np.linalg.norm(w)
            v = w / lam
        return 1.1 * lam

    def _fista(self, op, g, y0, tol, maxit=4000):
        """Accelerated projected gradient (with restart) on the QP of Eq. (16)."""
        if "L" not in op:
            op["L"] = self._lipschitz(op)
        L, xk = op["L"], op["x"]
        y, z, t = y0.copy(), y0.copy(), 1.0
        for _ in range(maxit):
            grad = g + self.Hmv(op, z - xk)
            yn = self.proj(z - grad / L)
            self.stats["fista"] += 1
            if L * np.max(np.abs(z - yn)) <= tol:
                return yn
            if np.dot(z - yn, yn - y) > 0:
                t, z = 1.0, yn.copy()
            else:
                tn = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
                z = yn + ((t - 1) / tn) * (yn - y)
                t = tn
            y = yn
        return y

    def _polish(self, op, g, support):
        """Active-set (KKT) solve of Eq. (16) on a guessed support; None if rejected.

        On the support sigma the QP optimality system is
            H_ss y + B^T nu = -(g - H x_k)_s ,   B y = 1 ,        H_ss = lam I + At^T At,
        with At = diag(sqrt(phi'')) A_s.  H_ss^{-1} is applied through the
        Woodbury identity, which needs only one dense Cholesky factorisation of
        the (cells x cells) matrix lam I + At At^T and one small Schur
        complement B H^{-1} B^T.  y is accepted only if it is non-negative and
        the multipliers of the inactive entries are non-negative (exact KKT
        conditions of Eq. (16)).  The factors are cached and reused when the
        support is unchanged, so a correction step with the same operator costs
        back-substitutions only.
        """
        idx = np.flatnonzero(support)
        if len(idx) < self.m or np.any(np.bincount(self.sess_of[idx], minlength=self.m) == 0):
            return None
        C = op["cache"]
        so = self.sess_of[idx]
        if C is None or not np.array_equal(C["idx"], idx):
            Ah = (sp.diags(np.sqrt(op["p2"])) @ self.A[:, idx]).tocsr()
            M = (Ah @ Ah.T).toarray()
            M[np.diag_indices_from(M)] += self.lam
            try:
                cf = cho_factor(M)
            except np.linalg.LinAlgError:
                return None
            Bt = np.zeros((len(idx), self.m))
            Bt[np.arange(len(idx)), so] = 1.0
            W = (Bt - Ah.T @ cho_solve(cf, Ah @ Bt)) / self.lam
            slu = lu_factor(np.add.reduceat(W[np.argsort(so, kind="stable")], 
                                            np.concatenate([[0], np.cumsum(np.bincount(so, minlength=self.m))[:-1]]), axis=0))
            C = dict(idx=idx, Ah=Ah, cf=cf, W=W, slu=slu)
            op["cache"] = C
            self.stats["factor"] += 1
        rhs1 = -(g[idx] - op["Hx"][idx])
        hr = (rhs1 - C["Ah"].T @ cho_solve(C["cf"], C["Ah"] @ rhs1)) / self.lam
        nu = lu_solve(C["slu"], np.bincount(so, weights=hr, minlength=self.m) - 1.0)
        self.stats["backsolve"] += 1
        ys = hr - C["W"] @ nu
        if ys.min() < -1e-11:
            return None
        y = np.zeros(self.N)
        y[idx] = np.maximum(ys, 0.0)
        if np.max(np.abs(np.bincount(self.sess_of, weights=y, minlength=self.m) - 1.0)) > 1e-9:
            return None
        red = g + self.Hmv(op, y - op["x"]) + nu[self.sess_of]
        inactive = np.ones(self.N, bool)
        inactive[idx] = False
        if inactive.any() and red[inactive].min() < -1e-9:
            return None
        return y

    def solve_qp(self, op, g, y0, direct):
        """Solve y in S_k(w): min_C 1/2 (y-x_k)^T H (y-x_k) + g^T (y-x_k), Eq. (16)."""
        self.stats["qp"] += 1
        if direct:
            y = self._polish(op, g, y0 > 1e-12)
            if y is not None:
                return y
        yy = y0
        for tol in (1e-4, 1e-7, 1e-10, 1e-12):
            yy = self._fista(op, g, yy, tol)
            y = self._polish(op, g, yy > 1e-12)
            if y is not None:
                return y
        self.stats["fallback"] += 1
        return yy

    # ---- Newton (order 1) and ASV-FP (order 2) outer loops
    def solve(self, x0, order=2, q=2, tol=1e-10, maxit=40, ref=None):
        """Solve 0 in f(x)+N_C(x).  order=1: Newton, Eq. (16) with w = 0; order=2: ASV-FP.

        One outer iteration assembles the derivatives once, computes the Newton
        point z_1 in S_k(0) and, for order 2, q-1 corrections
        z_{j+1} in Theta_k(z_j) (fixed-point map, Eqs. (17)-(18)).  A residual
        safeguard falls back to the Newton point and then to damping.
        Returns (x, history); history rows carry the data of Table 5.
        """
        x = self.proj(x0)
        r = self.residual(x)
        hist = []
        for k in range(maxit + 1):
            st = self.stats
            hist.append(dict(k=k, res=r, err=(np.linalg.norm(x - ref) if ref is not None else np.nan),
                             factor=st["factor"], backsolve=st["backsolve"], fista=st["fista"]))
            if r <= tol or k == maxit:
                break
            op = self.make_op(x)
            direct = r < 0.05
            z1 = self.solve_qp(op, op["fx"], x, direct)
            z = z1
            if order >= 2:
                for _ in range(q - 1):
                    zn = self.solve_qp(op, op["fx"] + self.Q(op, z - x), z, True)
                    done = np.max(np.abs(zn - z)) <= 1e-15
                    z = zn
                    if done:
                        break
            rn = self.residual(z)
            if rn > r and r > 1e-9:
                self.stats["safeguard"] += 1
                z, rn = z1, self.residual(z1)
                tau = 1.0
                while rn > r and tau > 1e-3:
                    tau *= 0.5
                    z = x + tau * (z1 - x)
                    rn = self.residual(z)
            x, r = z, rn
        return x, hist


def solve_relaxation(inst: "Instance", order: int = 2, q: int = 2, nu: float = None):
    """Solve 0 in f(x) + N_C(x), Eq. (13), from the uniform start.  order=2: ASV-FP, order=1: Newton.

    Returns (x, stats); ``stats`` carries the counts and the wall-clock time of the solve.  No call of the
    objective ``evaluate`` is made: the solve uses only the model data A and c."""
    model = RelaxModel(inst)
    rel = Relaxation(model, np.arange(inst.n), np.zeros(inst.ncells), FIXED["lam"], FIXED["mu"],
                     FIXED["nu"] if nu is None else nu)
    x0 = np.repeat(1.0 / np.diff(model.ptr), np.diff(model.ptr))
    t0 = time.perf_counter()
    x, hist = rel.solve(x0, order=order, q=q, tol=FIXED["fp_tol"], maxit=FIXED["fp_maxit"])
    dt = time.perf_counter() - t0
    st = dict(solver="ASV-FP" if order == 2 else "Newton", outer=len(hist) - 1, factor=rel.stats["factor"],
              backsolve=rel.stats["backsolve"], fista=rel.stats["fista"], safeguard=rel.stats["safeguard"],
              fallback=rel.stats["fallback"], residual=float(hist[-1]["res"]),
              converged=int(hist[-1]["res"] <= FIXED["fp_tol"]), time=dt, N=model.N, cells=inst.ncells)
    return x, st


class FPData:
    """The relaxed solution xbar and the three ways the algorithms use it (Eqs. (28)-(30))."""

    def __init__(self, inst: "Instance", xbar: np.ndarray):
        self.n, self.T = inst.n, inst.T
        self.ptr = relax_ptr(inst)
        self.adm_len, self.adm_pad = inst.adm_len, inst.adm_pad
        self.kidx = room_index(inst)
        self.xbar = np.maximum(np.asarray(xbar, float), 0.0)
        self.cum, self.top = [], np.empty(inst.n)
        tau, rho = np.empty(inst.n, dtype=np.int64), np.empty(inst.n, dtype=np.int64)
        for i in range(inst.n):
            seg = self.xbar[self.ptr[i]:self.ptr[i + 1]]
            cs = np.cumsum(seg)
            self.cum.append(cs / cs[-1])
            j = int(np.argmax(seg))
            self.top[i] = seg[j]
            tau[i], rho[i] = j // inst.adm_len[i], inst.adm_pad[i, j % inst.adm_len[i]]
        self.mode = np.stack((tau, rho))                       # argmax rounding of every session

    def sample(self, i: int, rng) -> tuple:
        """One value (slot, room) for gene i drawn with probability xbar_{i,v}: randomized rounding, Eq. (28)."""
        cs = self.cum[i]
        j = min(int(np.searchsorted(cs, rng.random(), side="right")), len(cs) - 1)
        L = int(self.adm_len[i])
        return int(j // L), int(self.adm_pad[i, j % L])

    def sample_solution(self, rng) -> np.ndarray:
        """A whole timetable by randomized rounding, Eq. (28)."""
        tau, rho = np.empty(self.n, dtype=np.int64), np.empty(self.n, dtype=np.int64)
        for i in range(self.n):
            tau[i], rho[i] = self.sample(i, rng)
        return np.stack((tau, rho))

    def mass(self, x: np.ndarray) -> np.ndarray:
        """xbar_{i, v_i(x)}: the relaxed weight of the value each gene currently holds."""
        idx = self.ptr[:-1] + x[0] * self.adm_len + self.kidx[np.arange(self.n), x[1]]
        return self.xbar[idx]

    def disagreement(self, x: np.ndarray) -> np.ndarray:
        """d_i(x) = 1 - xbar_{i, v_i(x)} / max_v xbar_{i,v}, Eq. (29): 0 on a mode of the relaxed distribution."""
        return 1.0 - self.mass(x) / self.top


def initial_solutions_fp(inst: "Instance", fp: FPData, gid: int, run: int, k: int = FIXED["pop_ga"]):
    """Seeded initial population: k independent randomized roundings of xbar, Eq. (28).

    The argmax rounding ``fp.mode`` is not used: on the pilot instances it was worse than a random timetable
    (the relaxed distribution is diffuse, so its mode ignores clashes).  The same seeded solutions are given
    to all seeded algorithms of one (replicate, run) pair."""
    rng = rng_for(5, gid, run)
    return [fp.sample_solution(rng) for _ in range(k)]


def availability_prior(inst: "Instance") -> np.ndarray:
    """Control distribution of AV-FGA: uniform on the values (slot, room) at which the session's instructor is
    available, zero elsewhere; no solve and no load information.  Same layout as the relaxed solution."""
    ptr = relax_ptr(inst)
    lens = np.diff(ptr)
    var_s = np.repeat(inst.ar, lens)
    var_t = (np.arange(ptr[-1]) - ptr[var_s]) // inst.adm_len[var_s]
    w = 1.0 - inst.unav[inst.inst[var_s], var_t].astype(float)
    w[np.repeat(np.add.reduceat(w, ptr[:-1]) == 0, lens)] = 1.0     # instructor never available: uniform
    return w / np.repeat(np.add.reduceat(w, ptr[:-1]), lens)


# =====================================================================================
# Algorithms (Sections 4.5-4.6, Eqs. (23)-(26))
# =====================================================================================
def move_candidate(inst, x, rng):
    """SA neighbour: re-assign one gene to a random admissible value or swap the slots of two genes."""
    c = x.copy()
    if rng.random() < 0.5 or inst.n < 2:
        i = int(rng.integers(inst.n))
        c[0, i], c[1, i] = rand_value(inst, i, rng)
    else:
        i, j = rng.choice(inst.n, 2, replace=False)
        c[0, i], c[0, j] = x[0, j], x[0, i]
    return c


def run_rs(inst, ev, rng, init, **_):
    try:
        while True:
            ev(random_solution(inst, rng))
    except BudgetExhausted:
        pass


def run_sa(inst, ev, rng, x0, T0=0.1, **_):
    """Simulated annealing with the acceptance rule and cooling of Eq. (23)."""
    T_end = FIXED["T_end"]
    try:
        x, S = x0.copy(), ev(x0)
        while True:
            Tk = T0 * (T_end / T0) ** (ev.used / ev.B)
            cand = move_candidate(inst, x, rng)
            Sc = ev(cand)
            d = S - Sc                                  # Delta Psi = Psi(cand) - Psi(x)
            if d <= 0 or rng.random() < math.exp(-d / Tk):
                x, S = cand, Sc
    except BudgetExhausted:
        pass


def _tournament(fit, rng, k=FIXED["tournament"]):
    idx = rng.integers(0, len(fit), k)
    return int(idx[int(np.argmax([fit[i] for i in idx]))])


def forced_operator(inst, ev, rng, x, order, P, m=FIXED["block_m"], q=FIXED["pool_q"], L_max=FIXED["L_max"],
                    draw=None):
    """Bounded exhaustive operator applied to one parent: Eqs. (24)-(26).

    |G| = floor(P n) genes are taken from ``order``; L = min(floor(|G|/m), L_max) blocks of m genes
    (capped by the evaluations left in the budget); every block enumerates the A(q, m) arrangements of
    a pool of q values (the block's m current values plus q - m admissible values drawn by ``draw``: uniformly
    at random in FGA, from the relaxed distribution xbar, Eq. (28), in FP-FGA).  The identity
    arrangement is evaluated and charged but excluded from the arg max of Eq. (26).
    Returns the best single-block candidate and the joint offspring x^J as (x, S) pairs.
    Cost: L * A(q, m) + 1 evaluations, Eq. (24)."""
    A = math.perm(q, m)
    nG = int(math.floor(P * inst.n))
    L = min(nG // m, L_max)
    L = min(L, max(0, (ev.left - 1) // A))
    if L <= 0:
        return []
    arrangements = list(itertools.permutations(range(q), m))
    ident = arrangements.index(tuple(range(m)))
    joint = x.copy()
    best_single, best_S = None, -1.0
    for l in range(L):
        genes = [int(g) for g in order[l * m:(l + 1) * m]]
        pool = [(int(x[0, g]), int(x[1, g])) for g in genes]
        while len(pool) < q:
            gd = genes[int(rng.integers(m))]
            pool.append(rand_value(inst, gd, rng) if draw is None else draw(gd, rng))
        bs, bc, barr = -1.0, None, None
        for a_idx, arr in enumerate(arrangements):
            cand = x.copy()
            for pos, g in enumerate(genes):
                cand[0, g], cand[1, g] = pool[arr[pos]]
            S = ev(cand)                                # identity too: charged to the budget
            if a_idx != ident and S > bs:               # excluded from the arg max, Eq. (26)
                bs, bc, barr = S, cand, arr
        if bs > best_S:
            best_S, best_single = bs, bc
        for pos, g in enumerate(genes):                 # build x^J of Eq. (26)
            joint[0, g], joint[1, g] = pool[barr[pos]]
    out = [(best_single, best_S)]
    out.append((joint, ev(joint)))
    return out


def run_ga_family(inst, ev, rng, init, c=1.0, P=0.35, memetic=False, forced=None, clf=None, fp=None, **_):
    """GA, MA, FGA, FGA-V, GFGA and the fixed-point variants (Sections 4.5-4.9).

    forced in {None, 'rand', 'viol', 'learn', 'fp'} selects the ordering of the genes handed to the
    forced operator: random permutation (FGA), violation count (FGA-V), classifier probability
    of Eq. (A6) (GFGA) or violation count then disagreement with the relaxed solution, Eq. (30), with
    the pool values drawn from the relaxed distribution (FP-FGA, needs ``fp``)."""
    N = FIXED["pop_ma"] if memetic else FIXED["pop_ga"]
    n = inst.n
    try:
        pop = [x.copy() for x in init[:N]]
        fit = [ev(x) for x in pop]
        while True:
            offs = []
            for _ in range(N):
                a, b = _tournament(fit, rng), _tournament(fit, rng)
                mask = rng.random(n) < 0.5              # uniform crossover on genes
                child = np.where(mask[None, :], pop[a], pop[b])
                for i in np.nonzero(rng.random(n) < c / n)[0]:      # per-gene re-sampling mutation
                    child[0, i], child[1, i] = rand_value(inst, int(i), rng)
                s = ev(child)
                if memetic:
                    for _m in range(FIXED["ma_moves"]):             # first-improvement single-gene moves
                        i = int(rng.integers(n))
                        cand = child.copy()
                        cand[0, i], cand[1, i] = rand_value(inst, i, rng)
                        s2 = ev(cand)
                        if s2 > s:
                            child, s = cand, s2
                offs.append((child, s))
            if forced is not None:
                top = np.argsort(-np.asarray(fit), kind="stable")[:FIXED["parents_kappa"]]
                for pi in top:
                    x = pop[int(pi)]
                    if forced == "rand":
                        order = rng.permutation(n)
                    elif forced == "viol":
                        order = np.lexsort((rng.random(n), -violation_counts(inst, x)))
                    elif forced == "fp":                                  # Eq. (30)
                        order = np.lexsort((rng.random(n), -fp.disagreement(x), -violation_counts(inst, x)))
                    else:
                        order = np.argsort(-clf.proba(gene_features(inst, x)), kind="stable")
                    offs.extend(forced_operator(inst, ev, rng, x, order, P, draw=fp.sample if forced == "fp" else None))
            allx = pop + [o[0] for o in offs]
            allf = fit + [o[1] for o in offs]
            keep = np.argsort(-np.asarray(allf), kind="stable")[:N]       # (mu + lambda) survivors
            pop = [allx[int(k)] for k in keep]
            fit = [allf[int(k)] for k in keep]
    except BudgetExhausted:
        pass


def run_lns(inst, ev, rng, init, rho_L=0.05, **_):
    """Destroy-and-repair: re-assign a fraction rho_L of the genes one at a time to the best of K = 8
    random admissible values; keep the incumbent if the result is worse."""
    try:
        x = init[0].copy()
        S = ev(x)
        k = max(1, int(round(rho_L * inst.n)))
        while True:
            y = x.copy()
            Sy = S
            for g in rng.choice(inst.n, k, replace=False):
                bv, bs = None, -1.0
                for _ in range(FIXED["lns_K"]):
                    v = rand_value(inst, int(g), rng)
                    cand = y.copy()
                    cand[0, g], cand[1, g] = v
                    s = ev(cand)
                    if s > bs:
                        bv, bs = v, s
                y[0, g], y[1, g] = bv
                Sy = bs
            if Sy >= S:
                x, S = y, Sy
    except BudgetExhausted:
        pass


def run_bbf(inst, ev, rng, init, m=FIXED["block_m"], q=FIXED["pool_q"], **_):
    """Bounded brute force: sweep blocks of m = 2 consecutive genes in index order; each block enumerates
    the arrangements of a pool of q = 4 values (two current values plus two systematically generated
    values: slot shifts of +(s+1) and -(s+1) in sweep s, rooms unchanged) and keeps the best (identity
    included, so the incumbent never gets worse)."""
    n = inst.n
    arrangements = list(itertools.permutations(range(q), m))
    try:
        x = init[0].copy()
        ev(x)
        s = 0
        while True:
            starts = list(range(0, n - 1, 2))
            if n % 2 == 1:
                starts.append(n - 2)
            for i in starts:
                genes = [i, i + 1]
                pool = [(int(x[0, g]), int(x[1, g])) for g in genes]
                pool.append(((int(x[0, i]) + s + 1) % inst.T, int(x[1, i])))
                pool.append(((int(x[0, i + 1]) - s - 1) % inst.T, int(x[1, i + 1])))
                best_c, best_s = None, -1.0
                for arr in arrangements:
                    cand = x.copy()
                    for pos, g in enumerate(genes):
                        cand[0, g], cand[1, g] = pool[arr[pos]]
                    sc = ev(cand)
                    if sc > best_s:
                        best_c, best_s = cand, sc
                x = best_c
            s += 1
    except BudgetExhausted:
        pass


def run_algorithm(inst, alg, params, ev, rng, init, clf, fp=None):
    """Run one algorithm.  ``init`` is the list of initial solutions: random for the nine unseeded algorithms (RS, SA, GA, MA, LNS, BBF, FGA, FGA-V, GFGA), sampled from the relaxed solution (``initial_solutions_fp``) for SA-S, GA-S, FGA-V-S and FP-FGA, and from the
    availability prior for AV-FGA; ``fp`` is the matching ``FPData``."""
    if alg == "RS":
        run_rs(inst, ev, rng, init)
    elif alg in ("SA", "SA-S"):
        run_sa(inst, ev, rng, init[0], T0=params["T0"])
    elif alg in ("GA", "GA-S"):
        run_ga_family(inst, ev, rng, init, c=params["c"])
    elif alg == "MA":
        run_ga_family(inst, ev, rng, init, c=params["c"], memetic=True)
    elif alg == "LNS":
        run_lns(inst, ev, rng, init, rho_L=params["rho_L"])
    elif alg == "BBF":
        run_bbf(inst, ev, rng, init)
    elif alg in ("FGA", "FGA-V", "GFGA", "FGA-V-S", "FP-FGA", "AV-FGA"):
        run_ga_family(inst, ev, rng, init, c=1.0, P=params["P"],
                      forced={"FGA": "rand", "FGA-V": "viol", "GFGA": "learn", "FGA-V-S": "viol",
                              "FP-FGA": "fp", "AV-FGA": "fp"}[alg], clf=clf, fp=fp)
    else:
        raise ValueError(alg)


# =====================================================================================
# Robustness (Eq. (35))
# =====================================================================================
def robustness(inst: Instance, x: np.ndarray, gid: int, run: int, k: int = 30) -> float:
    """R of Eq. (35): mean increase of the penalty over k perturbed instances; x is NOT re-optimised.

    A perturbation either cuts by 20% the capacity of the room used by a random session or makes the
    instructor of a random session unavailable in that session's slot."""
    rng = rng_for(8, gid, run)
    psi0 = 100.0 - evaluate(inst, x[0], x[1])[0]
    total = 0.0
    for _ in range(k):
        s = int(rng.integers(inst.n))
        if rng.random() < 0.5:
            cap = inst.cap.copy()
            cap[x[1, s]] *= 0.8
            pert = dataclasses.replace(inst, cap=cap, suit=_build_suit(cap, inst.room_type, inst.size, inst.need))
        else:
            unav = inst.unav.copy()
            unav[inst.inst[s], x[0, s]] = 1
            pert = dataclasses.replace(inst, unav=unav)
        total += (100.0 - evaluate(pert, x[0], x[1])[0]) - psi0
    return total / k


# =====================================================================================
# Jobs (pure functions of their key, so the result does not depend on the number of workers)
# =====================================================================================
_CTX = {}


def _set_ctx(reps, fps=None):
    _CTX["reps"] = reps
    _CTX["fps"] = fps


def job_run(args):
    gid, run, alg, params, clf_state, B, L = args
    inst = _CTX["reps"][gid]
    clf = GeneClassifier.from_state(clf_state) if clf_state is not None else None
    fp = _CTX["fps"][gid][SEED_KIND[alg]] if alg in FP_ALGS else None
    init = initial_solutions_fp(inst, fp, gid, run) if fp is not None else initial_solutions(inst, gid, run)
    ev = Evaluator(inst, B, L)
    rng = rng_for(4, gid, run, ALG_ID[alg])
    t0 = time.perf_counter()
    run_algorithm(inst, alg, params, ev, rng, init, clf, fp)
    dt = time.perf_counter() - t0
    S, H = evaluate(inst, ev.best_x[0], ev.best_x[1])
    row = dict(gid=gid, run=run, alg=alg, S=S, H=H, feasible=int(H == 0), A=float(np.nanmean(ev.trace)),
               R=robustness(inst, ev.best_x, gid, run), time=dt, evals=ev.used, **{f"cp{i + 1:02d}": v
                                                                                   for i, v in enumerate(ev.trace)})
    return row


def job_tune(args):
    gid, alg, params, clf_state, B = args
    inst = _CTX["reps"][gid]
    clf = GeneClassifier.from_state(clf_state) if clf_state is not None else None
    fp = _CTX["fps"][gid][SEED_KIND[alg]] if alg in FP_ALGS else None
    init = initial_solutions_fp(inst, fp, gid, 99) if fp is not None else initial_solutions(inst, gid, 99)
    ev = Evaluator(inst, B)
    run_algorithm(inst, alg, params, ev, rng_for(6, gid, ALG_ID[alg], json_key(params)), init, clf, fp)
    return ev.best_S


def json_key(params):
    return int(hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8], 16)


def job_relax(args):
    """Stage 1 for one replicate: ASV-FP (used downstream) and Newton (reference) on the same model."""
    (gid,) = args
    inst = _CTX["reps"][gid]
    xa, sa = solve_relaxation(inst, order=2)
    xn, sn = solve_relaxation(inst, order=1)
    gap = float(np.max(np.abs(xa - xn)))
    return xa, [dict(gid=gid, max_gap_between_solvers=gap, **sa), dict(gid=gid, max_gap_between_solvers=gap, **sn)]


def job_label(args):
    gid, tag = args
    return label_parents(_CTX["reps"][gid], gid, tag, run_sa)


def pmap(fn, jobs, workers, reps, fps=None):
    if workers <= 1:
        _set_ctx(reps, fps)
        return [fn(j) for j in jobs]
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_set_ctx, initargs=(reps, fps)) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


# =====================================================================================
# Cross-validation, tuning, metrics and tests (Section 5.1, Eqs. (32)-(43))
# =====================================================================================
def assign_folds(source_of, K):
    """Eq. (32): replicates of each source are spread round-robin over K folds after a seeded shuffle."""
    fold = np.zeros(len(source_of), dtype=int)
    for s in np.unique(source_of):
        ids = np.nonzero(source_of == s)[0]
        perm = rng_for(2, s).permutation(len(ids))
        for rank, p in enumerate(perm):
            fold[ids[p]] = rank % K
    return fold


def holm(p):
    """Holm step-down adjustment, Eq. (41)."""
    p = np.asarray(p, float)
    M = len(p)
    out = np.empty(M)
    run = 0.0
    for l, idx in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (M - l) * p[idx]))
        out[idx] = run
    return out


def mean_sd_ci(v):
    """Eqs. (36)-(37): mean, sample SD and 95% t-interval over the K fold values."""
    v = np.asarray(v, float)
    K = len(v)
    m, s = float(v.mean()), float(v.std(ddof=1)) if K > 1 else float("nan")
    h = stats.t.ppf(0.975, K - 1) * s / math.sqrt(K) if K > 1 else float("nan")
    return m, s, m - h, m + h


def classifier_metrics(y, p):
    """Eqs. (A3)-(A4) at threshold 0.5."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    yh = (p >= 0.5).astype(int)
    return dict(Acc=accuracy_score(y, yh), Prec=precision_score(y, yh, zero_division=0),
                Rec=recall_score(y, yh, zero_division=0), F1=f1_score(y, yh, zero_division=0),
                AUC=roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
                pos_rate=float(np.mean(y)))


def pair_list():
    """The 16 pairs of the pre-specified (P1-P8) and exploratory comparisons (Section 5.1.4).

    P1: value of the fixed-point solve (FP-FGA against its control AV-FGA); P2-P4: against the unseeded forced
    variants and the learned ordering; P5: effect of the guidance given the same seeding; P6: effect of the
    forced operator given the same seeding; P7-P8: against SA with and without the relaxed start.  The last
    eight pairs are exploratory."""
    pairs = [("FP-FGA", "AV-FGA", "P1"), ("FP-FGA", "FGA-V", "P2"), ("FP-FGA", "FGA", "P3"),
             ("FP-FGA", "GFGA", "P4"), ("FP-FGA", "FGA-V-S", "P5"), ("FP-FGA", "GA-S", "P6"),
             ("FP-FGA", "SA-S", "P7"), ("FP-FGA", "SA", "P8")]
    pairs += [("FP-FGA", b, "exploratory") for b in ("RS", "GA", "MA", "LNS", "BBF")]
    pairs += [("GA-S", "GA", "exploratory"), ("SA-S", "SA", "exploratory"), ("FGA-V-S", "FGA-V", "exploratory")]
    return pairs


def run_tests(rep_means: pd.DataFrame, fold_means: pd.DataFrame, metric: str):
    """Wilcoxon on replicate means (Eq. (40)), Holm over the pairs of ``pair_list`` (Eq. (41)), paired t on fold
    means (Eq. (39)), effect size d_z (Eq. (42)) and the Friedman statistic (Eq. (43))."""
    rows = []
    for X, Y, kind in pair_list():
        d = (rep_means[X] - rep_means[Y]).to_numpy(float)
        try:
            pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            pw = 1.0
        dk = (fold_means[X] - fold_means[Y]).to_numpy(float)
        pt = float(stats.ttest_rel(fold_means[X], fold_means[Y]).pvalue) if dk.std(ddof=1) > 0 else 1.0
        sd = d.std(ddof=1)
        rows.append(dict(metric=metric, X=X, Y=Y, kind=kind, mean_diff=float(d.mean()),
                         d_z=float(d.mean() / sd) if sd > 0 else float("nan"), p_wilcoxon=pw, p_ttest_folds=pt))
    df = pd.DataFrame(rows)
    df["p_wilcoxon_holm"] = holm(df["p_wilcoxon"])
    fr = stats.friedmanchisquare(*[rep_means[a] for a in ALGS])
    df.attrs["friedman"] = (float(fr.statistic), float(fr.pvalue))
    return df


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_study(sources, out, reps_per_source=15, K=5, B=FIXED["budget"], runs=FIXED["runs"], workers=1,
              banner="", input_files=None, cfg=None, n_tune=FIXED["n_tune"]):
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    reps, source_of = [], []
    for s, src in enumerate(sources):
        for r in range(reps_per_source):
            reps.append(make_replicate(src, r, s))
            source_of.append(s)
    source_of = np.array(source_of)
    fold_of = assign_folds(source_of, K)
    info = pd.DataFrame(dict(gid=range(len(reps)), source=[sources[s].name for s in source_of], fold=fold_of,
                             n=[r.n for r in reps], no_suitable_room=[r.n_no_suitable for r in reps]))
    info.to_csv(os.path.join(out, "replicates.csv"), index=False)
    # Checkpoints: Stage 1 and every fold are saved; a rerun with the same inputs and settings resumes from them.
    key = hashlib.sha256(json.dumps(dict(inputs=input_files, B=B, runs=runs, K=K, reps=reps_per_source, n_tune=n_tune,
                                         algs=ALGS, grid=GRID, fixed=FIXED, names=[s.name for s in sources],
                                         sizes=[s.n for s in sources], cfg=cfg or {}), sort_keys=True,
                                    default=str).encode()).hexdigest()[:16]
    ckdir = os.path.join(out, "_checkpoint")
    os.makedirs(ckdir, exist_ok=True)

    def ck_load(name):
        path = os.path.join(ckdir, name)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
            if obj.get("key") == key:
                return obj
        return None

    def ck_save(name, **obj):
        with open(os.path.join(ckdir, name), "wb") as fh:
            pickle.dump(dict(key=key, **obj), fh)

    # Stage 1 (no fitness evaluation): the relaxed solution of every replicate, by ASV-FP and by Newton
    t_rel = time.time()
    got = ck_load("stage1.pkl")
    if got is not None:
        rel_out, secs_rel = got["rel_out"], got["seconds"]
        print("stage 1 loaded from checkpoint", flush=True)
    else:
        rel_out = pmap(job_relax, [(g,) for g in range(len(reps))], workers, reps)
        secs_rel = time.time() - t_rel
        ck_save("stage1.pkl", rel_out=rel_out, seconds=secs_rel)
    compute_seconds = secs_rel
    fps = [dict(fp=FPData(reps[g], rel_out[g][0]), av=FPData(reps[g], availability_prior(reps[g])))
           for g in range(len(reps))]
    relax_df = pd.DataFrame([row for _, rows in rel_out for row in rows])
    relax_df.insert(1, "source", [sources[source_of[g]].name for g in relax_df["gid"]])
    relax_df.to_csv(os.path.join(out, "relaxation.csv"), index=False)
    print(f"stage 1 (relaxations): {secs_rel:.0f} s of computation; converged: "
          f"{int(relax_df.converged.sum())} of {len(relax_df)} solves", flush=True)
    run_rows, clf_rows, tune_rows = [], [], []
    for k in range(K):
        t0 = time.time()
        got = ck_load(f"fold{k}.pkl")
        if got is not None:
            run_rows += got["run_rows"]
            clf_rows.append(got["clf_row"])
            tune_rows += got["tune_rows"]
            compute_seconds += got["seconds"]
            print(f"fold {k + 1}/{K} loaded from checkpoint", flush=True)
            continue
        n_run0, n_tune0 = len(run_rows), len(tune_rows)
        train = [g for g in range(len(reps)) if fold_of[g] != k]
        test = [g for g in range(len(reps)) if fold_of[g] == k]
        lab_tr = pmap(job_label, [(g, 0) for g in train], workers, reps)
        X = np.vstack([a for a, _ in lab_tr])
        y = np.concatenate([b for _, b in lab_tr])
        clf = GeneClassifier().fit(X, y)
        lab_te = pmap(job_label, [(g, 1) for g in test], workers, reps)
        cm = classifier_metrics(np.concatenate([b for _, b in lab_te]), clf.proba(np.vstack([a for a, _ in lab_te])))
        clf_rows.append(dict(fold=k, n_train_genes=len(y), pos_rate_train=float(y.mean()), **cm))
        cs = clf.state()
        # nested parameter selection on six training replicates, round-robin over sources, Eq. (38)
        by_src = [[g for g in train if source_of[g] == s] for s in range(len(sources))]
        tune_ids = []
        for i in range(n_tune):
            lst = by_src[i % len(sources)]
            tune_ids.append(lst[i // len(sources)])
        params = {a: {} for a in ALGS}
        for alg, (name, values) in GRID.items():
            jobs = [(g, alg, {name: v}, cs if alg == "GFGA" else None, B // 2) for v in values for g in tune_ids]
            res = np.array(pmap(job_tune, jobs, workers, reps, fps)).reshape(len(values), len(tune_ids)).mean(1)
            best = values[int(np.argmax(res))]                  # ties go to the smaller value (argmax: first)
            params[alg] = {name: best}
            tune_rows.append(dict(fold=k, alg=alg, param=name, value=best,
                                  scores=json.dumps(dict(zip(map(str, values), map(float, res))))))
        jobs = [(g, run, alg, params[alg], cs if alg == "GFGA" else None, B, FIXED["checkpoints"])
                for g in test for run in range(runs) for alg in ALGS]
        for row in pmap(job_run, jobs, workers, reps, fps):
            row["fold"] = k
            run_rows.append(row)
        ck_save(f"fold{k}.pkl", run_rows=run_rows[n_run0:], clf_row=clf_rows[-1], tune_rows=tune_rows[n_tune0:],
                seconds=time.time() - t0)
        compute_seconds += time.time() - t0
        print(f"fold {k + 1}/{K} done in {time.time() - t0:.0f} s", flush=True)
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(os.path.join(out, "runs.csv"), index=False)
    pd.DataFrame(clf_rows).to_csv(os.path.join(out, "classifier.csv"), index=False)
    pd.DataFrame(tune_rows).to_csv(os.path.join(out, "tuned_parameters.csv"), index=False)
    summarise(runs_df, pd.DataFrame(clf_rows), info, out, banner, relax_df)
    prov = dict(seed=SEED, python=sys.version, platform=platform.platform(), numpy=np.__version__,
                pandas=pd.__version__, scipy=__import__("scipy").__version__,
                sklearn=__import__("sklearn").__version__, matplotlib=__import__("matplotlib").__version__,
                budget=B, runs=runs, folds=K, replicates_per_source=reps_per_source, workers=workers,
                config=cfg or {}, input_sha256=input_files or {}, banner=banner,
                seconds=round(compute_seconds, 1), seconds_this_invocation=round(time.time() - t_start, 1),
                fixed=FIXED, grid=GRID)
    json.dump(prov, open(os.path.join(out, "provenance.json"), "w"), indent=2, default=str)


def summarise(runs_df, clf_df, info, out, banner, relax_df=None):
    """Aggregate run -> replicate -> fold (Section 3.8), run the tests of Section 3.9 and write the tables."""
    L = []
    if banner:
        L.append(f"**{banner}**\n")
    rep_all = runs_df.groupby(["gid", "alg"], as_index=False).agg(S=("S", "mean"), A=("A", "mean"),
                                                                  Feas=("feasible", "mean"), R=("R", "mean"),
                                                                  time=("time", "mean"), fold=("fold", "first"))
    L.append("## Table R1 - optimisation metrics, mean ± SD (95% CI) over folds, Eqs. (33)-(37)\n")
    L.append("| Algorithm | S (Eq. 6) | A (Eq. 33) | Feas (Eq. 34) | R (Eq. 35) | time (s) |\n|---|---|---|---|---|---|")
    fold_tabs = {}
    for m in ["S", "A", "Feas", "R", "time"]:
        fold_tabs[m] = rep_all.groupby(["fold", "alg"])[m].mean().unstack("alg")[ALGS]
    for a in ALGS:
        cells = []
        for m in ["S", "A", "Feas", "R", "time"]:
            mean, sd, lo, hi = mean_sd_ci(fold_tabs[m][a])
            cells.append(f"{mean:.3f} ± {sd:.3f} ({lo:.3f}, {hi:.3f})")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    all_tests = []
    for m in ["S", "A"]:
        rep_means = rep_all.pivot(index="gid", columns="alg", values=m)[ALGS]
        t = run_tests(rep_means, fold_tabs[m], m)
        all_tests.append(t)
        chi, pf = t.attrs["friedman"]
        L.append(f"\n## Table R2 - paired comparisons on {m} (Wilcoxon on replicate means, Holm over {len(pair_list())} pairs); "
                 f"Friedman chi2 = {chi:.2f}, p = {pf:.3g}\n")
        L.append("| X vs Y | kind | mean diff | d_z | p (Wilcoxon) | p (Holm) | p (t, folds) |\n|---|---|---|---|---|---|---|")
        for _, r in t.iterrows():
            L.append(f"| {r.X} vs {r.Y} | {r.kind} | {r.mean_diff:.3f} | {r.d_z:.2f} | {r.p_wilcoxon:.4f} | "
                     f"{r.p_wilcoxon_holm:.4f} | {r.p_ttest_folds:.4f} |")
    pd.concat(all_tests).to_csv(os.path.join(out, "tests.csv"), index=False)
    L.append("\n## Table R3 - gene classifier on held-out replicates (mean ± SD over folds), Eqs. (A3)-(A4)\n")
    L.append("| Metric | mean ± SD (95% CI) |\n|---|---|")
    for m in ["Acc", "Prec", "Rec", "F1", "AUC"]:
        mean, sd, lo, hi = mean_sd_ci(clf_df[m])
        L.append(f"| {m} | {mean:.3f} ± {sd:.3f} ({lo:.3f}, {hi:.3f}) |")
    srcs = list(dict.fromkeys(info["source"]))
    rep_all["source"] = rep_all["gid"].map(info.set_index("gid")["source"])
    L.append("\n## Table R4 - S and A by source, mean ± SD over the replicates of each source (descriptive)\n")
    L.append("| Algorithm | " + " | ".join(f"{s}: S | {s}: A" for s in srcs) + " |\n|" + "---|" * (1 + 2 * len(srcs)))
    for a in ALGS:
        cells = []
        for s in srcs:
            d = rep_all[(rep_all.alg == a) & (rep_all.source == s)]
            cells += [f"{d.S.mean():.3f} ± {d.S.std(ddof=1):.3f}", f"{d.A.mean():.3f} ± {d.A.std(ddof=1):.3f}"]
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    if relax_df is not None:
        sa = runs_df[runs_df.alg == "SA"]
        t_eval = float(sa.time.sum() / sa.evals.sum())                  # seconds per evaluation (SA, incl. its moves)
        L.append("\n## Table R5 - Stage 1: Newton and ASV-FP on the relaxed models, mean ± SD over replicates; "
                 "Wilcoxon p, Holm over the 4 tests\n")
        L.append("| Metric | Newton | ASV-FP | p (Holm) |\n|---|---|---|---|")
        nw = relax_df[relax_df.solver == "Newton"].sort_values("gid")
        av = relax_df[relax_df.solver == "ASV-FP"].sort_values("gid")
        mets = [("outer", "outer iterations"), ("factor", "factorisations"), ("backsolve", "back-substitutions"),
                ("time", "time (s)")]
        pw = []
        for k, _ in mets:
            d = (nw[k].to_numpy(float) - av[k].to_numpy(float))
            pw.append(float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
        ph = holm(pw)
        for (k, lab), p in zip(mets, ph):
            L.append(f"| {lab} | {nw[k].mean():.3f} ± {nw[k].std(ddof=1):.3f} | {av[k].mean():.3f} ± "
                     f"{av[k].std(ddof=1):.3f} | {p:.4f} |")
        L.append(f"| converged solves | {int(nw.converged.sum())}/{len(nw)} | {int(av.converged.sum())}/{len(av)} | - |")
        L.append(f"| final residual (max) | {nw.residual.max():.2e} | {av.residual.max():.2e} | - |")
        L.append(f"\nLargest difference between the Newton and the ASV-FP solution (sup norm): "
                 f"{relax_df.max_gap_between_solvers.max():.2e}.  One ASV-FP solve takes {av.time.mean():.2f} s on "
                 f"average, the time of about {av.time.mean() / t_eval:,.0f} SA evaluations "
                 f"({t_eval * 1e6:.0f} microseconds each); it is not charged to the budget B (Section 3.3).")
    open(os.path.join(out, "tables.md"), "w").write("\n".join(L) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cp = runs_df.groupby("alg")[[c for c in runs_df.columns if c.startswith("cp")]].mean().loc[ALGS]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        x = np.arange(1, cp.shape[1] + 1) / cp.shape[1]
        for a, col in zip(ALGS, plt.cm.tab20(np.linspace(0, 1, 20))[:len(ALGS)]):
            ax[0].plot(x, cp.loc[a].to_numpy(), label=a, color=col)
        ax[0].set_xlabel("fraction of the budget B")
        ax[0].set_ylabel("best satisfaction S*")
        ax[0].legend(ncol=3, fontsize=7)
        ax[1].boxplot([rep_all[rep_all.alg == a]["S"] for a in ALGS], tick_labels=ALGS)
        ax[1].set_ylabel("final S (replicate means)")
        ax[1].tick_params(axis="x", rotation=45)
        fig.suptitle(banner if banner else "")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_results.png"), dpi=200)
    except Exception as e:  # figures are optional
        print("figure not written:", e)


# =====================================================================================
# Self-test
# =====================================================================================
def selftest():
    print("self-test (synthetic data only)")
    ok = True
    inst = make_synthetic_source("synthetic", 60, 8, 0)
    rng = rng_for(0, 0)
    worst = 0.0
    for _ in range(200):
        x = random_solution(inst, rng)
        S1, H1 = evaluate(inst, x[0], x[1])
        S2, H2 = evaluate_reference(inst, x[0].tolist(), x[1].tolist())
        worst = max(worst, abs(S1 - S2))
        ok &= (H1 == H2)
    print(f"  objective vs independent implementation on 200 random solutions: max |dS| = {worst:.2e}, H equal: {ok}")
    ok &= worst < 1e-9
    # operator cost, Eqs. (24)-(25)
    A = math.perm(4, 2)
    for n, P, want in [(208, 0.35, 433)]:
        nG = int(P * n)
        Lb = min(nG // 2, 60)
        print(f"  n={n}, P={P}: |G|={nG}, L={Lb}, A={A}, cost per parent L*A+1 = {Lb * A + 1} (expected {want})")
        ok &= (Lb * A + 1 == want and nG == 72 and Lb == 36)
    big = make_synthetic_source("synthetic-big", 208, 24, 1)
    ev = Evaluator(big, 10 ** 6)
    x = random_solution(big, rng_for(0, 1))
    ev(x)
    u0 = ev.used
    out = forced_operator(big, ev, rng_for(0, 2), x, rng_for(0, 3).permutation(big.n), 0.35)
    print(f"  forced_operator on n=208, P=0.35 used {ev.used - u0} evaluations (expected 433), returned {len(out)} candidates")
    ok &= (ev.used - u0 == 433 and len(out) == 2)
    gen = FIXED["pop_ga"] + 3 * 433
    print(f"  one FGA generation: {FIXED['pop_ga']} + 3*433 = {gen} evaluations, operator share {3 * 433 / gen:.1%} (expected 1,359 and 96%)")
    ok &= (gen == 1359)
    shares = []
    for n in range(86, 209):
        for P in GRID["FGA"][1]:
            Lb = min(int(P * n) // 2, 60)
            shares.append(3 * (Lb * A + 1) / (60 + 3 * (Lb * A + 1)))
    print(f"  operator share over n in [86, 208] and P in the grid: min {min(shares):.1%}, max {max(shares):.1%}")
    # budget accounting of every algorithm
    small = make_synthetic_source("synthetic-small", 40, 6, 2)
    clf = GeneClassifier().fit(*label_parents(small, 0, 0, run_sa))
    small_fps = dict(fp=FPData(small, solve_relaxation(small, 2)[0]), av=FPData(small, availability_prior(small)))
    for alg in ALGS:
        params = {GRID[alg][0]: GRID[alg][1][0]} if alg in GRID else {}
        ev = Evaluator(small, 1200)
        fpa = small_fps[SEED_KIND[alg]] if alg in FP_ALGS else None
        init0 = initial_solutions_fp(small, fpa, 0, 0) if fpa is not None else initial_solutions(small, 0, 0)
        run_algorithm(small, alg, params, ev, rng_for(0, 4, ALG_ID[alg]), init0, clf, fpa)
        good = ev.used == 1200 and not np.isnan(ev.trace).any() and bool(np.all(np.diff(ev.trace) >= 0))
        print(f"  {alg:6s}: evaluations used {ev.used}, best S {ev.best_S:.2f}, anytime trace monotone: {good}")
        ok &= good
    # Stage 1: consistency of the relaxation with the objective, solvers, sampling, control prior, operator cost
    model = RelaxModel(small)
    cons = True
    for _ in range(50):
        x = random_solution(small, rng)
        v = model.vertex(x)
        S_, H_ = evaluate(small, x[0], x[1])
        u_ = int(small.unav[small.inst, x[0]].sum())
        bad_ = int(small.n - small.suit[small.ar, x[1]].sum())
        cons &= int(np.maximum(model.A @ v - 1, 0).sum()) == H_ - u_ - bad_
        cons &= abs(model.c @ v - FIXED["w_unav"] * u_) < 1e-9
        cons &= bool(np.allclose(np.add.reduceat(v, model.ptr[:-1]), 1.0))
    print(f"  relaxation at the vertices of C (50 timetables): cell overloads = clash excess E, c^T e = w u: {cons}")
    ok &= cons
    xa, sa = solve_relaxation(small, 2)
    xn, sn = solve_relaxation(small, 1)
    gap = float(np.max(np.abs(xa - xn)))
    good = (sa["converged"] == 1 and sn["converged"] == 1 and xa.min() >= 0
            and np.allclose(np.add.reduceat(xa, model.ptr[:-1]), 1.0, atol=1e-9) and gap < 1e-6)
    print(f"  Stage 1 on n=40: ASV-FP {sa['outer']} outer iterations, Newton {sn['outer']}; residuals {sa['residual']:.1e} "
          f"and {sn['residual']:.1e}; xbar on the simplices; sup-norm gap between the solutions {gap:.1e}: {good}")
    ok &= good
    fp = FPData(small, xa)
    i = int(np.argmax(small.adm_len))
    r_ = rng_for(0, 6)
    cnt = np.zeros(len(fp.cum[i]))
    for _ in range(20000):
        t_, r1 = fp.sample(i, r_)
        cnt[t_ * int(small.adm_len[i]) + int(fp.kidx[i, r1])] += 1
    dev = float(np.max(np.abs(cnt / 20000 - fp.xbar[fp.ptr[i]:fp.ptr[i + 1]])))
    print(f"  randomized rounding of one session, 20000 draws: max |frequency - xbar| = {dev:.4f} (limit 0.02)")
    ok &= dev < 0.02
    avp = availability_prior(small)
    unav_v = small.unav[small.inst[model.var_s], model.var_t] == 1
    good = bool(np.allclose(np.add.reduceat(avp, model.ptr[:-1]), 1.0)) and float(avp[unav_v].sum()) == 0.0
    print(f"  availability prior: sums to 1 per session, zero on unavailable values: {good}")
    ok &= good
    ev = Evaluator(small, 10 ** 6)
    x = random_solution(small, rng_for(0, 7))
    ev(x)
    u0 = ev.used
    forced_operator(small, ev, rng_for(0, 8), x, rng_for(0, 9).permutation(small.n), 0.35, draw=fp.sample)
    want = min(int(0.35 * small.n) // 2, 60) * math.perm(4, 2) + 1
    print(f"  forced operator with relaxed pool on n=40, P=0.35 used {ev.used - u0} evaluations (expected {want})")
    ok &= (ev.used - u0 == want)
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--example-csv", metavar="DIR", help="write the three GENERATED example sources D1, D2 and G3 (input format demo) to DIR")
    ap.add_argument("--smoke", action="store_true", help="synthetic smoke test with a reduced budget (NOT results)")
    ap.add_argument("--source", nargs="+", help="NAME=DIR for each source timetable (e.g. D1=data/D1 D2=data/D2 D3=data/D3)")
    ap.add_argument("--config", default=None, help="optional config.json with days and slots_per_day")
    ap.add_argument("--out", default="fga_out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=int, default=FIXED["budget"])
    ap.add_argument("--reps", type=int, default=15, help="replicates per source")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--runs", type=int, default=FIXED["runs"])
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.example_csv:
        for nm, (ns, nr, key, pu) in EXAMPLE_SOURCES.items():
            d = os.path.join(a.example_csv, nm)
            os.makedirs(d, exist_ok=True)
            ses, rooms, av = make_synthetic_tables(ns, nr, key, pu)
            ses.to_csv(os.path.join(d, "sessions.csv"), index=False)
            rooms.to_csv(os.path.join(d, "rooms.csv"), index=False)
            av.to_csv(os.path.join(d, "availability.csv"), index=False)
            open(os.path.join(d, "SYNTHETIC.txt"), "w").write("Generated example tables: not Medea data.\n")
        print("generated example tables written to", a.example_csv, "(not Medea data)")
        return
    if a.smoke:
        srcs = [make_synthetic_source("S1", 40, 8, 10), make_synthetic_source("S2", 60, 10, 11)]
        run_study(srcs, a.out, reps_per_source=a.reps if a.reps != 15 else 5, K=a.folds if a.folds != 5 else 5,
                  B=a.budget if a.budget != FIXED["budget"] else 2000, runs=a.runs if a.runs != 3 else 1,
                  workers=a.workers, banner="SYNTHETIC SMOKE TEST - NOT RESULTS")
        return
    if not a.source:
        ap.error("give --source NAME=DIR ... (see build_real_tables.py), or use --smoke / --selftest")
    cfg = json.load(open(a.config)) if a.config else {}
    log, srcs, hashes = [], [], {}
    for spec in a.source:
        name, path = spec.split("=", 1)
        srcs.append(load_source(path, name, cfg, log))
        for fn in ("sessions.csv", "rooms.csv", "availability.csv"):
            fp = os.path.join(path, fn)
            if os.path.exists(fp):
                hashes[f"{name}/{fn}"] = sha256_of(fp)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "preprocessing_log.txt"), "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    banner = ""
    if any(os.path.exists(os.path.join(spec.split("=", 1)[1], "SYNTHETIC.txt")) for spec in a.source):
        banner = "SYNTHETIC EXAMPLE TABLES - NOT RESULTS"      # a SYNTHETIC.txt marker stamps all outputs
    run_study(srcs, a.out, a.reps, a.folds, a.budget, a.runs, a.workers, banner=banner, input_files=hashes, cfg=cfg)


if __name__ == "__main__":
    main()
