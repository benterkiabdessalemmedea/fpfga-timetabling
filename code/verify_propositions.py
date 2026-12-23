#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_propositions.py
======================

Numerical checks of the statements of Section 4 of the article "A Set-Valued Fixed-Point Guided Forced Genetic
Algorithm for University Timetabling" (Hayi and Benterki, Mathematics-style version).  The statements are proved
in the article; this script does not replace the proofs, it tests that (i) the constants used in them are finite
and (ii) the statements agree with what the code computes.  Equation, lemma and theorem numbers refer to that article.

Checks
------
C1  Derivatives of the penalty phi_mu, Eq. (11): closed forms against finite differences, and the suprema of
    phi'', phi''' and phi'''' over the real line (they are finite, which Lemma 1 states and Theorems 1 and 2 use).
C2  Theorem 1 (well-posedness and residual error bound):  ||x - xbar||_2 <= ((1 + l)/lam) ||x - P_C(x - f(x))||_2
    for points x of C, with l = lam + sup(phi'') ||A||_2^2 the Lipschitz constant of f.
C3  Proposition 1 and Lemma 3 (randomized rounding): E[A e] = A xbar and E[c^T e] = c^T xbar, checked by Monte Carlo, the exact
    expectation E[sum_c max(L_c - 1, 0)] = sum_c ((A xbar)_c - 1 + prod_s (1 - a_cs)) and its lower bound
    sum_c max((A xbar)_c - 1, 0); also the vertex identity of Lemma 3.
C4  Theorem 2 (one step from a point at distance e from xbar): the error of one Newton step scales like e^2 and
    the error of one ASV-FP step (q_F = 2) like e^3; the Picard map of Eq. (18) is a contraction.

Usage:  python verify_propositions.py [--source D1|small] [--out verify_propositions] [--seed 2026]
The instance is source D1 of the study (the real sessions of bdd 1 with generated rooms and availability), read from
--data (default ../data/real_sources); the small generated instance is available with --source small.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpfga_timetabling_cv as F  # noqa: E402

OUT = {}


def say(msg=""):
    print(msg)
    LOG.append(msg)


LOG = []


# ---------------------------------------------------------------------------------------------
# C1: derivatives of phi_mu (Eq. (11)) in closed form
# ---------------------------------------------------------------------------------------------
def phi_derivs(s, mu):
    """phi_mu^{(k)}(s), k = 0..4, from phi = (1/2) g^2 with g(s) = mu ln(1 + e^{s/mu}) (derivatives of Eq. (11)).

    With u = s/mu, l(u) = ln(1+e^u), sg = l', q = sg (1 - sg):  l'' = q, l''' = q (1-2 sg), l'''' = q (1 - 6 q),
    and  psi = l^2 has psi'' = 2 sg^2 + 2 l q,  psi''' = 6 sg q + 2 l q (1-2 sg),
    psi'''' = 6 q^2 + 8 sg q (1-2 sg) + 2 l q (1-6 q);  phi^{(k)}(s) = (1/2) mu^{2-k} psi^{(k)}(u)."""
    u = np.asarray(s, float) / mu
    l = np.logaddexp(0.0, u)
    sg = 1.0 / (1.0 + np.exp(-u))
    q = sg * (1 - sg)
    psi = [l * l, 2 * l * sg, 2 * sg ** 2 + 2 * l * q, 6 * sg * q + 2 * l * q * (1 - 2 * sg),
           6 * q ** 2 + 8 * sg * q * (1 - 2 * sg) + 2 * l * q * (1 - 6 * q)]
    return [0.5 * mu ** (2 - k) * psi[k] for k in range(5)]


def check_c1(mu):
    say("C1  derivatives of the penalty phi_mu, mu = %g" % mu)
    s = np.linspace(-3, 3, 2001)
    d = phi_derivs(s, mu)
    h = 1e-5
    dp = phi_derivs(s + h, mu)
    dm = phi_derivs(s - h, mu)
    worst = max(float(np.max(np.abs((dp[k] - dm[k]) / (2 * h) - d[k + 1]) / (1 + np.abs(d[k + 1])))) for k in range(4))
    say("    closed forms against central differences on [-3, 3]: largest relative gap %.2e" % worst)
    # the code's own derivatives (used by the solver)
    rel = F.Relaxation.__new__(F.Relaxation)
    rel.mu = mu
    p1, p2, p3 = F.Relaxation.phi(rel, s)
    gap_code = max(float(np.max(np.abs(p1 - d[1]))), float(np.max(np.abs(p2 - d[2]))), float(np.max(np.abs(p3 - d[3]))))
    say("    the solver's phi', phi'', phi''' against the closed forms: largest absolute gap %.2e" % gap_code)
    grid = np.linspace(-40 * mu, 400 * mu, 2_000_001)
    dd = phi_derivs(grid, mu)
    sup = [float(np.max(np.abs(dd[k]))) for k in range(5)]
    say("    sup |phi''| = %.4f, sup |phi'''| = %.4f, sup |phi''''| = %.3f (grid on [-40 mu, 400 mu]; "
        "all finite, phi'' >= 0: %s)" % (sup[2], sup[3], sup[4], bool(np.all(dd[2] >= 0))))
    say("    values at both ends of the grid: |phi'''| = %.2e / %.2e, |phi''''| = %.2e / %.2e" %
        (abs(dd[3][0]), abs(dd[3][-1]), abs(dd[4][0]), abs(dd[4][-1])))
    OUT["C1"] = dict(mu=mu, fd_gap=worst, code_gap=gap_code, sup_phi2=sup[2], sup_phi3=sup[3], sup_phi4=sup[4])
    return sup


# ---------------------------------------------------------------------------------------------
def build(inst, nu=None):
    model = F.RelaxModel(inst)
    rel = F.Relaxation(model, np.arange(inst.n), np.zeros(inst.ncells), F.FIXED["lam"], F.FIXED["mu"],
                       F.FIXED["nu"] if nu is None else nu)
    return model, rel


def solve_tight(rel, model, order, tol=5e-12):
    x0 = np.repeat(1.0 / np.diff(model.ptr), np.diff(model.ptr))
    x, hist = rel.solve(x0, order=order, q=2, tol=tol, maxit=60)
    return x, hist[-1]["res"], len(hist) - 1


def spectral_norm(A):
    return float(svds(A.astype(float), k=1, return_singular_vectors=False)[0])


# ---------------------------------------------------------------------------------------------
# C2: Theorem 1
# ---------------------------------------------------------------------------------------------
def check_c2(rel, xbar, sup, rng):
    lam = rel.lam
    nA = spectral_norm(rel.A)
    ell = lam + sup[2] * nA ** 2
    say("C2  Theorem 1: error bound from the natural residual")
    say("    lam = %.3g, ||A||_2 = %.4f, l = lam + sup(phi'') ||A||_2^2 = %.4f, bound constant (1 + l)/lam = %.3f" %
        (lam, nA, ell, (1 + ell) / lam))
    rows, worst, worst_ratio = [], 0.0, 0.0
    for scale in (1e-6, 1e-4, 1e-2, 1e-1, 3e-1, 1.0, 3.0):
        for _ in range(8):
            noise = rng.standard_normal(rel.N)
            x = rel.proj(xbar + scale * noise)
            r2 = float(np.linalg.norm(x - rel.proj(x - rel.f(x))))
            err = float(np.linalg.norm(x - xbar))
            if r2 > 0:
                worst = max(worst, err / r2)
                worst_ratio = max(worst_ratio, err / (((1 + ell) / lam) * r2))
    # random vertices and the uniform point
    for _ in range(20):
        v = np.zeros(rel.N)
        for i in range(rel.m):
            v[rng.integers(rel.ptr[i], rel.ptr[i + 1])] = 1.0
        r2 = float(np.linalg.norm(v - rel.proj(v - rel.f(v))))
        err = float(np.linalg.norm(v - xbar))
        worst = max(worst, err / r2)
        worst_ratio = max(worst_ratio, err / (((1 + ell) / lam) * r2))
    say("    over 76 points of C (perturbations of xbar from 1e-6 to 3 in size, 20 random vertices): "
        "max ||x - xbar|| / ||r(x)|| = %.3f; max of the ratio to the bound (1+l)/lam * ||r|| = %.4f (must be <= 1)"
        % (worst, worst_ratio))
    say("    consequence for the stopping rule, Eq. (27): r_inf <= 1e-10 gives ||x - xbar||_2 <= (1+l)/lam * sqrt(N) * 1e-10 = %.2e "
        "(N = %d)" % ((1 + ell) / lam * math.sqrt(rel.N) * 1e-10, rel.N))
    OUT["C2"] = dict(lam=lam, normA=nA, ell=ell, const=(1 + ell) / lam, max_err_over_res=worst, max_ratio_to_bound=worst_ratio,
                     N=rel.N, bound_at_stop=(1 + ell) / lam * math.sqrt(rel.N) * 1e-10)
    return nA, ell


# ---------------------------------------------------------------------------------------------
# C3: Proposition 1 and Lemma 3 (randomized rounding)
# ---------------------------------------------------------------------------------------------
def check_c3(inst, model, xbar, rng, draws=4000):
    say("C3  Proposition 1 and Lemma 3: randomized rounding (n = %d sessions, %d draws)" % (inst.n, draws))
    ptr = model.ptr
    cols = np.empty((draws, inst.n), dtype=np.int64)
    for i in range(inst.n):
        w = np.maximum(xbar[ptr[i]:ptr[i + 1]], 0)
        cdf = np.cumsum(w / w.sum())
        cols[:, i] = ptr[i] + np.minimum(np.searchsorted(cdf, rng.random(draws), side="right"), len(w) - 1)
    E = sp.csr_matrix((np.ones(cols.size), (cols.ravel(), np.repeat(np.arange(draws), inst.n))), shape=(model.N, draws))
    L = (model.A @ E).toarray()                                    # cell loads of every draw, Eq. (9)
    meanL = L.mean(axis=1)
    sdL = L.std(axis=1, ddof=1) / math.sqrt(draws)
    Lbar = model.A @ xbar
    z = np.abs(meanL - Lbar) / np.maximum(sdL, 1e-12)
    ok_cells = sdL > 1e-12
    say("    E[A e] = A xbar: largest |mean load - relaxed load| = %.4f; largest standardized deviation over %d cells with "
        "positive variance = %.2f" % (float(np.max(np.abs(meanL - Lbar))), int(ok_cells.sum()), float(z[ok_cells].max())))
    cost = model.c[cols].sum(axis=1)                                # c^T e per draw
    se = cost.std(ddof=1) / math.sqrt(draws)
    say("    E[c^T e] = c^T xbar: mean %.4f +- %.4f (s.e.) against %.4f" % (cost.mean(), se, float(model.c @ xbar)))
    # the identity E[c^T e] = c^T x holds for every distribution x of C: check it for the uniform one too
    xu = np.repeat(1.0 / np.diff(ptr), np.diff(ptr))
    cu = np.empty((draws, inst.n), dtype=np.int64)
    for i in range(inst.n):
        cu[:, i] = ptr[i] + rng.integers(0, ptr[i + 1] - ptr[i], size=draws)
    cost_u = model.c[cu].sum(axis=1)
    say("    same identity for the uniform distribution: E[c^T e] = %.4f +- %.4f (s.e.) against c^T x = %.4f"
        % (cost_u.mean(), cost_u.std(ddof=1) / math.sqrt(draws), float(model.c @ xu)))
    exc = np.maximum(L - 1, 0).sum(axis=0)                          # sum_c max(L_c - 1, 0) per draw = clash excess, Eq. (21)
    exc_relaxed = float(np.maximum(Lbar - 1, 0).sum())
    sem = exc.std(ddof=1) / math.sqrt(draws)
    say("    Jensen: E[clash excess of a rounding] = %.3f +- %.3f (s.e.) >= clash excess of the relaxed loads = %.3f: %s"
        % (exc.mean(), sem, exc_relaxed, bool(exc.mean() >= exc_relaxed)))
    # exact expectation: for an integer load L >= 0, (L - 1)_+ = L - 1 + 1[L = 0], and the sessions are rounded
    # independently, so  E[(L_c - 1)_+] = (A xbar)_c - 1 + prod_s (1 - a_{c,s}),  a_{c,s} = P[session s occupies cell c]
    logp = np.zeros(model.A.shape[0])
    for i in range(inst.n):
        blk = slice(ptr[i], ptr[i + 1])
        a_cs = model.A[:, blk] @ xbar[blk]
        logp += np.log1p(-np.minimum(a_cs, 1 - 1e-15))
    touched = np.asarray((model.A != 0).sum(axis=1)).ravel() > 0
    exact = float((Lbar - 1 + np.exp(logp))[touched].sum())
    weier = bool(np.all((Lbar - 1 + np.exp(logp)) >= np.maximum(Lbar - 1, 0) - 1e-12))
    say("    exact expectation E[clash excess] = sum_c ((A xbar)_c - 1 + prod_s (1 - a_cs)) = %.3f against the Monte Carlo mean "
        "%.3f +- %.3f; each term >= max((A xbar)_c - 1, 0): %s; largest relaxed load max_c (A xbar)_c = %.3f"
        % (exact, exc.mean(), sem, weier, float(Lbar.max())))
    exc_nu = float(np.maximum(Lbar - 1, 0).sum())
    # vertex identity (34) on decoded timetables
    ident = True
    for d in range(200):
        v = np.zeros(model.N)
        v[cols[d]] = 1.0
        tau = model.var_t[cols[d]]
        rho = model.var_r[cols[d]]
        S_, H_ = F.evaluate(inst, tau, rho)
        u_ = int(inst.unav[inst.inst, tau].sum())
        bad_ = int(inst.n - inst.suit[inst.ar, rho].sum())
        ident &= int(np.maximum(model.A @ v - 1, 0).sum()) == H_ - u_ - bad_
        ident &= abs(model.c @ v - F.FIXED["w_unav"] * u_) < 1e-9
    say("    vertex identity, Eq. (21), on 200 roundings decoded and scored by the objective: %s" % ident)
    OUT["C3"] = dict(draws=draws, max_load_dev=float(np.max(np.abs(meanL - Lbar))), max_z=float(z[ok_cells].max()),
                     cost_mean=float(cost.mean()), cost_se=float(se), cost_relaxed=float(model.c @ xbar),
                     cost_uniform_mean=float(cost_u.mean()), cost_uniform=float(model.c @ xu),
                     no_room_sessions=int(inst.n_no) if hasattr(inst, "n_no") else None,
                     excess_mean=float(exc.mean()), excess_se=float(sem), excess_relaxed=exc_relaxed, excess_exact=exact, max_relaxed_load=float(Lbar.max()), vertex_identity=bool(ident))


# ---------------------------------------------------------------------------------------------
# C4: Theorem 2 (orders of convergence of one step)
# ---------------------------------------------------------------------------------------------
def qp(rel, op, g, y0):
    return rel.solve_qp(op, g, y0, False)


def one_step(rel, x, n_picard=2):
    """Newton point z1 in S_k(0) and Picard iterates z_{j+1} = Theta_k(z_j), Eqs. (17)-(18)."""
    op = rel.make_op(x)
    z = [qp(rel, op, op["fx"], x)]
    for _ in range(n_picard):
        z.append(qp(rel, op, op["fx"] + rel.Q(op, z[-1] - x), z[-1]))
    return z


def check_c4(rel, model, xbar, rng, sup, nA, dirs=6):
    lam = rel.lam
    M2 = sup[3] * nA ** 3
    L3 = sup[4] * nA ** 4
    say("C4  Theorem 2: one step from a point at distance e from xbar")
    say("    conservative constants: M2 <= sup|phi'''| ||A||^3 = %.3g, L3 <= sup|phi''''| ||A||^4 = %.3g; guaranteed radius "
        "lam/(8 M2) = %.2e; cubic constant M2^2/lam^2 + L3/(6 lam) = %.3g" %
        (M2, L3, lam / (8 * M2), M2 ** 2 / lam ** 2 + L3 / (6 * lam)))
    rows = []
    say("    %8s %10s %10s %10s %10s %10s %10s %10s" % ("e", "Newton", "ASV-FP", "fixpt", "N/e^2", "A/e^3", "z3-z2/z2-z1", "max"))
    for target in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
        eN, eA, eF, e0s, ratios = [], [], [], [], []
        for _ in range(dirs):
            d = rng.standard_normal(rel.N)
            x0 = rel.proj(xbar + target * d / np.linalg.norm(d))
            e0 = float(np.linalg.norm(x0 - xbar))
            z = one_step(rel, x0, n_picard=14)
            eN.append(np.linalg.norm(z[0] - xbar))
            eA.append(np.linalg.norm(z[1] - xbar))
            eF.append(np.linalg.norm(z[-1] - xbar))
            den = np.linalg.norm(z[1] - z[0])
            ratios.append(np.linalg.norm(z[2] - z[1]) / den if den > 0 else np.nan)
            e0s.append(e0)
        e0 = float(np.median(e0s))
        r = dict(e=e0, newton=float(np.median(eN)), asv=float(np.median(eA)), fixed=float(np.median(eF)),
                 ratio_newton=float(np.median(np.array(eN) / np.array(e0s) ** 2)),
                 ratio_asv=float(np.median(np.array(eA) / np.array(e0s) ** 3)),
                 picard_ratio=float(np.nanmedian(ratios)), picard_ratio_max=float(np.nanmax(ratios)))
        rows.append(r)
        say("    %8.2e %10.2e %10.2e %10.2e %10.3g %10.3g %10.3g %10.3g" %
            (r["e"], r["newton"], r["asv"], r["fixed"], r["ratio_newton"], r["ratio_asv"], r["picard_ratio"], r["picard_ratio_max"]))
    # slopes of log(error) against log(e) where the error is above the accuracy floor of the sub-problem solves
    e = np.array([r["e"] for r in rows])
    for key, lab in (("newton", "Newton"), ("asv", "ASV-FP (q_F = 2)"), ("fixed", "exact fixed point z*")):
        err = np.array([r[key] for r in rows])
        use = err > 5e-11
        if use.sum() >= 3:
            slope = float(np.polyfit(np.log(e[use]), np.log(err[use]), 1)[0])
            say("    fitted order (slope of log error against log e, %d points above 5e-11): %s = %.2f" % (use.sum(), lab, slope))
            OUT.setdefault("C4_slopes", {})[key] = slope
        else:
            say("    %s: fewer than 3 points above the accuracy floor, slope not computed" % lab)
    OUT["C4"] = dict(M2=M2, L3=L3, radius=lam / (8 * M2), cubic_const=M2 ** 2 / lam ** 2 + L3 / (6 * lam), rows=rows)


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="D1", choices=["D1", "small"],
                    help="D1 (the study source, 123 sessions, 10 rooms) or small (generated, 60 sessions)")
    ap.add_argument("--data", default="../data/real_sources", help="folder holding the source folder D1")
    ap.add_argument("--out", default="verify_propositions")
    ap.add_argument("--seed", type=int, default=F.SEED)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    inst = (F.load_source(os.path.join(a.data, "D1"), "D1", {}, []) if a.source == "D1"
            else F.make_synthetic_source("small", 60, 8, 0))
    say("verify_propositions.py: instance %s (n = %d sessions, %d rooms, T = %d slots); mu = %g, nu = %g, lam = %g" %
        (a.source, inst.n, inst.R, inst.T, F.FIXED["mu"], F.FIXED["nu"], F.FIXED["lam"]))
    sup = check_c1(F.FIXED["mu"])
    model, rel = build(inst)
    xa, ra, ia = solve_tight(rel, model, 2)
    xn, rn, i_n = solve_tight(rel, model, 1)
    say("    reference solution: ASV-FP residual %.1e after %d outer iterations, Newton residual %.1e after %d; sup-norm gap "
        "%.1e" % (ra, ia, rn, i_n, float(np.max(np.abs(xa - xn)))))
    xbar = 0.5 * (xa + xn)
    OUT["reference"] = dict(res_asv=ra, res_newton=rn, gap=float(np.max(np.abs(xa - xn))), N=model.N, n=inst.n)
    nA, ell = check_c2(rel, xbar, sup, rng)
    check_c3(inst, model, xbar, rng)
    check_c4(rel, model, xbar, rng, sup, nA)
    say("done in %.0f s" % (time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as fh:
        json.dump(OUT, fh, indent=1)
    with open(a.out + ".txt", "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
