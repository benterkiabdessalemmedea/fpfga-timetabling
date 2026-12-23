#!/usr/bin/env python3
"""make_article_outputs_fpfga.py
===============================

Builds the figures and the tables of the manuscript "A Set-Valued Fixed-Point Guided Forced Genetic Algorithm for
University Timetabling" from the OUTPUT FOLDER of ``fpfga_timetabling_cv.py`` (runs.csv, tests.csv, relaxation.csv,
classifier.csv, tuned_parameters.csv, replicates.csv, tables.md) and from the input tables.  It computes nothing
new about the algorithms: it re-aggregates the run-level file with the formulas of the manuscript and checks the
result against the pipeline's own ``tables.md``.

Usage
-----
    python make_article_outputs_fpfga.py --out out_study --data ../data/real_sources --dest article_outputs

Writes in ``--dest``
    fig1_stage1.png         Figure 1: Stage 1, Newton against ASV-FP on the 45 relaxed models
    fig2_anytime.png        Figure 2: anytime curves, mean of S*(e) over all runs (the quantity averaged in Eq. (33))
    fig3_by_source.png      Figure 3: the same curves for each source
    fig_anytime_values.csv  the plotted values of Figures 2 and 3
    article_tables.md       the tables of the article in Markdown, under the working labels "Table 3" to "Table 13".
                            Numbers in the article: working 3 -> Table 3 (sources); 4 -> Table 5 (Stage 1, Newton
                            against ASV-FP); 5 -> Table 6 (Stage 1 by source); 6 -> Table 7 (main metrics);
                            7 -> Table 8 (P1-P8); 8 -> Table 9 (exploratory comparisons); 9 -> Table 10 (S and A by
                            source); 10 -> Table 11 (feasibility by source); 11 -> Table 12 (starting distributions;
                            needs seed_diagnostics.csv); 12 -> Table A2 (tuned values); 13 -> Table A3 (classifier).
                            Table 1 (literature), Table 2 (settings) and Table 4 (numerical checks, written from
                            verify_propositions.json) are not made here.
    check.txt               the cross-check against tables.md and further consistency checks

Equations referred to are those of the manuscript: Eqs. (36)-(37) mean and SD over the K folds, Eq. (33) anytime
performance A, Eq. (34) feasibility rate, Eq. (35) robustness R, Eqs. (39)-(43) the tests.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fpfga_timetabling_cv as P  # noqa: E402  (loader of the input tables)

ALGS = P.ALGS
ALPHA = 0.05
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# first three slots of the validated categorical palette (light mode) for the three algorithms the study is about;
# every other algorithm is neutral grey and told apart by line style
STYLE = {
    "FP-FGA": ("#2a78d6", "-", "o", 2.0),
    "AV-FGA": ("#eb6834", "-", "s", 1.7),
    "FGA-V-S": ("#1baf7a", "-", "^", 1.7),
    "FGA-V": ("#3b3a38", "--", None, 1.3),
    "FGA": ("#85847f", ":", None, 1.3),
    "GFGA": ("#6b6a66", "-.", None, 1.3),
    "SA": ("#3b3a38", "-", None, 1.3),
    "SA-S": ("#6b6a66", (0, (6, 2)), None, 1.3),
}


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fold_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Eq. (36): run level -> replicate -> fold, then mean and SD over the folds."""
    rep = runs.groupby(["gid", "alg"], as_index=False).agg(S=("S", "mean"), A=("A", "mean"), feasible=("feasible", "mean"),
                                                           R=("R", "mean"), time=("time", "mean"), fold=("fold", "first"))
    per_fold = rep.groupby(["fold", "alg"])[["S", "A", "feasible", "R", "time"]].mean()
    g = per_fold.groupby("alg")
    return g.mean().join(g.std(ddof=1), lsuffix="_mean", rsuffix="_sd").loc[ALGS]


def anytime(runs: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    cps = [c for c in runs.columns if re.fullmatch(r"cp\d\d", c)]
    L = len(cps)
    runs = runs.merge(info[["gid", "source"]], on="gid")
    rows = []
    for scope, d in [("all", runs)] + [(s, runs[runs.source == s]) for s in info.source.unique()]:
        for a in ALGS:
            m = d.loc[d.alg == a, cps].mean()
            for l, v in enumerate(m.to_numpy(), start=1):
                rows.append(dict(scope=scope, alg=a, fraction=l / L, mean_S_star=v))
    return pd.DataFrame(rows)


def _axes_style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_curves(ax, av, scope, algs, lo, hi):
    for a in algs:
        d = av[(av.scope == scope) & (av.alg == a)]
        c, ls, mk, lw = STYLE[a]
        ax.plot(d.fraction, d.mean_S_star, color=c, linestyle=ls, linewidth=lw, marker=mk, markersize=3.6, markevery=2,
                markeredgecolor="white", markeredgewidth=0.5, label=a, zorder=3 if a in ("FP-FGA", "AV-FGA", "FGA-V-S") else 2)
    ax.set_ylim(lo, hi)
    ax.set_xlim(0.0, 1.02)
    _axes_style(ax)


def make_fig1(av, path, banner, w=7.4):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(w, 3.25 * w / 7.4), dpi=300, constrained_layout=True)
    show = list(STYLE)
    last = av[(av.scope == "all") & (av.fraction == 1.0)].set_index("alg").mean_S_star
    first = av[(av.scope == "all") & (av.fraction == av.fraction.min())].set_index("alg").mean_S_star
    lo = float(min(first[show].min(), last[show].min())) - 0.3
    plot_curves(axes[0], av, "all", show, lo, float(last.max()) + 0.3)
    z0 = float(np.floor(last[show].min() * 10) / 10) - 0.3
    plot_curves(axes[1], av, "all", show, z0, float(last.max()) + 0.1)
    axes[0].set_title("(a) Full range", loc="left", fontsize=8.5, color=INK)
    axes[1].set_title("(b) Zoom on the final values", loc="left", fontsize=8.5, color=INK)
    for ax in axes:
        ax.set_xlabel("Fraction of the budget B (30,000 evaluations)")
    axes[0].set_ylabel("Mean best satisfaction S*(e)")
    axes[1].legend(loc="lower right", ncol=2, frameon=False, fontsize=7, handlelength=2.6, columnspacing=1.2)
    if banner:
        fig.text(0.005, -0.015, f"{banner}; mean over all runs of each algorithm.", fontsize=6.5, color=INK2, ha="left", va="top")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig2(av, path, banner, w=7.4):
    srcs = [s for s in av.scope.unique() if s != "all"]
    fig, axes = plt.subplots(1, len(srcs), figsize=(w, 2.9 * w / 7.4), dpi=300, constrained_layout=True, sharex=True)
    show = ["FP-FGA", "AV-FGA", "FGA-V-S", "FGA-V", "SA"]
    for ax, s in zip(np.atleast_1d(axes), srcs):
        d = av[(av.scope == s) & av.alg.isin(show)]
        plot_curves(ax, av, s, show, float(d.mean_S_star.min()) - 0.2, float(d.mean_S_star.max()) + 0.15)
        ax.set_title(f"Source {s}", loc="left", fontsize=8.5, color=INK)
        ax.set_xlabel("Fraction of the budget B")
    np.atleast_1d(axes)[0].set_ylabel("Mean best satisfaction S*(e)")
    np.atleast_1d(axes)[-1].legend(loc="lower right", frameon=False, fontsize=7, handlelength=2.6)
    if banner:
        fig.text(0.005, -0.015, f"{banner}; each panel has its own vertical range.", fontsize=6.5, color=INK2, ha="left", va="top")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig3(relax: pd.DataFrame, path, banner, w=7.4):
    nw = relax[relax.solver == "Newton"].sort_values("gid")
    av = relax[relax.solver == "ASV-FP"].sort_values("gid")
    srcs = list(dict.fromkeys(nw.source))
    cols = ["#2a78d6", "#eb6834", "#1baf7a"]
    marks = ["o", "s", "^"]
    fig, axes = plt.subplots(1, 2, figsize=(w, 3.1 * w / 7.4), dpi=300, constrained_layout=True)
    for ax, key, lab in zip(axes, ("outer", "time"), ("Outer iterations", "Time of the solve (s)")):
        lim = [0.0, max(nw[key].max(), av[key].max()) * 1.06]
        ax.plot(lim, lim, color=INK2, linewidth=0.8, zorder=1)
        for s, c, m in zip(srcs, cols, marks):
            i = (nw.source == s).to_numpy()
            jit = 0.08 * (np.random.default_rng(3).random(i.sum()) - 0.5) if key == "outer" else 0.0
            ax.scatter(nw[key].to_numpy()[i] + jit, av[key].to_numpy()[i] + jit, s=14, color=c, marker=m,
                       edgecolor="white", linewidth=0.4, label=s, zorder=3)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"Newton: {lab.lower()}")
        ax.set_ylabel(f"ASV-FP: {lab.lower()}")
        _axes_style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    axes[0].set_title("(a) Outer iterations", loc="left", fontsize=8.5, color=INK)
    axes[1].set_title("(b) Wall-clock time", loc="left", fontsize=8.5, color=INK)
    axes[0].legend(loc="upper left", frameon=False, fontsize=7)
    if banner:
        fig.text(0.005, -0.015, f"{banner}. One point per relaxed model; points below the diagonal favour ASV-FP.",
                 fontsize=6.5, color=INK2, ha="left", va="top")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder of fpfga_timetabling_cv.py")
    ap.add_argument("--data", required=True, help="folder holding the source folders D1, D2, D3")
    ap.add_argument("--dest", required=True, help="folder for the article files")
    ap.add_argument("--pdf-dir", default=None,
                    help="also write the three figures as vector PDF files without the footnote inside the image "
                         "(journal layout: the caption states which fields are generated)")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    runs = pd.read_csv(os.path.join(a.out, "runs.csv"))
    tests = pd.read_csv(os.path.join(a.out, "tests.csv"))
    clf = pd.read_csv(os.path.join(a.out, "classifier.csv"))
    relax = pd.read_csv(os.path.join(a.out, "relaxation.csv"))
    tuned = pd.read_csv(os.path.join(a.out, "tuned_parameters.csv"))
    info = pd.read_csv(os.path.join(a.out, "replicates.csv"))
    prov = json.load(open(os.path.join(a.out, "provenance.json")))
    banner = prov.get("banner") or "Study data"
    banner = "Sources D1, D2 and D3: real sessions; rooms, sizes and availability generated"
    log: list[str] = []
    md: list[str] = []

    # ---- Table 3: the sources and their replicates --------------------------------------------------------
    md += ["**Table 3.**", "", "| Source | Sessions | Rooms | Groups | Instructors | Unavailable pairs | Replicate size (min–max, mean) |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in info.source.unique():
        inst = P.load_source(os.path.join(a.data, s), s, {}, [])
        av = pd.read_csv(os.path.join(a.data, s, "availability.csv"))
        n = info[info.source == s].n
        md.append(f"| {s} | {inst.n} | {inst.R} | {inst.G} | {inst.J} | {100 * (av.available == 0).mean():.1f}% of observed | "
                  f"{n.min()}–{n.max()}, {n.mean():.1f} |")
        log.append(f"{s}: sessions without a suitable room in the source {inst.n_no_suitable}; in any replicate "
                   f"{int(info[info.source == s].no_suitable_room.max())}")

    # ---- Tables 4-5: Stage 1, Newton against ASV-FP ----------------------------------------------------------
    nw = relax[relax.solver == "Newton"].sort_values("gid")
    av_ = relax[relax.solver == "ASV-FP"].sort_values("gid")
    mets = [("outer", "Outer iterations"), ("factor", "Factorisations"), ("backsolve", "Back-substitutions"),
            ("fista", "FISTA iterations"), ("time", "Time (s)")]
    pw = []
    for k, _ in mets:
        d = nw[k].to_numpy(float) - av_[k].to_numpy(float)
        pw.append(float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    order = np.argsort(pw)
    ph = np.empty(len(pw))
    run_ = 0.0
    for rank, i in enumerate(order):
        run_ = max(run_, min(1.0, (len(pw) - rank) * pw[i]))
        ph[i] = run_
    md += ["", "**Table 4.**", "", "| Metric | Newton | ASV-FP | p (Holm) |", "| --- | --- | --- | --- |"]
    for (k, lab), p in zip(mets, ph):
        md.append(f"| {lab} | {nw[k].mean():.2f} ± {nw[k].std(ddof=1):.2f} | {av_[k].mean():.2f} ± {av_[k].std(ddof=1):.2f} | {fmt_p(p)} |")
    md.append(f"| Converged solves | {int(nw.converged.sum())}/{len(nw)} | {int(av_.converged.sum())}/{len(av_)} | – |")
    md += ["", "**Table 5.**", "", "| Source | Variables N | Cells | Outer its (Newton / ASV-FP) | Factorisations (Newton / ASV-FP) | Time s (Newton / ASV-FP) |",
           "| --- | --- | --- | --- | --- | --- |"]
    for s in nw.source.unique():
        n_, a_ = nw[nw.source == s], av_[av_.source == s]
        md.append(f"| {s} | {n_.N.mean():,.0f} | {n_.cells.mean():,.0f} | {n_.outer.mean():.2f} / {a_.outer.mean():.2f} | "
                  f"{n_.factor.mean():.2f} / {a_.factor.mean():.2f} | {n_.time.mean():.2f} / {a_.time.mean():.2f} |")
    log.append(f"Stage 1: converged {int(relax.converged.sum())} of {len(relax)}; largest sup-norm gap between the Newton and the "
               f"ASV-FP solution {relax.max_gap_between_solvers.max():.2e}; largest final residual {relax.residual.max():.2e}")
    sa = runs[runs.alg == "SA"]
    t_eval = float(sa.time.sum() / sa.evals.sum())
    log.append(f"time of one SA evaluation (incl. its move): {t_eval * 1e6:.1f} microseconds; ASV-FP solve {av_.time.mean():.2f} s "
               f"= {av_.time.mean() / t_eval:,.0f} evaluations; by source " +
               ", ".join(f"{s}: {av_[av_.source == s].time.mean() / t_eval:,.0f}" for s in av_.source.unique()))

    # ---- Table 6: optimisation metrics, Eq. (36) ------------------------------------------------------------
    ft = fold_table(runs)
    md += ["", "**Table 6.**", "", "| Algorithm | S | A | Feas | R | Time (s) |", "| --- | --- | --- | --- | --- | --- |"]
    for alg in ALGS:
        r = ft.loc[alg]
        md.append(f"| {alg} | {r.S_mean:.3f} ± {r.S_sd:.3f} | {r.A_mean:.3f} ± {r.A_sd:.3f} | {r.feasible_mean:.3f} ± {r.feasible_sd:.3f} | "
                  f"{r.R_mean:.3f} ± {r.R_sd:.3f} | {r.time_mean:.3f} ± {r.time_sd:.3f} |")
    ref = open(os.path.join(a.out, "tables.md"), encoding="utf-8").read()
    bad = 0
    for alg in ALGS:
        line = next(l for l in ref.splitlines() if l.startswith(f"| {alg} |") and "±" in l and "(" in l)
        cells = [c.strip() for c in line.strip("|").split("|")][1:]
        mine = ft.loc[alg]
        for cell, (m, s) in zip(cells, [(mine.S_mean, mine.S_sd), (mine.A_mean, mine.A_sd), (mine.feasible_mean, mine.feasible_sd),
                                       (mine.R_mean, mine.R_sd), (mine.time_mean, mine.time_sd)]):
            want = re.match(r"\s*([\d.]+) ± ([\d.]+)", cell)
            if not (want and f"{m:.3f}" == want.group(1) and f"{s:.3f}" == want.group(2)):
                bad += 1
                log.append(f"MISMATCH {alg}: {cell} vs {m:.3f} ± {s:.3f}")
    log.append(f"Table 6 re-aggregation vs tables.md: {5 * len(ALGS) - bad} of {5 * len(ALGS)} cells identical (3 decimals)")

    # ---- Tables 4 and 5: paired comparisons --------------------------------------------------------------------
    def block(kinds, title):
        out = [title, "", "| Comparison | Hypothesis | S: mean diff. | S: d_z | S: p (Holm) | A: mean diff. | A: d_z | A: p (Holm) |",
               "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        s = tests[tests.metric == "S"].set_index(["X", "Y"])
        t = tests[tests.metric == "A"].set_index(["X", "Y"])
        for (x, y), rs in s.iterrows():
            if not rs.kind.startswith(kinds):
                continue
            ra = t.loc[(x, y)]
            dz = lambda v: "n/a" if pd.isna(v) else f"{v:+.2f}"
            out.append(f"| {x} vs {y} | {rs.kind} | {rs.mean_diff:+.3f} | {dz(rs.d_z)} | {fmt_p(rs.p_wilcoxon_holm)} | "
                       f"{ra.mean_diff:+.3f} | {dz(ra.d_z)} | {fmt_p(ra.p_wilcoxon_holm)} |")
        return out
    md += [""] + block(("P",), "**Table 7.**")
    md += [""] + block(("exploratory",), "**Table 8.**")
    tests["w"] = tests.p_wilcoxon_holm < ALPHA
    tests["t"] = tests.p_ttest_folds < ALPHA
    dis = tests[tests.w != tests.t]
    log.append(f"Wilcoxon-Holm vs fold-level t-test at alpha={ALPHA}: {len(tests) - len(dis)} of {len(tests)} decisions agree")
    for _, r in dis.iterrows():
        log.append(f"  differ: {r.metric} {r.X} vs {r.Y}: Holm p={r.p_wilcoxon_holm:.3g}, raw Wilcoxon p={r.p_wilcoxon:.3g}, t p={r.p_ttest_folds:.3g}")
    log.append(f"smallest raw Wilcoxon p: {tests.p_wilcoxon.min():.3g}")
    n_rep = runs.gid.nunique()
    log.append(f"replicates {n_rep}; exact two-sided minimum of the Wilcoxon p for n={n_rep}: {2 / 2 ** n_rep:.3g}")

    # ---- Tables 9-10: by source -------------------------------------------------------------------------------------
    rep = runs.groupby(["gid", "alg"], as_index=False).agg(S=("S", "mean"), A=("A", "mean"), feas=("feasible", "mean"))
    rep = rep.merge(info[["gid", "source"]], on="gid")
    srcs = list(dict.fromkeys(info.source))
    md += ["", "**Table 9.**", "", "| Algorithm | " + " | ".join(f"{s}: S | {s}: A" for s in srcs) + " |",
           "| --- |" + " --- |" * (2 * len(srcs))]
    for alg in ALGS:
        cells = []
        for s in srcs:
            d = rep[(rep.alg == alg) & (rep.source == s)]
            cells += [f"{d.S.mean():.3f} ± {d.S.std(ddof=1):.3f}", f"{d.A.mean():.3f} ± {d.A.std(ddof=1):.3f}"]
        md.append(f"| {alg} | " + " | ".join(cells) + " |")
    md += ["", "**Table 10.**", "", "| Algorithm | " + " | ".join(f"{s}: Feas" for s in srcs) + " |", "| --- |" + " --- |" * len(srcs)]
    for alg in ALGS:
        md.append(f"| {alg} | " + " | ".join(f"{rep[(rep.alg == alg) & (rep.source == s)].feas.mean():.3f}" for s in srcs) + " |")

    # ---- Table 11: seeding distributions (needs seed_diagnostics.py to have been run) -------------------------------
    sd_path = os.path.join(a.out, "seed_diagnostics.csv")
    if os.path.exists(sd_path):
        sd = pd.read_csv(sd_path)
        md += ["", "**Table 11.**", "", "| Source | Effective values per session (xbar / availability) | Largest weight (xbar / availability) | "
               "TV distance | S of a rounding (xbar / availability / random) | H of a rounding (xbar / availability / random) |",
               "| --- | --- | --- | --- | --- | --- |"]
        for s, g in list(sd.groupby("source")) + [("All", sd)]:
            md.append(f"| {s} | {g.support_xbar.mean():.1f} / {g.support_av.mean():.1f} | {g.top_xbar.mean():.3f} / {g.top_av.mean():.3f} | "
                      f"{g.tv_xbar_av.mean():.3f} | {g.S_fp.mean():.2f} / {g.S_av.mean():.2f} / {g.S_random.mean():.2f} | "
                      f"{g.H_fp.mean():.1f} / {g.H_av.mean():.1f} / {g.H_random.mean():.1f} |")

    # ---- Table 12: tuned values ----------------------------------------------------------------------------------
    md += ["", "**Table 12.**", "", "| Algorithm | Parameter | Values chosen in the 5 folds |", "| --- | --- | --- |"]
    for alg in ALGS:
        d = tuned[tuned.alg == alg]
        if len(d):
            vc = d.value.value_counts().sort_index()
            md.append(f"| {alg} | {d.param.iloc[0]} | " + ", ".join(f"{v} in {c}" for v, c in vc.items()) + " |")
    # ---- Table 13: classifier ------------------------------------------------------------------------------------
    md += ["", "**Table 13.**", "", "| Metric | Mean ± SD over folds |", "| --- | --- |"]
    for name, col, nd in [("Accuracy", "Acc", 3), ("Precision", "Prec", 3), ("Recall", "Rec", 3), ("F1", "F1", 3), ("AUC", "AUC", 4)]:
        md.append(f"| {name} | {clf[col].mean():.{nd}f} ± {clf[col].std(ddof=1):.{nd}f} |")
    log.append(f"classifier: positive rate on held-out genes {clf.pos_rate.min():.3f} to {clf.pos_rate.max():.3f}")

    # ---- figures ------------------------------------------------------------------------------------------------
    avc = anytime(runs, info)
    avc.to_csv(os.path.join(a.dest, "fig_anytime_values.csv"), index=False)
    make_fig1(avc, os.path.join(a.dest, "fig2_anytime.png"), banner)
    make_fig2(avc, os.path.join(a.dest, "fig3_by_source.png"), banner)
    make_fig3(relax, os.path.join(a.dest, "fig1_stage1.png"), banner)
    if a.pdf_dir:
        import matplotlib
        matplotlib.rcParams["pdf.fonttype"] = 42              # embed TrueType fonts
        os.makedirs(a.pdf_dir, exist_ok=True)
        make_fig1(avc, os.path.join(a.pdf_dir, "fig2_anytime.pdf"), None, w=6.1)
        make_fig2(avc, os.path.join(a.pdf_dir, "fig3_by_source.pdf"), None, w=6.1)
        make_fig3(relax, os.path.join(a.pdf_dir, "fig1_stage1.pdf"), None, w=6.1)
    last = avc[(avc.scope == "all") & (avc.fraction == 1.0)].set_index("alg").mean_S_star
    log.append("mean S* at the full budget: " + ", ".join(f"{k} {v:.3f}" for k, v in last.items()))
    first = avc[(avc.scope == "all") & (avc.fraction == avc.fraction.min())].set_index("alg").mean_S_star
    log.append("mean S* at the first checkpoint (5% of B): " + ", ".join(f"{k} {v:.3f}" for k, v in first.items()))
    open(os.path.join(a.dest, "article_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    open(os.path.join(a.dest, "check.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
