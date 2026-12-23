# FP-FGA for university timetabling: code, data, outputs and supplementary material

Repository of the article *A Set-Valued Fixed-Point Guided Forced Genetic Algorithm for University Timetabling:
Analysis and Budget-Matched Evaluation* (M. Y. Hayi and A. Benterki, Department of Mathematics and Computer Science,
Medea University, Algeria; submitted to the *Journal of Heuristics*).

The repository holds everything that the article cites for its data and code: the two timetables and the three input
tables derived from them, the Python scripts that run the whole protocol, all output files, the logs, the supplementary
material (details of the instance generator, files and commands, tuning and classifier results by fold) and the reading
log of the references. The article itself has no appendices; the material that was kept outside it is in
`supplementary/`.

## Where the data come from

The three sources of the study are built from the two real timetables of the Department of Mathematics and Computer
Science (files `data/real_sources/raw/Data1.*` = "bdd 1" and `Data2.*` = "bdd 2"; columns Module, Type, Section,
Groupe, id, Enseignant; instructors appear under anonymous codes ens1, ens2, ...).

| Source | Sessions taken from | Sessions | Groups | Instructors | Rooms | Unavailable instructor-slot pairs |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | bdd 1 | 123 | 17 | 46 | 10 | 15% |
| D2 | bdd 2 | 208 | 27 | 82 | 24 | 15% |
| D3 | bdd 2 (same sessions as D2) | 208 | 27 | 82 | 10 | 30% (stress scenario fixed in advance) |

**Real (from the timetables):** the sessions, their type (course = lecture, dw = tutorial, pw = laboratory session), their
section (used as the level), their student group and their instructor. **Generated (the timetables do not contain
them), seed 2026:** the size of each session, the rooms and their capacities, and the availability of every instructor in
each of the 30 weekly slots. Every number of the article is therefore a result on real sessions combined with generated
rooms, sizes and availabilities; the rule that makes the generated fields reproducible is in `code/build_real_tables.py`
and in `data/real_sources/D*/PROVENANCE.txt` (which also gives the SHA-256 of the raw table). Re-running
`build_real_tables.py` rewrites the nine CSV files byte for byte.

## What the study does

Stage 1 solves a smooth relaxation of the timetabling problem (inclusion 0 in f(x) + N_C(x)) with the accelerated
set-valued fixed-point method (ASV-FP) and, as a reference, with Newton's method. Stage 2 is a forced genetic
algorithm (FGA) whose initial solutions, candidate pools and gene order come from the relaxed solution by randomized
rounding (FP-FGA). Fourteen algorithms (RS, SA, GA, MA, LNS, BBF, FGA, FGA-V, GFGA, SA-S, GA-S, FGA-V-S, FP-FGA,
AV-FGA) are compared at an equal budget of 30,000 fitness evaluations per run: 3 sources x 15 replicates = 45
replicates, 5-fold stratified cross-validation, tuning on training folds only, 3 runs per replicate (1,890 runs),
eight hypotheses (P1-P8) fixed in the script before the full run, Wilcoxon tests with Holm correction. Stage 1 uses
no fitness evaluation and is not charged to the budget; its cost is reported in seconds and in evaluation-equivalents.
AV-FGA is the control of FP-FGA (same code, relaxed solution replaced by the availability distribution).

## Contents

| Folder | Content |
| --- | --- |
| `article/` | LaTeX source of the article (`main.tex` with `sections/`), its tables and figures, and the tool that writes the tables from the output files (`tools/build_tables.py`); see `article/README_LATEX.md` |
| `supplementary/` | `Supplementary_Material.pdf` (Sections S1 to S3: experimental design details, files and commands, tuned parameters and classifier metrics) with its LaTeX source |
| `literature/` | `Literature_search_and_reading_log.pdf`: for each reference, what was read and what was not (with its LaTeX source) |
| `code/build_real_tables.py` | reads `data/real_sources/raw/Data1.csv` and `Data2.csv` and writes `sessions.csv`, `rooms.csv`, `availability.csv` and `PROVENANCE.txt` of D1, D2 and D3 |
| `code/fpfga_timetabling_cv.py` | the whole pipeline: loader, objective, 14 algorithms, Stage 1, cross-validation, tests, tables, self-test |
| `code/make_article_outputs_fpfga.py` | rebuilds the tables of the article (Markdown, working labels "Table 3"-"Table 13"; the mapping to the article's numbers is in its docstring) and Figures 1-3 from the output files, and checks them (`check.txt`); `--pdf-dir` also writes the vector figures |
| `code/seed_diagnostics.py` | Table 12 (Section 5.2.7 of the article): concentration and quality of the three starting distributions, with paired tests |
| `code/verify_propositions.py` | Section 5.2.2 and Table 4 of the article: numerical check of Lemma 1-3, Theorems 1-2 and Proposition 1 on source D1 (about 45 s) |
| `code/pilot/pilot_nu.py` | pilot used to choose the load level nu of the relaxation (Section 4.8 of the article), on three fully generated instances with generator keys 101, 102 and 106 that are not used by the study |
| `data/real_sources/raw/` | the two timetables as received (`.xls`) and as read by the scripts (`.csv`) |
| `data/real_sources/D1, D2, D3` | the input tables of the three sources (`sessions.csv`, `rooms.csv`, `availability.csv`, `PROVENANCE.txt`) |
| `outputs/out_study/` | outputs of the full run (and `verify_propositions.json/.txt`): `runs.csv` (1,890 runs), `tests.csv`, `classifier.csv`, `tuned_parameters.csv`, `replicates.csv`, `relaxation.csv`, `tables.md`, `provenance.json`, `preprocessing_log.txt`, `seed_diagnostics*.csv`, `fig_results.png`, and the Stage 1 checkpoints `_checkpoint/` |
| `outputs/article_outputs/` | tables and figures of the article (`article_tables.md`, `fig1_stage1.png`, `fig2_anytime.png`, `fig3_by_source.png`, `fig_anytime_values.csv`, `check.txt`; vector figures in `pdf/`) |
| `logs/` | self-test, full run, table and figure checks, numerical verification, seed diagnostics, pilot log |

**A note on the comments of the scripts and on the logs.** The scripts and the logs were written before the article was
put in its final form. Where they mention "Appendix A-D" or equations "(A1)-(A7)", they mean the material that is now
in Sections 4.7, 5.1.1 and 5.1.5 of the article and in Sections S1-S3 of `supplementary/Supplementary_Material.pdf`.
Nothing in the numbers is affected.

## How to run

Python 3.13 was used (3.10 or later should work) with NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1
and matplotlib 3.11.2. Run the commands from the `code` folder.

```
python build_real_tables.py --raw ../data/real_sources/raw --out ../data/real_sources   # re-writes the input tables
python fpfga_timetabling_cv.py --selftest                                                # checks of Section 5.2.1 (a few seconds)
python fpfga_timetabling_cv.py --source D1=../data/real_sources/D1 D2=../data/real_sources/D2 D3=../data/real_sources/D3 --out out_study --workers 2
python make_article_outputs_fpfga.py --out out_study --data ../data/real_sources --dest article_outputs --pdf-dir article_outputs/pdf
python seed_diagnostics.py --out out_study --data ../data/real_sources
python verify_propositions.py --source D1 --out out_study/verify_propositions --data ../data/real_sources
python pilot/pilot_nu.py
```

The full run took 1,569 s of recorded compute time with two workers. Random streams are keyed by (seed, kind,
replicate, run, algorithm), so results do not depend on the number of workers; only wall-clock times do. Seed 2026.
`python fpfga_timetabling_cv.py --smoke --out smoke_out` runs a reduced test on generated demonstration tables
(`--example-csv DIR` writes them); outputs of that kind are stamped "NOT RESULTS" and play no part in the article.

The commands above write their outputs to `code/out_study` and `code/article_outputs`; the delivered outputs of the
study are in `outputs/out_study` and `outputs/article_outputs`. To check them without the 30-minute run, run
`make_article_outputs_fpfga.py` and `seed_diagnostics.py` with `--out ../outputs/out_study` (and, for the first,
`--dest` set to a new folder). `build_real_tables.py` and `--selftest` were re-run on this package: the nine CSV files
(and the three `PROVENANCE.txt`) are reproduced byte for byte and the self-test passes.

The LaTeX tables of the article and of the supplementary material are written from the output files by

```
python article/tools/build_tables.py --md outputs/article_outputs/article_tables.md --verify outputs/out_study/verify_propositions.json --out article/tables
```

which reproduces the files in `article/tables/` byte for byte; the same command also writes `tab_tuned.tex` and
`tab_clf.tex`, which are the two tables of Section S3 and are kept in `supplementary/tables/`.

Compile the article with three runs of `pdflatex main.tex` in `article/` (37 pages) and the supplementary material in
`supplementary/` (4 pages).

## Using other timetables

Put one folder per source with `sessions.csv` (session_id, groups separated by `;`, instructor, size, room_type,
level, session_type, and optionally module), `rooms.csv` (room_id, type, capacity) and, optionally, `availability.csv`
(instructor, slot 0-29, available 0/1), and pass the folders with `--source`. Another calendar than 5 days x 6 slots is
passed with `--config` (JSON with `days` and `slots_per_day`).
