#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_real_tables.py
====================

Converts the two timetables of the Department of Mathematics and Computer Science (bdd 1 = "Data 1", bdd 2 = "Data 2",
file ``Data1.csv`` / ``Data2.csv``, columns Module, Type, Section, Groupe, id, Enseignant) into the three input tables of
``fpfga_timetabling_cv.py`` (sessions.csv, rooms.csv, availability.csv) for three sources:

    D1   all sessions of bdd 1  (123 sessions),  10 rooms,  15% of the instructor-slot pairs unavailable
    D2   all sessions of bdd 2  (208 sessions),  24 rooms,  15% unavailable
    D3   the same 208 sessions as D2 with a scarce room pool: 10 rooms, 30% unavailable (stress scenario)

TAKEN FROM THE SOURCE TABLES (real):   the sessions, their type (course -> lecture, dw -> tutorial, pw -> lab), their
    section (used as ``level``), their student group, and the instructor of every session.  A session of type ``course`` is
    attended by all the groups of its section (Groupe = '*'); a tutorial or a lab by the group named in the table.
    Section labels differ only in case in bdd 2 ('section1' and 'Section1' are the same section).
NOT IN THE SOURCE TABLES (generated, seed 2026, with the distributions of ``make_synthetic_tables``):
    the size of a session (lecture: integer uniform on [50, 120); tutorial and lab: integer uniform on [15, 36)),
    the rooms (alternating classroom / lab, capacity integer uniform on [30, 130); if the largest classroom or lab cannot
    hold the largest session that needs that type, its capacity is raised to that size, so that every session has a
    suitable room) and the availability of every
    instructor in each of the 30 weekly slots (a pair is observed with probability 0.95 and, when observed, unavailable
    with the probability stated above; unobserved pairs count as available, Eq. (A1)).
Room type of a session: lab for ``pw`` and classroom for ``course`` and ``dw``.

Usage:  python build_real_tables.py --raw ../data/real_sources/raw --out ../data/real_sources
Writes <out>/D1, <out>/D2, <out>/D3 (sessions.csv, rooms.csv, availability.csv, PROVENANCE.txt).
"""
import argparse
import csv
import hashlib
import os
import re

import numpy as np

SEED = 2026
T = 30
TYPE = {"course": "lecture", "dw": "tutorial", "pw": "lab"}
# source -> (raw file, number of rooms, generator key, share of unavailable instructor-slot pairs)
SOURCES = {"D1": ("Data1.csv", 10, 11, 0.15), "D2": ("Data2.csv", 24, 12, 0.15), "D3": ("Data2.csv", 10, 13, 0.30)}


def read_raw(path):
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["Module", "Type", "Section", "Groupe", "id", "Enseignant"], list(rows[0])
    for r in rows:
        assert all(v.strip() for v in r.values()), r            # no blank cell in the source tables
        assert r["Type"] in TYPE, r
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    return rows


def section_no(label):
    m = re.fullmatch(r"[Ss]ection\s*(\d+)", label.strip())
    assert m, label
    return int(m.group(1))


def sessions_table(rows, rng):
    groups_of = {}                                        # section -> ordered groups named in the table
    for r in rows:
        if r["Groupe"] != "*":
            s = section_no(r["Section"])
            if r["Groupe"] not in groups_of.setdefault(s, []):
                groups_of[s].append(r["Groupe"])
    for r in rows:                                         # a section without a named group: one group "ALL"
        groups_of.setdefault(section_no(r["Section"]), [])
    out = []
    for r in rows:
        s = section_no(r["Section"])
        typ = TYPE[r["Type"]]
        if r["Groupe"] == "*":
            gl = [f"S{s}-{g}" for g in groups_of[s]] or [f"S{s}-ALL"]
        else:
            gl = [f"S{s}-{r['Groupe']}"]
        size = int(rng.integers(50, 120)) if typ == "lecture" else int(rng.integers(15, 36))
        out.append(dict(session_id=r["id"], groups=";".join(gl), instructor=r["Enseignant"], size=str(size),
                        room_type="lab" if typ == "lab" else "classroom", level=f"S{s}", session_type=typ,
                        module=r["Module"]))
    return out


def rooms_table(n_rooms, rng):
    return [dict(room_id=f"R{i}", type="lab" if i % 2 else "classroom", capacity=str(int(c)))
            for i, c in enumerate(rng.integers(30, 130, n_rooms))]


def ensure_suitable(rooms, ses, notes):
    """If the largest room of a type cannot hold the largest session that needs that type, raise its capacity to that size
    (so that every session has at least one suitable room, as in the generated sources of the earlier version)."""
    for typ in ("classroom", "lab"):
        need = max((int(s["size"]) for s in ses if s["room_type"] == typ), default=0)
        cand = [r for r in rooms if r["type"] == typ]
        top = max(cand, key=lambda r: int(r["capacity"]))
        if int(top["capacity"]) < need:
            notes.append(f"capacity of {top['room_id']} ({typ}) raised from {top['capacity']} to {need}")
            top["capacity"] = str(need)


def availability_table(instructors, p_unav, rng):
    out = []
    for j in instructors:
        for t in range(T):
            if rng.random() < 0.95:                        # 5% of the pairs are not observed
                out.append(dict(instructor=j, slot=t, available=int(rng.random() >= p_unav)))
    return out


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="../data/real_sources/raw")
    ap.add_argument("--out", default="../data/real_sources")
    a = ap.parse_args()
    for name, (fn, n_rooms, key, p) in SOURCES.items():
        rows = read_raw(os.path.join(a.raw, fn))
        rng = np.random.default_rng([SEED, 98, key])
        ses = sessions_table(rows, rng)
        rooms = rooms_table(n_rooms, rng)
        notes = []
        ensure_suitable(rooms, ses, notes)
        instr = sorted({s["instructor"] for s in ses})
        av = availability_table(instr, p, rng)
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        write_csv(os.path.join(d, "sessions.csv"), ses,
                  ["session_id", "groups", "instructor", "size", "room_type", "level", "session_type", "module"])
        write_csv(os.path.join(d, "rooms.csv"), rooms, ["room_id", "type", "capacity"])
        write_csv(os.path.join(d, "availability.csv"), av, ["instructor", "slot", "available"])
        grp = {g for s in ses for g in s["groups"].split(";")}
        with open(os.path.join(d, "PROVENANCE.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"Source {name}: sessions, types, sections, groups and instructors from {fn} "
                     f"(sha256 {sha(os.path.join(a.raw, fn))}).\n"
                     f"Generated (seed {SEED}, key {key}): session sizes, {n_rooms} rooms and their capacities, instructor "
                     f"availability ({100 * p:.0f}% of the observed pairs unavailable).\n"
                     f"{len(ses)} sessions, {len(grp)} student groups, {len(instr)} instructors, {len(rooms)} rooms.\n"
                     + "".join(f"Adjustment: {m}.\n" for m in notes))
        print(f"{name}: {len(ses)} sessions, {len(grp)} groups, {len(instr)} instructors, {n_rooms} rooms, "
              f"{len(av)} availability rows -> {d}")


if __name__ == "__main__":
    main()
