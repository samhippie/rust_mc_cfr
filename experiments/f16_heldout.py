"""Topic 16 follow-up 3: draw the held-out games, fixed before any rule runs on them

    python experiments/f16_heldout.py

1. Collects every game string the lab has used: the `game` column of every results/**/*.csv(.gz)
   (the .csv where both exist; this follow-up's own f16-* files left out), plus every game-like token in results/**/*.md and *.txt and in
   claude-scratch/research_topics/*.md (topic files). From them, the seeds used by each seeded
   generator (signal, duel, matrix: `seed=N`) and by each seeded transform (mistake, noise, skew,
   dup, drop: the last parameter).
2. Draws candidates with E4's generators and transforms (experiments/e4.py candidates(): the same
   parameter menus) but with seeds from 1,000-99,999, from random.Random(zlib.crc32(b"topic16-heldout")),
   in a fixed order of families with quotas in proportion to the 192's seeded families (signal 56,
   duel 35, transformed 56, matrix 19 of 166 -> 10, 6, 10, 4 of 30). Families with fixed game lists
   (classic poker, liars-dice, goofspiel; 26 of the 192) have no unused instances, so none are drawn;
   transformed games keep E4's bases (kuhn, leduc, kuhn:6, liars-dice:4, two goofspiel:4 variants,
   or a fresh signal/duel seed).
3. Keeps a candidate when its string, its generator seed and every transform seed are unused, it
   builds, it has 20 to 20,000 nodes (E4 allowed 100,000; the cap keeps 480 runs at 50,000 inside the
   budget, and is fixed here before any run), and it is not degenerate as the 192/84 split defines it
   (analysis/e4.py: plain CFR's last iterate at 5,000 full-pass iterations has NashConv below 1e-12
   times the payoff range).
4. Shuffles the 30 with the same generator: the first 10 are the screen games, the other 20 the
   report games.

Writes results/f16-heldout-games.csv (game, family, base_family, nodes, range, role, cfr's last
iterate at 5,000) and results/f16-heldout.md (what was collected and every rejected candidate with
its reason), and results/f16-ranges.csv (the 30 games' payoff ranges, for the analyses).
"""

import csv
import gzip
import io
import random
import re
import subprocess
import sys
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TOPICS = Path("C:/Users/Sam/repos/claude-scratch/research_topics")
LAB = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f16/bin/lab-6c633a7+f16.exe"
TMP = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f16/heldout")
BELOW_NORMAL = 0x00004000
QUOTAS = [("signal", 10), ("duel", 6), ("transformed", 10), ("matrix", 4)]
MIN_NODES, MAX_NODES = 20, 20_000
SEEDS = (1000, 99_999)
GEN = ("signal", "duel", "matrix")
TRANSFORMS = ("mistake", "noise", "skew", "dup", "drop")
TOKEN = re.compile(r"(?:signal|duel|matrix|kuhn|leduc|liars-dice|goofspiel|ocp)[A-Za-z0-9_=:.,+\-]*")


def used_strings():
    """game strings from results CSVs, and game-like tokens from text files"""
    games, files = set(), 0
    seen = set()
    for p in sorted(RESULTS.rglob("*.csv*")):
        if p.suffix not in (".csv", ".gz") or (p.suffix == ".gz" and not p.name.endswith(".csv.gz")):
            continue
        key = str(p)[:-3] if p.suffix == ".gz" else str(p)
        if key in seen or p.name.startswith("f16-"):
            continue
        seen.add(key)
        if p.suffix == ".gz" and Path(key).exists():
            continue
        try:
            head = pd.read_csv(p, nrows=0)
        except Exception:
            continue
        cols = [c for c in head.columns if c in ("game", "game_string", "base")]
        if not cols:
            continue
        for c in cols:
            games.update(pd.read_csv(p, usecols=[c])[c].dropna().astype(str).unique())
        files += 1
    texts = 0
    tokens = set()
    for p in list(RESULTS.rglob("*.md")) + list(RESULTS.rglob("*.txt")) + list(TOPICS.glob("*.md")):
        if p.name.startswith("f16-"):
            continue  # this follow-up's own files (the list itself)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        tokens.update(m.group(0).rstrip(".,:;") for m in TOKEN.finditer(text))
        texts += 1
    return games, tokens, files, texts


def seeds_of(strings):
    """{generator or transform: seeds used}"""
    used = {k: set() for k in GEN + TRANSFORMS}
    for s in strings:
        for part in str(s).split("+"):
            name, _, rest = part.partition(":")
            if name in GEN:
                m = re.search(r"seed=(\d+)", rest)
                if m:
                    used[name].add(int(m.group(1)))
            elif name in TRANSFORMS:
                last = rest.split(":")[-1]
                if last.isdigit():
                    used[name].add(int(last))
    return used


def fresh_seed(rng, kind, used, taken):
    while True:
        s = rng.randint(*SEEDS)
        if s not in used[kind] and (kind, s) not in taken:
            taken.add((kind, s))
            return s


def candidate(rng, family, used, taken):
    """(family, base family, game string): E4's menus, seeds from SEEDS that no game has used"""
    if family in GEN:
        return family, family, f"{family}:seed={fresh_seed(rng, family, used, taken)}"
    bases = [("poker", "kuhn"), ("poker", "leduc"), ("poker", "kuhn:6"), ("dice", "liars-dice:4"),
             ("goofspiel", "goofspiel:4:info=winners"), ("goofspiel", "goofspiel:4:order=random")]

    def transform():
        kind = rng.choice(["reveal", "mistake", "noise", "skew", "dup", "drop", "depth"])
        if kind == "reveal":
            return f"reveal:{rng.choice([0.1, 0.3, 0.5, 0.7])}"
        if kind == "depth":
            return f"depth:{rng.choice([3, 4, 5, 6])}"
        if kind == "mistake":
            head = f"mistake:{rng.choice([15, 30, 100])}:{rng.choice([0.25, 0.5, 1])}"
        elif kind == "noise":
            head = f"noise:{rng.choice([0.03, 0.1, 0.3])}"
        elif kind == "skew":
            head = f"skew:{rng.choice([0.5, 1, 2])}"
        elif kind == "dup":
            head = f"dup:{rng.choice([1, 2])}:{rng.choice([0.25, 0.5])}"
        else:
            head = f"drop:{rng.choice([0.25, 0.5])}"
        return f"{head}:{fresh_seed(rng, kind, used, taken)}"

    if rng.random() < 0.3:
        fam = rng.choice(["signal", "duel"])
        base_family, base = fam, f"{fam}:seed={fresh_seed(rng, fam, used, taken)}"
    else:
        base_family, base = rng.choice(bases)
    ts = [transform() for _ in range(rng.choice([1, 1, 2]))]
    return "transformed", base_family, base + "".join("+" + t for t in ts)


def info(game):
    r = subprocess.run([LAB, "info", game], capture_output=True, text=True, cwd=ROOT, creationflags=BELOW_NORMAL)
    if r.returncode != 0:
        return None
    rows = list(csv.DictReader(io.StringIO(r.stdout), skipinitialspace=True))
    return rows[0] if rows else None


def cfr_last(game):
    """plain CFR's last-iterate NashConv at 5,000 full-pass iterations (precise scoring)"""
    TMP.mkdir(parents=True, exist_ok=True)
    out = TMP / f"cfr-{zlib.crc32(game.encode()):08x}.csv"
    if out.exists():
        out.unlink()
    subprocess.run([LAB, "run", "--jobs", "1", "--games", game, "--algos", "cfr", "--est", "full", "--steps", "5000", "--points", "1",
                    "--out", str(out)], check=True, stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL)
    d = pd.read_csv(out)
    return float(d.loc[d.steps.idxmax(), "nash_conv_last"])


def main():
    games, tokens, files, texts = used_strings()
    used = seeds_of(games | tokens)
    rng = random.Random(zlib.crc32(b"topic16-heldout"))
    taken = set()
    keep, rejected = [], []
    for family, quota in QUOTAS:
        got = 0
        while got < quota:
            fam, base_family, g = candidate(rng, family, used, taken)
            if g in games or g in tokens:
                rejected.append((g, "string used"))
                continue
            row = info(g)
            if row is None:
                rejected.append((g, "does not build"))
                continue
            nodes = int(row["nodes"])
            if not MIN_NODES <= nodes <= MAX_NODES:
                rejected.append((g, f"{nodes} nodes"))
                continue
            span = float(row["payoff_max"]) - float(row["payoff_min"])
            last = cfr_last(g)
            if last / span < 1e-12:
                rejected.append((g, f"degenerate (cfr's last iterate {last:.3g}, range {span:g})"))
                continue
            keep.append({"game": g, "family": fam, "base_family": base_family, "nodes": nodes, "range": span, "cfr_last_5000": last})
            got += 1
            print(f"  {fam} {got}/{quota}: {g} ({nodes} nodes)", flush=True)
    order = list(range(len(keep)))
    rng.shuffle(order)
    for rank, i in enumerate(order):
        keep[i]["role"] = "screen" if rank < 10 else "report"
    d = pd.DataFrame(keep)
    d.to_csv(RESULTS / "f16-heldout-games.csv", index=False)
    d[["game", "range"]].to_csv(RESULTS / "f16-ranges.csv", index=False)
    lines = ["# Topic 16 follow-up 3: the held-out games", "", "Written by `experiments/f16_heldout.py` before any rule ran on these games. "
             + " ".join(x.strip() for x in "\n\n".join(__doc__.split("\n\n")[2:6]).split()), "",
             f"Collected {len(games)} distinct game strings from the `game` columns of {files} result CSVs and {len(tokens)} game-like "
             f"tokens from {texts} text files (results/**/*.md, *.txt and the topic files).", "",
             "Seeds already used: " + ", ".join(f"{k} {len(v)} (largest {max(v) if v else '-'})" for k, v in used.items()) + ".", "",
             f"Drawn: {len(keep) + len(rejected)} candidates; kept {len(keep)}; rejected {len(rejected)}.", "",
             "| game | family | base family | nodes | payoff range | role | cfr's last iterate at 5,000 |", "|---|---|---|---|---|---|---|"]
    lines += [f"| `{r['game']}` | {r['family']} | {r['base_family']} | {r['nodes']} | {r['range']:g} | {r['role']} | {r['cfr_last_5000']:.3g} |" for r in keep]
    lines += ["", "Rejected candidates, in draw order:", ""] + [f"- `{g}`: {why}" for g, why in rejected]
    (RESULTS / "f16-heldout.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "experiments"))
    import rep_shift
    rep_shift.lower_priority()
    main()
