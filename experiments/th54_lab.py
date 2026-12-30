"""Topic T54, second round: the pull inside the lab's program (`pdcfr+/pull:23`). Section "In the lab's program" of topics/theory/side-2/T54.md.

    th54_lab.py same          five commands by the program before (lab-edf5768) and after: every column but the seconds, to the last digit
    th54_lab.py check         20 test trees by lot: passes to the four errors by the lab, th54_run.rs and the recounter's mine.rs
    th54_lab.py luck          the trees on which these three parted: th54_run.rs with payoffs moved by about their last digit
    th54_lab.py draw          60 fresh trees (12 a family, 101 to 5,000 nodes) and 10 large ones (2 a family, 5,001 to 30,000) -> results/th54-draws-lab.csv
    th54_lab.py run  PART PARTS     c = 23, half prediction and UC on them, all by the lab -> HOME/lab-runs-PART.jsonl
    th54_lab.py look PART PARTS     c = 10, 15, 23, 35, 50 on the 40 trial trees and the 60 fresh ones, by th54_run.rs -> HOME/lab-look-PART.jsonl
    th54_lab.py read          -> results/th54-lab.md and results/th54-lab-passes.csv
The program is F:/claude-hdd-scratch/theory/bin/lab-HASH.exe, HASH the commit it was built from (LAB below)."""
import csv
import json
import random
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np

import th54_games as X
import th54_read as D
import th54_run as R

OLD, LAB = "F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe", "F:/claude-hdd-scratch/theory/bin/lab-0ab477f.exe"
MINE = "F:/claude-hdd-scratch/theory/T54-recount/mine.exe"
RECOUNT = X.SIDE / "T54-recount"
ARMS = {"c23": "pdcfr+/pull:23", "half": R.HALF, "uc": R.UC}
CONSTANTS = (10, 15, 23, 35, 50)
DRAWS = X.RESULTS / "th54-draws-lab.csv"
CALLS = ("--games leduc,kuhn,duel:seed=24 --algos pdcfr+,dcfr,cfr --est full --steps 400",
         f"--games leduc,signal:seed=63 --algos {R.HALF},pdcfr+/sim,hs-dcfr:30 --est full --steps 400",
         f"--games leduc,duel:seed=24 --algos {R.UC},{R.RESTART} --est full --steps 1000",
         "--games leduc,liars-dice --algos dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10 --touches 1000000 --seeds 1-2",
         "--games kuhn,leduc --algos pdcfr+/guess:base:0.3 --est es/predict --touches 300000 --seeds 3")


def call(exe, text):
    r = subprocess.run([exe, "run", *(text.split() if isinstance(text, str) else map(str, text)), "--jobs", "1"], capture_output=True, text=True, creationflags=0x40)
    assert r.returncode == 0, r.stderr[-500:]
    return list(csv.DictReader(r.stdout.splitlines()))


def curves(g, arms, path, most=R.MOST, stop=None):
    """{arm: dict(at, last, average, pass)} by the lab's program: errors over the payoff range, `pass` the seconds a pass over the whole run"""
    g.save(path)
    rows = call(LAB, ["--games", f"file:{path}", "--algos", ",".join(arms.values()), "--est", "full", "--steps", most, "--at", ",".join(map(str, R.looks(most))), "--nc", "plain"]
                + (["--stop", f"{stop * g.range!r}:2000"] if stop else []))
    path.unlink()
    out = {}
    for k, algo in arms.items():
        mine = sorted((r for r in rows if r["rule"] == algo), key=lambda r: int(r["steps"]))
        assert mine, (k, algo)
        out[k] = dict(at=[int(r["steps"]) for r in mine], last=R.short(float(r["nash_conv_last"]) / g.range for r in mine), average=R.short(float(r["nash_conv"]) / g.range for r in mine))
        out[k]["pass"] = float(mine[-1]["seconds"]) / int(mine[-1]["steps"])
    return out


def recounted(path, most=R.MOST):
    at = R.looks(most)
    r = subprocess.run([MINE, "run", str(most), "c23", ",".join(map(str, at)), str(path)], capture_output=True, text=True, check=True, creationflags=0x40)
    v = np.array(r.stdout.split()[3:], float).reshape(-1, 2)
    return dict(at=at, last=v[:, 0].tolist(), average=v[:, 1].tolist())


def drawn():
    with open(DRAWS, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["became"] == "kept"]


def passes(a):
    e = np.minimum(a["last"], a["average"])
    return [D.stays(a["at"], e, m) for m in D.MARKS]


class Lot(random.Random):
    """The pool's lot draws its seeds as SEEDS + randint(1000, 9999): here 1,045,000 + 1,000 to 2,999"""
    def randint(self, a, b):
        return super().randint(1000, 2999) if (a, b) == (1000, 9999) else super().randint(a, b)


def draw():
    def one(family, r):
        keep, X.P.SEEDS = X.P.SEEDS, 1_045_000
        try:
            return X.P.draw(family, r)
        finally:
            X.P.SEEDS = keep
    X.drawn = one
    X.lot = lambda kind, family: Lot(1_046_000 + X.FAMILIES.index(family) + (10 if kind == "large" else 0))
    known = X.Known()                                                # and with it T54's own test and the recount's trees, whose lists are newer
    seen = [(r["name"], int(r["nodes"])) for r in csv.DictReader(open(X.RESULTS / "th54-draws-test.csv", encoding="utf-8")) if r["became"] in ("kept", "DCFR is exact")]
    seen += [(r["name"], int(r["nodes"])) for kind in ("fresh", "large", "larger") for r in csv.DictReader(open(RECOUNT / f"games-{kind}.csv", encoding="utf-8"))]
    for name, nodes in seen:
        known.by_size.setdefault(nodes, []).append(name)
    rows = []
    for kind, each, X.NODES in (("fresh", 12, (101, 5000)), ("large", 2, (5001, 30000))):
        rows += [r | {"kind": kind} for r in X.draw(kind, each, known, [])]
    with open(DRAWS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["kind", "family", "draw", "name", "nodes", "dcfr", "became"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "draws,", sum(r["became"] == "kept" for r in rows), "kept; nodes of the large ones:", [r["nodes"] for r in rows if r["kind"] == "large" and r["became"] == "kept"])


def read():
    rows = [json.loads(x) for f in sorted(X.HOME.glob("lab-runs-*.jsonl")) for x in open(f, encoding="utf-8")]
    P = {a: np.array([passes(r["arms"][a]) for r in rows], float) for a in ARMS}
    S = {a: P[a] * np.array([[r["arms"][a]["pass"]] for r in rows]) for a in ARMS}
    with open(X.RESULTS / "th54-lab-passes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["game", "family", "nodes", "arm", "to_1e-3", "to_1e-4", "to_1e-6", "to_1e-8", "microseconds_a_pass"])
        for i, r in enumerate(rows):
            for a in ARMS:
                w.writerow([r["game"], r["family"], r["nodes"], a, *P[a][i].astype(int), f"{1e6 * r['arms'][a]['pass']:.2f}"])
    D.tell(f"{len(rows)} trees, {sum(r['nodes'] > 5000 for r in rows)} of them over 5,000 nodes. All arms in the lab's program")
    m = D.middle(S["c23"][:, 2] / S["half"][:, 2])
    D.tell(f"\nLINE: seconds to 1e-6, c = 23 over half prediction {D.b(m)}: {'HOLDS' if m[2] < 0.95 else 'FAILS' if m[1] > 1.05 else 'UNDECIDED'}")
    large = np.array([r["nodes"] > 5000 for r in rows])
    for title, V in (("passes", P), ("seconds", S)):
        D.tell(f"\n{title}, to 1e-3, 1e-4, 1e-6, 1e-8: median [band], c = 23 over 2 times quicker/slower")
        for other in ("half", "uc"):
            for name, k in (("all", slice(None)), ("large", large)):
                D.tell(f"  c23 / {other:5s}{name:6s}", "  ".join(f"{D.b(D.middle(V['c23'][k, i] / V[other][k, i]))} {'/'.join(map(str, D.apart(V[other][k, i], V['c23'][k, i])))}" for i in range(4)))
        slow = np.maximum(P["c23"][:, 2], P["uc"][:, 2]) >= 500
        D.tell(f"  c23 / uc   to 1e-6 where either needs 500 passes ({slow.sum()}): {D.b(D.middle(V['c23'][slow, 2] / V['uc'][slow, 2]))}")
    D.tell("\nnever at 1e-6 within 10,000 passes:", {a: int((P[a][:, 2] > D.CAP).sum()) for a in ARMS})
    for a in ("c23", "uc"):
        D.tell(f"seconds a pass, {a} / half: {D.b(D.middle([r['arms'][a]['pass'] / r['arms']['half']['pass'] for r in rows]))}")
    D.tell(f"seconds to 1e-6, medians: " + ", ".join(f"{a} {np.median(S[a][:, 2]):.4f}" for a in ARMS), " all trees together: " + ", ".join(f"{a} {S[a][:, 2].sum():.1f}" for a in ARMS))

    look = [json.loads(x) for f in sorted(X.HOME.glob("lab-look-*.jsonl")) for x in open(f, encoding="utf-8")]
    if not look:
        return
    D.tell(f"\nA LOOK, no line: the constant c, {len(look)} trees (40 of the trial, 60 fresh). Passes over those of c = 23: median [band], over 2 times quicker/slower than c = 23")
    Q = {c: np.array([passes(dict(at=r["at"], **r["arms"][str(c)])) for r in look], float) for c in (*CONSTANTS, "half")}
    for c in Q:
        D.tell(f"  {c!s:5s}", "  ".join(f"{D.b(D.middle(Q[c][:, i] / Q[23][:, i]))} {'/'.join(map(str, D.apart(Q[23][:, i], Q[c][:, i])))}" for i in range(4)))
    best = np.min([Q[c] for c in CONSTANTS], axis=0)
    D.tell("  passes over the best constant's for that tree, 90 of 100 trees lie below:", {c: [float(f"{np.quantile(Q[c][:, i] / best[:, i], .9):.2f}") for i in range(4)] for c in CONSTANTS})
    D.tell("  all trees' passes to 1e-6 together:", {str(c): int(Q[c][:, 2].sum()) for c in Q})


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "same":
        for text in CALLS:
            a, b = (call(exe, text) for exe in (OLD, LAB))
            drop = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
            print("the same" if drop(a) == drop(b) and a else "DIFFERS", len(a), "rows:", text)
    elif what == "check":
        rows = R.names("test")
        pick, off = sorted(random.Random(1_047_990).sample(range(len(rows)), 20)), []
        for i in pick:
            g, path = X.game(rows[i]["name"], 1_040_000 + i), X.HOME / "check.tree"
            g.save(path)
            other = recounted(path)
            a, b = curves(g, {"c23": ARMS["c23"]}, path)["c23"], R.ours(g, {"c23": R.OURS["c23"]}, R.MOST, R.looks(R.MOST))["c23"]
            p = [passes(x) for x in (a, b, other)]
            off += [(rows[i]["name"], D.MARKS[k], *(q[k] for q in p)) for k in range(4) if len({q[k] for q in p}) > 1]
            early = max(abs(x / y - 1) for u in (b, other) for w in ("last", "average") for x, y in zip(a[w][:40], u[w][:40]) if y > 1e-9)
            print(f"{rows[i]['name']} ({rows[i]['nodes']}): lab {p[0]}, th54_run {p[1]}, mine {p[2]}; first 40 looks within {early:.0e}", flush=True)
        print(f"{80 - len(off)} of 80 readings the same in all three; others (lab, th54_run, mine):", off)
    elif what == "draw":
        draw()
    elif what in ("run", "look"):
        part, parts = map(int, args)
        path = X.HOME / f"lab-{what}{'s' * (what == 'run')}-{part}.jsonl"
        done, games = R.seen(path), [(r, 1_046_000 + i) for i, r in enumerate(drawn())]
        if what == "look":
            games = [(r, 1_040_000 + i) for i, r in enumerate(R.names("trial"))] + [x for x in games if x[0]["kind"] == "fresh"]
        for i, (r, seed) in enumerate(games):
            if i % parts != part or r["name"] in done:
                continue
            g = X.game(r["name"], seed)
            row = dict(game=r["name"], family=r["family"], nodes=len(g.nodes))
            if what == "run":
                order = list(ARMS)[i % 3:] + list(ARMS)[:i % 3]      # which arm goes first changes from tree to tree, for the seconds' sake
                row["arms"] = curves(g, {k: ARMS[k] for k in order}, X.HOME / f"lab-{part}.tree", stop=1e-10)
            else:
                at = R.looks(R.MOST)
                got = R.ours(g, {str(c): f"const {c} 0 0" for c in CONSTANTS} | {"half": R.OURS["half"]}, R.MOST, at)
                row |= dict(at=at, arms={k: dict(last=R.short(v["last"]), average=R.short(v["average"])) for k, v in got.items()})
            R.add(path, row)
    elif what == "read":
        read()
        (X.RESULTS / "th54-lab.md").write_text("\n".join(D.say) + "\n", encoding="utf-8", newline="\n")
    elif what == "luck":                                             # the trees of `check` on which the programs parted: th54_run.rs with payoffs moved by about their last digit
        rows = R.names("test")
        for name in ("signal:seed=1046864", "goofspiel:4:info=winners+noise:0.03:1042188", "goofspiel:4:info=winners+noise:0.03:1046960", "goofspiel:4:info=winners:payoff=points+noise:0.3:1043271"):
            i = next(i for i, r in enumerate(rows) if r["name"] == name)
            g, out = X.game(name, 1_040_000 + i), []
            nodes, rng = g.nodes.copy(), np.random.default_rng(1_047_991)
            for _ in range(6):
                nodes["value"] = g.nodes["value"] * (1 + 2e-16 * rng.integers(-2, 3, len(nodes)))
                out.append(passes(R.ours(X.G.Game(nodes.copy(), g.child, g.prob, g.owner, g.tags, g.name), {"c23": R.OURS["c23"]}, R.MOST, R.looks(R.MOST))["c23"]))
            print(name, out)
