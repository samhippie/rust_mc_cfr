"""Topic 62, looked at after the verdicts were known: no lines, not planned            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/t62_look.py          results/t62-look.md

  WHOSE FAULT   the rare copy's error in its two halves: what player 1's best answer gains from player 2's calls, and player 2's from player 1's bluffs
  FROZEN        a policy with bluff and call both over 0.99 in the rare copy
  THE SLIDE     tables, 0.3 bluffs a pass: change of the log-odds of the call from one copy of the reference to the next, by how many bluffs were drawn in these 100 passes. From pass 200 on
"""

import sys

sys.dont_write_bytecode = True
import t62_verdict as V                                                     # idle priority, processor 20
import numpy as np

G = V.G


def main():
    parts = [x for x in V.parts() if x[0]["tag"] == ""]
    parts.sort(key=lambda x: (x[0]["player"] == "net", list(G.KINDS).index(x[0]["kind"]), -x[0]["bluffs"], x[0]["pull"]))
    late = [t - 1 for t in V.LATE]
    out = ["# Topic 62, looked at afterwards (no lines, not planned)", "", "Written by `t62_look.py`.", "", "## Whose wrong answer makes the error?", "", "Rare copy, passes 520 to 1,000, mean over seeds. *Best:* the lowest error any reading of a run ever had, median over seeds, and its pass.", ""]
    rows, frozen = [], []
    for p, q, _ in parts:
        if p["bluffs"] not in (0.3, 10, 300) or p["player"] == "table" and p["bluffs"] != 0.3:
            continue
        a = G.KINDS[p["kind"]][1]
        half = np.array([[[x / 2 for x in G.gains(q[r, t, 3], q[r, t, 2], a)] for t in late] for r in range(len(q))])
        e = np.array([[G.error(q[r, t - 1, 3], q[r, t - 1, 2], a) for t in V.READ] for r in range(len(q))])
        rows.append([p["player"], V.SHOW[p["kind"]], f"{p['bluffs']:g}", p["pull"], V.num(half[..., 0].mean()), V.num(half[..., 1].mean()), f"{q[:, late, 2].mean():.2f} ({G.right(a)[1]:.2f})", f"{q[:, late, 3].mean():.2f} ({G.right(a)[0]:.2f})", f"{V.num(np.median(e.min(1)))}, {np.median(np.array(V.READ)[e.argmin(1)]):.0f}"])
    out += V.grid(["Player", "Game", "Bluffs a pass", "Pull", "From player 2's calls", "From player 1's bluffs", "Bluff (right)", "Call (right)", "Best, pass"], rows)
    for p, q, c in parts:
        if (p["player"], p["kind"]) != ("net", "opposite"):
            continue
        f = (q[..., 2] > 0.99) & (q[..., 3] > 0.99)
        first = [int(np.argmax(x)) + 1 if x.any() else None for x in f]
        frozen.append([f"{p['bluffs']:g}", p["pull"], f"{int(f[:, -1].sum())} of {len(q)}", f"{100 * f[:, 500:].mean():.0f}%", ", ".join(str(x) if x else "never" for x in first), f"{c[:, 500:, 7].sum(1).mean():.1f}", V.num(1 - q[:, 500:, 2].mean())])
    out += ["## Networks on *opposite*: frozen in a corner", "", "Both players' chances over 0.99 in the rare copy, where 12.5% bluffs and 87.5% calls are right.", "",
            *V.grid(["Bluffs a pass", "Pull", "Frozen at pass 1,000", "Share of passes 501 to 1,000", "First pass, by seed", "Weak hands given up in passes 501 to 1,000, a run", "Mean chance to give up"], frozen)]
    rows = []
    for p, q, c in parts:
        if p["player"] != "table" or p["bluffs"] != 0.3:
            continue
        z = np.log(q[..., 3] / (1 - q[..., 3]))[:, [t - 1 for t in range(200, 1001, 100)]]
        move = np.diff(z, axis=1).ravel()
        seen = c[..., 8:].sum(2)[:, 200:].reshape(len(q), 8, 100).sum(2).ravel()
        groups = [seen == 0, (seen > 0) & (seen <= 10), (seen > 10) & (seen <= 30), seen > 30]
        rows.append([V.SHOW[p["kind"]], p["pull"], f"{(1 - G.KINDS[p['kind']][1]) / p['pull']:.2f}", *(f"{move[g].mean():+.2f} ({g.sum()})" if g.any() else "none" for g in groups)])
    out += ["## The slide, from copy to copy", "", "Change of ln(call / fold) in the rare copy over 100 passes, by the bluffs drawn in them (in brackets: how many such stretches, ten seeds with eight each). Below 0: towards folding. The guide says: minus the third column, if none is drawn.", "",
            *V.grid(["Giving up costs (game)", "Pull", "Wrong call costs, in pulls", "No bluff drawn", "1 to 10", "11 to 30", "Over 30"], rows)]
    text = "\n".join(out) + "\n"
    (V.RESULTS / "t62-look.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
