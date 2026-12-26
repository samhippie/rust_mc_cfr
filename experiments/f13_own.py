"""Follow-up F13 of batch 10, the coordinator's own recount: every translated answer of the ten fresh duels scored in the full game by t75_own.py's Game (copied here in effect by loading only its class), then medians, the counts of bad duels and both draws together.
    python experiments/f13_own.py"""
import ast
from pathlib import Path
import numpy as np, pandas as pd
src = (Path(__file__).parent / "t75_own.py").read_text(encoding="utf-8"); exec(compile(ast.Module([n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)], []), "t75_own.py", "exec"))   # the class alone, not the script
F = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f13"); R = Path(__file__).resolve().parent.parent / "results"; name = lambda g: g.replace(":", "-")
c = pd.read_csv(R / "f13-cuts.csv"); bad = same = 0.0
for g, x in c.groupby("game"):
    t = Game(F / "trees" / name(g) / "full.tree"); even = t.error(np.repeat(1 / t.rows, t.rows)); P = pd.read_csv(F / "places" / name(g) / "full.csv", dtype=str).fillna(""); ty = [P[P.player == p].type.nunique() for p in ("1", "2")]; assert ty == [x.types1.iloc[0], x.types2.iloc[0]] and max(ty) > 1
    for r in x.itertuples():
        q = np.fromfile(F / "translated" / name(g) / f"{r.kind}-{r.rule}.f64"); bad = max(bad, abs(t.error(q) - r.error), abs(even - r.even_error)); assert abs(np.add.reduceat(q, t.r0) - 1).max() < 1e-9
        if r.kind == "less":                                                    # equal play at places that differ only in what isn't seen
            key = P.drop(columns=["place", "first_row", "other"]).agg("|".join, axis=1); z = np.array([np.pad(q[a:a + n], (0, t.rows.max() - n)) for a, n in zip(t.r0, t.rows)]); same = max(same, pd.DataFrame(z).groupby(key.values).agg(np.ptp).values.max())
print("largest difference from the table", bad, "| play at places that look alike differs by at most", same)
c["share"] = c.error / c.even_error; print(c.pivot_table(index=["game", "types1", "types2"], columns=["kind", "rule"], values="share").round(3).to_string()); q = lambda v: f"{np.median(v):.3f}"
h = pd.read_csv(R / "t75-shorter.csv"); h["share"] = h.error / h.even_error; u = pd.read_csv(R / "t75-cuts.csv"); u = u[(u.kind == "less") & (u.family == "duel")]; ev = h.drop_duplicates("game").set_index("game").even_error; u = u.assign(share=u.cut_error / u.game.map(ev)); two = {f"duel:seed={s}:stages=4:see=1" for s in (26031, 22326, 94061, 66156, 75568, 81067)}
for kind, old in (("shorter", h), ("less", u)):
    for rule in ("UC", "half"):
        a, y = old[(old.rule == rule) & old.game.isin(two)].share.values, c[(c.kind == kind) & (c.rule == rule)].share.values; b = np.r_[a, y]; print(f"{kind:8s}{rule:5s} topic 75 {q(a)} ({len(a)}) fresh {q(y)} ({len(y)}) both {q(b)} | a third or more: {(a >= 1 / 3).sum()} + {(y >= 1 / 3).sum()} | under a tenth: {(a <= .1).sum()} + {(y <= .1).sum()} | largest {b.max():.2f} | redrawn 90% of the fresh median", np.quantile(np.median(y[np.random.default_rng(13).integers(0, len(y), (20000, len(y)))], 1), [.05, .95]).round(3))
