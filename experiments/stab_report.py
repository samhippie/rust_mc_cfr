"""Tables for results/stab-report.md from experiments/stab_shift.py's outputs.

    python experiments/stab_report.py noise results/stab-noise-det-1000.csv [...]
    python experiments/stab_report.py copies results/stab-copies-halfb-5000.csv

Scores are log10(max(min(nc, nc_last), 1e-15)), as everywhere in the lab."""
import sys

import numpy as np
import pandas as pd

FLOOR = 1e-15


def score(nc, last):
    return np.log10(np.maximum(np.minimum(nc, last), FLOOR))


def noise(path):
    d = pd.read_csv(path)
    d["shift"] = d["shift"].astype(str)
    print(f"\n## {path}: {d.game.nunique()} games")
    rows = []
    for g, x in d.groupby("game"):
        r = x.range.iloc[0]
        rel = x[~x["shift"].str.startswith("x")]  # the 9 range shifts
        ex = x[x.exact == 1]
        rows.append({
            "game": g, "range": r,
            "sd_plain": rel.plain.std() / r, "sd_precise": rel.precise.std() / r,
            "spread_plain": (rel.plain.max() - rel.plain.min()) / r, "spread_precise": (rel.precise.max() - rel.precise.min()) / r,
            "err_plain": (x.plain - x.precise).abs().max() / r,
            "exact_trees": len(ex),
            "exact_spread_plain": (ex.plain.max() - ex.plain.min()) / r if len(ex) > 1 else np.nan,
            "exact_spread_precise": (ex.precise.max() - ex.precise.min()) / r if len(ex) > 1 else np.nan,
            "neg_plain": int((x.plain < 0).sum()), "neg_precise": int((x.precise < 0).sum()),
            "min_plain": x.plain.min() / r, "min_precise": x.precise.min() / r,
            "nc": x.precise.iloc[0] / r,
        })
    t = pd.DataFrame(rows)
    q = lambda s: f"median {s.median():.2g}, 90% {s.quantile(0.9):.2g}, max {s.max():.2g}"  # noqa: E731
    print(f"- sd over the 9 rounding copies / range: plain {q(t.sd_plain)}; precise {q(t.sd_precise)}")
    print(f"- spread over the 9 copies / range: plain {q(t.spread_plain)}; precise {q(t.spread_precise)}")
    print(f"- ratio sd_plain / sd_precise per game: median {(t.sd_plain / t.sd_precise.replace(0, np.nan)).median():.2f}")
    print(f"- plain's evaluation error (|plain - precise| on the same tree) / range: {q(t.err_plain)}")
    e = t[t.exact_trees > 1]
    if len(e):
        print(f"- {len(e)} games with exact shifts ({e.exact_trees.min()}-{e.exact_trees.max()} trees, same exact NashConv): "
              f"spread / range plain {q(e.exact_spread_plain)}; precise {q(e.exact_spread_precise)}")
    print(f"- negative NashConvs (of {len(d)} evaluations): plain {int(t.neg_plain.sum())} in {int((t.neg_plain > 0).sum())} games "
          f"(lowest {t.min_plain.min():.2g} x range); precise {int(t.neg_precise.sum())} (lowest {t.min_precise.min():.2g} x range)")
    small = t[t.nc < 1e-14]
    print(f"- games whose NashConv / range is below 1e-14: {len(small)}")
    return t


def bootstrap(diffs, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(diffs)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return np.quantile(means, 0.05), np.quantile(means, 0.95)


def copies(path, base="ucf"):
    d = pd.read_csv(path)
    from stab_shift import VARIANTS
    inv = {v: k for k, v in VARIANTS.items()}
    d["variant"] = d.rule.map(lambda r: inv.get(r, r))
    d["s"] = score(d.nash_conv, d.nash_conv_last)
    d["sp"] = score(d.nash_conv_p, d.nash_conv_last_p)
    games = sorted(set(d[d.variant == base].game))
    print(f"\n## {path}: {len(games)} games, variants {sorted(d.variant.unique())}, {d.seconds.sum() / 3600:.2f} solve-hours")
    b = d[d.variant == base].set_index(["game", "copy"])
    order = [v for v in VARIANTS if v in set(d.variant)]
    # variants run on a subset of the games (VARIANT@SET) are compared on that subset, with
    # UCF's row on it shown as "ucf@N"
    rows = []
    for v in order:
        vg = sorted(set(d[d.variant == v].game))
        if v != base and len(vg) < len(games) and (base, len(vg)) not in rows:
            rows.append((base, len(vg)))
        rows.append((v, len(vg)))
    print("GM ratio = geometric-mean NashConv of the variant over UCF's on the same games (below 1: better), from per-game means over the copies.\n")
    print("| variant | scoring | games | moved | > 0.01 | > 0.1 | > 1 | mean spread | median | max | set mean by copy (min … max) | spread of set mean | vs UCF: GM ratio [5–95%] | games better/worse by > 0.1 | runs identical to UCF |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v, n in rows:
        x = d[d.variant == v]
        vg = sorted(set(x.game))
        if v == base and n < len(games):
            sub = sorted(set(d[(d.variant != base)].groupby("variant").filter(lambda t: t.game.nunique() == n).game))
            x, vg = x[x.game.isin(sub)], sub
        for col, label in (("s", "plain"), ("sp", "precise")):
            per = x.groupby("game")[col].agg(lambda s: s.max() - s.min())
            setmean = x.groupby("copy")[col].mean()
            mean_v = x.groupby("game")[col].mean()
            mean_b = b.groupby("game")[col].mean()
            diff = (mean_v - mean_b).reindex(vg)
            lo, hi = bootstrap(diff.values)
            same = x.set_index(["game", "copy"])
            ident = ((same.nash_conv == b.nash_conv.reindex(same.index)) & (same.nash_conv_last == b.nash_conv_last.reindex(same.index))).sum()
            name = v if v != base or n == len(games) else f"{v}@{n}"
            print(f"| {name} | {label} | {len(vg)} | {int((per > 0).sum())} | {int((per > 0.01).sum())} | {int((per > 0.1).sum())} | {int((per > 1).sum())} | "
                  f"{per.mean():.3f} | {per.median():.3f} | {per.max():.2f} | {setmean.min():.3f} … {setmean.max():.3f} | {setmean.max() - setmean.min():.3f} | "
                  f"{10 ** diff.mean():.3f} [{10 ** lo:.3f}, {10 ** hi:.3f}] | {int((diff < -0.1).sum())}/{int((diff > 0.1).sum())} | {ident}/{len(same)} |")
    # per-game spread against UCF's, paired by game
    print("\nPer-game spread (max - min over the copies) against UCF's, paired by game: games narrower / wider by > 0.01, "
          "mean difference [5-95% bootstrap over games]:")
    for v in order:
        if v == base:
            continue
        x = d[d.variant == v]
        for col, label in (("s", "plain"), ("sp", "precise")):
            sv = x.groupby("game")[col].agg(lambda s: s.max() - s.min())
            sb = d[d.variant == base].groupby("game")[col].agg(lambda s: s.max() - s.min())
            diff = (sv - sb).reindex(sorted(set(x.game)))
            lo, hi = bootstrap(diff.values)
            print(f"- {v} ({label}): {int((diff < -0.01).sum())} narrower / {int((diff > 0.01).sum())} wider of {len(diff)}; "
                  f"mean {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # decisions
    print("\nDecision counts (means over runs) and runs whose counts equal UCF's same copy:")
    for v in order:
        x = d[d.variant == v].set_index(["game", "copy"])
        same = ((x.paced_down == b.paced_down.reindex(x.index)) & (x.restarts == b.restarts.reindex(x.index)) & (x.resets == b.resets.reindex(x.index))).sum()
        print(f"- {v}: paced_down {x.paced_down.mean():.0f}, restarts {x.restarts.mean():.1f}, resets {x.resets.mean():.1f}, checks {x.checks.mean():.0f}; "
              f"counts equal to UCF's: {same}/{len(x)}")
    # precise scoring against plain scoring, per run
    s = d[d.variant == base]
    dd = (s.sp - s.s)
    print(f"\nPrecise against plain scoring ({base}, {len(s)} runs): changed {int((dd != 0).sum())}, by > 0.01 {int((dd.abs() > 0.01).sum())}, "
          f"by > 0.1 {int((dd.abs() > 0.1).sum())}, largest {dd.abs().max():.3f}; mean change {dd.mean():+.4f}; "
          f"runs at the floor plain {int((s.s <= -15).sum())}, precise {int((s.sp <= -15).sum())}")
    return d


if __name__ == "__main__":
    sys.path.insert(0, "experiments")
    mode = sys.argv[1]
    for p in sys.argv[2:]:
        (noise if mode == "noise" else copies)(p)
