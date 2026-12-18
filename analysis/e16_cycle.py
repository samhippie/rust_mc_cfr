"""Which cycles does `/gain` miss, and why? (E16, on `lab cycle` output)

    python analysis/e16_cycle.py FILE.csv [MIN_SWING]

`lab cycle` writes, for W iterations after T, each action's strategy, instant regret and
accumulated regret, and each infoset's reach, the gain's running k and the guess's scale.
Here, per run: the infosets whose strategy swings with period two (moves more than
MIN_SWING, default 1e-3, in one iteration and comes back to within a quarter of that in
two), and for each the cycle model's ratio g (1 + 2 theta) / 2, which is above 1 where the
model says the infoset cycles: with the gain's running k, and with k measured over the window
itself (-sum dr dx / sum dx^2 over its iterations). The strategy a player's instant regret
answers is the one it played in its pass: player 2's of the same iteration, and player 1's
as recorded after the iteration before (the record is taken after both passes, when player 1
has already moved on).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(path):
    """`lab cycle`'s two files, PATH (or PATH.gz) and its .infosets.csv(.gz)"""
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    name = str(path)
    base, ext = (name[:-7], ".csv.gz") if name.endswith(".csv.gz") else (name[:-4], ".csv")
    return pd.read_csv(path), pd.read_csv(base + ".infosets" + ext)


def per_infoset(a, i, min_swing=1e-3):
    rows = []
    for (game, rule), x in a.groupby(["game", "rule"], sort=False):
        info = i[(i.game == game) & (i.rule == rule)]
        player = info.groupby("infoset").player.first()
        steps = np.sort(x.step.unique())
        # arrays [step, action] in action order
        x = x.sort_values(["step", "infoset", "action"])
        n_actions = len(x) // len(steps)
        sigma = x.sigma.to_numpy().reshape(len(steps), n_actions)
        instant = x.instant.to_numpy().reshape(len(steps), n_actions)
        regret = x.regret.to_numpy().reshape(len(steps), n_actions)
        owner = x[x.step == steps[0]].infoset.to_numpy()
        info = info.sort_values(["step", "infoset"])
        n_info = len(info) // len(steps)
        cf = info.cf_reach.to_numpy().reshape(len(steps), n_info)
        k_run = info.k.to_numpy().reshape(len(steps), n_info)
        scale = info.scale.to_numpy().reshape(len(steps), n_info)
        ids = info[info.step == steps[0]].infoset.to_numpy()  # every infoset, or those a file kept
        for j, s in enumerate(ids):
            cols = np.flatnonzero(owner == s)
            if player[s] == 0:
                # player 1: the strategy before the iteration's regret
                sg, r, rows_k = sigma[:-1, cols], instant[1:, cols], slice(1, None)
            else:
                sg, r, rows_k = sigma[:, cols], instant[:, cols], slice(None)
            dx = np.diff(sg, axis=0)
            dr = np.diff(r, axis=0)
            one = np.abs(dx).sum(axis=1)
            two = np.abs(sg[2:] - sg[:-2]).sum(axis=1)
            swing, back = np.median(one), np.median(two)
            square = (dx * dx).sum()
            k_cyc = max(-(dr * dx).sum() / square, 0.0) if square > 1e-24 else np.nan
            # projected through the normalisation at the mean of the two strategies:
            # P dr = dr - mid (1 . dr), and k = -(dx . P dr) / |dx|^2
            mid = 0.5 * (sg[1:] + sg[:-1])
            cross = (dr * dx).sum() - ((mid * dx).sum(axis=1) * dr.sum(axis=1)).sum()
            k_proj = max(-cross / square, 0.0) if square > 1e-24 else np.nan
            S = np.median(np.maximum(regret[:, cols], 0).sum(axis=1))
            theta = np.median(scale[rows_k, j])
            k = np.median(k_run[rows_k, j])
            rows.append(dict(game=game, rule=rule, infoset=s, player=int(player[s]) + 1, actions=len(cols),
                             swing=swing, back=back, cycling=swing > min_swing and back < 0.25 * swing,
                             cf_reach=np.median(cf[:, j]), regret_size=np.median(np.abs(r).sum(axis=1)),
                             S=S, theta=theta, k_run=k, k_cycle=k_cyc,
                             ratio_run=(k / S) * (1 + 2 * theta) / 2 if S > 0 else np.nan,
                             ratio_cycle=(k_cyc / S) * (1 + 2 * theta) / 2 if S > 0 else np.nan,
                             k_proj=k_proj, ratio_proj=(k_proj / S) * (1 + 2 * theta) / 2 if S > 0 else np.nan))
    return pd.DataFrame(rows)


def main():
    path = sys.argv[1]
    min_swing = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3
    d = per_infoset(*load(path), min_swing)
    pd.set_option("display.width", 220)
    for (game, rule), x in d.groupby(["game", "rule"], sort=False):
        c = x[x.cycling].sort_values("regret_size", ascending=False)
        print(f"== {game} {rule}: {len(c)} of {len(x)} infosets swing with period two "
              f"(holding {c.regret_size.sum() / max(x.regret_size.sum(), 1e-300):.0%} of the summed |instant regret|)")
        if len(c):
            print(c[["infoset", "player", "actions", "swing", "back", "cf_reach", "regret_size", "S", "theta", "k_run", "k_cycle", "k_proj", "ratio_run", "ratio_cycle", "ratio_proj"]]
                  .head(12).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        moving = x[x.swing > 1e-6]
        if len(moving):
            print("   infosets that move: model ratios with the projected k, cycling against not:")
            for flag, y in moving.groupby("cycling"):
                q = y.ratio_proj.dropna()
                print(f"     {'cycling' if flag else 'not cycling':12s} {len(y):4d}: ratio median {q.median():.3g}, "
                      f"share above 1 {(q > 1).mean():.0%}, share above 0.8 {(q > 0.8).mean():.0%}")
    return d


if __name__ == "__main__":
    main()
