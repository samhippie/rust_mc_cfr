"""Reading the lab's result files: curves, budgets, medians and paired ratios.

A run is one (game, rule, estimator, batch, seed); its rows are checkpoints along the run.
Values are NashConv (the sum of both best-response gains), as Li et al. and the README report; the trainer prints half of it.
"""

import numpy as np
import pandas as pd

CONFIG = ["game", "rule", "estimator", "batch"]
RNG = np.random.default_rng(0)


def load(path):
    frame = pd.read_csv(path, dtype={"batch": str, "seed": int})
    frame["nc"] = frame["nash_conv"]
    frame["nc_last"] = frame["nash_conv_last"]
    return frame


def at_budget(frame, budget, axis="touches", column="nc"):
    """Each run's value at `budget`, interpolating log value against log budget between
    the checkpoints either side; runs that stop short of it are left out."""
    rows = []
    for key, run in frame.groupby(CONFIG + ["seed"], sort=False):
        run = run.sort_values(axis)
        x, y = run[axis].to_numpy(float), run[column].to_numpy(float)
        if x[-1] < budget * 0.999:
            continue
        if budget <= x[0]:
            value = y[0]
        else:
            i = np.searchsorted(x, budget)
            if i < len(x) and x[i] <= budget * 1.001:
                value = y[i]
            elif i >= len(x):
                value = y[-1]
            else:
                lx, ly = np.log(x[i - 1 : i + 1]), np.log(np.maximum(y[i - 1 : i + 1], 1e-300))
                value = float(np.exp(np.interp(np.log(budget), lx, ly)))
        rows.append(dict(zip(CONFIG + ["seed"], key), value=value))
    return pd.DataFrame(rows)


def bootstrap(values, statistic, draws=2000):
    values = np.asarray(values, float)
    if len(values) < 2:
        return statistic(values), np.nan, np.nan
    samples = RNG.choice(values, (draws, len(values)))
    stats = np.apply_along_axis(statistic, 1, samples)
    return statistic(values), *np.percentile(stats, [2.5, 97.5])


def summary(values, reference):
    """Median NashConv per configuration with a 95% bootstrap interval, and the
    geometric mean, over shared seeds, of its ratio to `reference` (a function from a
    configuration's row to the reference configuration's (rule, estimator, batch))."""
    out = []
    index = values.set_index(CONFIG + ["seed"])["value"].sort_index()
    for key, group in values.groupby(CONFIG, sort=False):
        config = dict(zip(CONFIG, key))
        median, lo, hi = bootstrap(group["value"], np.median)
        row = dict(config, seeds=len(group), median=median, lo=lo, hi=hi)
        ref = reference(config)
        if ref is not None:
            ref_key = (config["game"], *ref)
            try:
                ref_values = index.loc[ref_key]
                paired = pd.concat([group.set_index("seed")["value"], ref_values], axis=1, join="inner").to_numpy()
                logs = np.log(paired[:, 0] / paired[:, 1])
                g, glo, ghi = bootstrap(logs, np.mean)
                row.update(ratio=np.exp(g), ratio_lo=np.exp(glo), ratio_hi=np.exp(ghi))
            except KeyError:
                pass
        out.append(row)
    return pd.DataFrame(out)


def budget_label(b):
    """1e+04 as 1e4, 1.5e+06 as 1.5e6"""
    mantissa, exponent = f"{b:.2g}".split("e") if "e" in f"{b:.2g}" else (f"{b:g}", "0")
    return f"{mantissa}e{int(exponent)}"


def fmt(x, digits=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}g}"


def markdown(table, columns, headers=None):
    headers = headers or columns
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines)
