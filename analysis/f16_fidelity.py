"""Topic 16 follow-up 2: the two fidelity doubts

    python analysis/f16_fidelity.py        # writes results/f16-fidelity.md

(a) APDCFR+'s discount. The APCFR+ paper (arXiv 2503.12770v2, Appendix C) prints APDCFR+'s update as
    R^_t = [ w_t R_t + r_{t-1} / (1 + alpha_t) ]+   and   R_{t+1} = [ R_t + w_t r_t ]+,
    w_t = lambda t^beta / (kappa + t^beta) (lambda 20, kappa 500, beta 1.5, alpha_max 9): the weight sits on
    the accumulated regrets in the prediction step and on each iteration's regrets in the accumulation
    step. The lab's wpcfr+/apc:9 (topic 16's APDCFR+) discounts the accumulated regrets by the weights'
    ratio, so lambda cancels and the prediction step carries no weight. wpcfr+/apc:9/wlit:20 is the
    printed form (alpha's |dR|^2 in the printed R's units too). Half B at 5,000, 2 copies each of the
    printed form, the lab's form and APCFR+ (pcfr+/apc:5), all new runs (results/f16-fu2a.csv), with PCFR+'s
    2 copies from follow-up 5 (results/f16-fu5b.csv) for scale.
(b) Restarted PCFR+'s restart. The lab's pcfr+/restart-avg:0.5 restarts by giving each infoset's regrets
    the candidate's shares at the regrets' own mass (kept mass), and keeps the average's sums and clock.
    pcfr+/restart-avg:0.5/fresh starts a fresh run: the regrets keep a 1e-12 trace spread as the
    candidate (so the candidate is played next and the next pass outweighs it), the guess goes, the
    average strategy's sums empty and its clock restarts, and the candidate is the fresh run's own
    average. Half B at 5,000 (results/f16-halfb.csv) and the 69 at 50,000 (results/f16-long69.csv), 2
    copies each, 5 on signal:seed=9 and signal:seed=554+mistake:30:1:257.

Scores: log10 min(answer, last iterate) NashConv at the budget (precise scoring on every run here),
floored at rel2 (2e-15 x range) and abs (1e-15); ratios as analysis/rep2_tables.py (geometric mean over
games, 5-95% band over 20,000 draws of one copy per game and rule).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f16_common as fc  # noqa: E402

WLIT, APDCFR, APCFR, PCFR = "wpcfr+/apc:9/wlit:20", "wpcfr+/apc:9", "pcfr+/apc:5", "pcfr+"
KEPT, FRESH = "pcfr+/restart-avg:0.5", "pcfr+/restart-avg:0.5/fresh"
NAMES = {WLIT: "APDCFR+ as printed (wlit)", APDCFR: "APDCFR+, the lab's reading", APCFR: "APCFR+", PCFR: "PCFR+",
         KEPT: "Restarted PCFR+, kept mass", FRESH: "Restarted PCFR+, fresh state"}
SIGNALS = ["signal:seed=9", "signal:seed=554+mistake:30:1:257"]


def head():
    return ["| comparison | floor | games | copies per game | gm ratio, mean over copies (5-95% band) | first wins in every copy | "
            "first loses in every copy | depends on the copy | first 10x behind in every copy |", "|---|---|---|---|---|---|---|---|---|"]


def row(d, games, a, b, floor):
    c = fc.compare(d, games, a, b, floor)
    if c is None:
        return None, f"| {NAMES[a]} / {NAMES[b]} | {floor} | 0 | | | | | | |"
    return c, (f"| {NAMES[a]} / {NAMES[b]} | {floor} | {c['n']} | {fc.copies_per_game(d, a, games)} / {fc.copies_per_game(d, b, games)} | "
               f"{fc.fmt_ratio(c)} | {c['win']} | {c['lose']} | {c['dep']} | {c['ten_a']} |")


def main():
    a, b = fc.halves()
    st = fc.stalled()
    out = ["# Topic 16 follow-up 2: fidelity of APDCFR+ and of Restarted PCFR+'s restart", "",
           "Written by `analysis/f16_fidelity.py`. " + " ".join(__doc__.split("\n\n")[1:4]).replace("\n", " "), ""]
    verdict = []
    # (a)
    parts = [fc.read(n) for n in ("f16-fu2a.csv", "f16-fu5b.csv") if fc.source(n).exists()]
    if parts:
        d = fc.finals(pd.concat(parts, ignore_index=True), 5000)
        out += ["## (a) APDCFR+ on half B at 5,000", ""] + head()
        for floor in fc.FLOORS:
            for x, y in ((WLIT, APCFR), (APDCFR, APCFR), (WLIT, APDCFR), (WLIT, PCFR), (APDCFR, PCFR), (APCFR, PCFR)):
                c, r = row(d, b, x, y, floor)
                out.append(r)
                if c and (x, y) in ((WLIT, APCFR), (APDCFR, APCFR)):
                    verdict.append(f"(a) {floor}: {NAMES[x]} over APCFR+ on half B = {fc.fmt_ratio(c)} ({c['n']} games)")
        out.append("")
        # where the lab's reading loses: the worst games
        w = d[d.rule.isin([WLIT, APDCFR, APCFR])].groupby(["game", "rule"]).rel2.mean().unstack()
        w["lab_over_apc"] = w[APDCFR] - w[APCFR]
        w["printed_over_apc"] = w[WLIT] - w[APCFR]
        out += ["Games where the lab's reading is furthest behind APCFR+ (rel2, mean over copies, log10):", "",
                "| game | APCFR+ | lab's reading | printed | lab - APCFR+ | printed - APCFR+ |", "|---|---|---|---|---|---|"]
        for g, r in w.sort_values("lab_over_apc", ascending=False).head(10).iterrows():
            out.append(f"| `{g}` | {r[APCFR]:.2f} | {r[APDCFR]:.2f} | {r[WLIT]:.2f} | {r['lab_over_apc']:+.2f} | {r['printed_over_apc']:+.2f} |")
        out.append(f"\nGames the lab's reading trails APCFR+ by more than 1 order: {(w.lab_over_apc > 1).sum()} of {len(w)}; the printed "
                   f"form: {(w.printed_over_apc > 1).sum()}.\n")
    # (b)
    for label, name, budget, games in (("half B at 5,000", "f16-halfb.csv", 5000, b), ("the 69 at 50,000", "f16-long69.csv", 50_000, st)):
        if not fc.source(name).exists():
            continue
        d = fc.finals(fc.read(name), budget)
        d = d[d.rule.isin([KEPT, FRESH])]
        # PCFR+ without restarts for scale: follow-up 5's 2 copies on half B (precise); E11's single run on the 69 (plain)
        if budget == 5000 and fc.source("f16-fu5b.csv").exists():
            p = fc.finals(fc.read("f16-fu5b.csv"), 5000)
            d = pd.concat([d, p[p.rule == PCFR]], ignore_index=True)
        elif budget == 50_000:
            p = fc.read("e11-long.csv")
            d = pd.concat([d, fc.finals(p[p.rule == PCFR], 50_000)], ignore_index=True)
        out += [f"## (b) Restarted PCFR+'s restart, {label}", ""] + head()
        for floor in fc.FLOORS:
            c, r = row(d, games, FRESH, KEPT, floor)
            out.append(r)
            if c:
                verdict.append(f"(b) {label}, {floor}: fresh over kept = {fc.fmt_ratio(c)} ({c['n']} games; fresh behind in every copy on "
                               f"{c['lose']}, ahead in every copy on {c['win']})")
            for x in (FRESH, KEPT):
                c2, r2 = row(d, games, x, PCFR, floor)
                out.append(r2)
                if c2 and x == FRESH:
                    verdict.append(f"(b) {label}, {floor}: fresh over PCFR+ without restarts = {fc.fmt_ratio(c2)} ({c2['n']} games)")
        out += ["", "PCFR+ without restarts: " + ("follow-up 5's 2 copies (results/f16-fu5b.csv, precise)" if budget == 5000 else
                "E11's single recorded run (results/e11-long.csv, plain scoring)") + ".", ""]
        sig = [g for g in SIGNALS if g in games]
        if sig:
            out += ["| game | rule | copies | lowest / median / highest (rel2) |", "|---|---|---|---|"]
            for g in sig:
                for r in (KEPT, FRESH):
                    x = d[(d.game == g) & (d.rule == r)].rel2
                    out.append(f"| `{g}` | {NAMES[r]} | {len(x)} | {x.min():.2f} / {x.median():.2f} / {x.max():.2f} |")
            out.append("")
        if budget == 50_000:
            heavy = fc.heavy8()
            for nm, gs in (("the 61", [g for g in st if g not in heavy]), ("the heavy 8", heavy)):
                c, r = row(d, gs, FRESH, KEPT, "rel2")
                out += [f"{nm}: " + (f"fresh over kept {fc.fmt_ratio(c)} ({c['n']} games)" if c else "-"), ""]
    out += ["## Verdict lines", ""] + [f"- {v}" for v in verdict] + [""]
    (fc.RESULTS / "f16-fidelity.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
