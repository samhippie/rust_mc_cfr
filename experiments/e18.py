"""E18: the open questions after E17

E17's pace, undone at restarts (`/gainp:10:0.6/pace:0.1:undo` on R/sparse, UNDO here), became
the default for long runs. It left five questions: whether sums that are too small can be
grown safely, a pace between the plain and the undone one, three games where the pace loses
by orders, E11's six big games, and the pace without restarts.

big      UNDO on E11's six big games at E12's budgets (the gain, the switch and the quarter
         ran there in E12 to E15).
sens     The refund (`/pace:LO:HI:refund`: where g > HI a lift gives back what the pace took,
         never more) on SENSITIVE, seven of the 69 stalled games at 50,000 iterations: the
         three UNDO loses by orders to GAINP, the two it wins by orders, and two that stay
         stalled under every rule. With undo, HI 0.4 (where the gain starts to cut the
         guess at C 0.6) and 1; without undo, HI 0.4.

screen   The 192 mixed games at 5,000 iterations: the three refunds above, and without
         restarts GAINP's rule alone, with the plain pace and with the pace refunded.
small    The three refunds on the 14 hard games (100,000) and E11's 69 stalled (50,000).
pooled   The gain's k pooled (`/gainp:10:0.6:pooled`: one ratio of running sums, so passes
         that barely move add no bias), alone and with `mass` (lift where g > 2C), each
         with and without UNDO's pace, on SENSITIVE (50,000) and the 192 mixed (5,000).

pmu      The best of the screen, PMU (`/gainp:10:0.6:mass:pooled/pace:0.1:undo` on R/sparse:
         the pooled gain lifts sums where g > 2C, the pace shrinks them where g < LO), on
         the 14 hard and 69 stalled games, then the 18 fresh big games.
pmu-big  PMU on E11's six big games.

cap      The pace capped (`/pacecap:CAP`: an infoset's regrets shrunk at most CAP times since
         the last restart) on UNDO (CAP 100) and PMU (CAP 100 and 10), on CAPPED: the 15 of
         the 69 stalled games PMU stalls on or comes back to only late, and the 5 it solves
         where UNDO stalls (50,000).

uc       UC, UNDO with the pace capped at 100 (CAPS[0]), on the 192 mixed games (5,000),
         the 14 hard (100,000) and 69 stalled (50,000), then the 18 fresh big games.
uc-big   UC on E11's six big games.
capsens  UNDO with tighter caps (10 and 3) on the seven sensitive games (50,000): whether
         signal:seed=554+mistake:30:1:257, which UC leaves 5.5 orders behind gainp, needs one.
caps     UNDO capped at 10 and at 30 on the 192 mixed games (5,000), the 14 hard (100,000)
         and the 69 stalled (50,000): the cap chosen by half A of the 192.
capbig   Looser caps (1,000, 10,000 and 1,000,000) on goofspiel:6:order=fixed, which UC
         loses by 6.5 orders, at 5,000, and on the four sensitive games the cap is meant for
         at 50,000.
hold     UNDO held once restarts stop (`/pacehold:F`, F 1 and 0.25): the pace taken back and
         held as /switch would switch, on the seven sensitive games and duel:seed=53 (50,000),
         then leduc:ranks=9+mistake:10:0.5 (50,000) and goofspiel:6:order=fixed (5,000),
         which a cap of 100 lost.
gap      gainp, UNDO and UNDO held at F 1 on duel:seed=51, duel:seed=24 and leduc:bets=2-2
         (50,000) with every restart check logged: where the restarts stop, and whether
         they come back.

    LAB=path/to/lab python experiments/e18.py big|sens|screen|small|pooled|pmu|pmu-big|cap|uc|uc-big|capsens|caps|capbig|hold|gap

Results go to results/e18-*.csv; runs already there are skipped.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5  # noqa: E402
import e12  # noqa: E402
import e14  # noqa: E402
import e15  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
T = e15.T
GAINP = f"pdcfr+/gainp:10:0.6{T}"
UNDO = f"pdcfr+/gainp:10:0.6/pace:0.1:undo{T}"
SENSITIVE = ["leduc:bets=2-2", "duel:seed=24", "signal:seed=554+mistake:30:1:257", "duel:seed=51", "duel:seed=27",
             "signal:seed=9", "leduc+noise:0.1:953+skew:2:122"]
NO_RESTARTS = ["pdcfr+/gainp:10:0.6", "pdcfr+/gainp:10:0.6/pace:0.1", "pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund"]
POOLED = [f"pdcfr+/gainp:10:0.6:pooled{T}", f"pdcfr+/gainp:10:0.6:mass:pooled{T}",
          f"pdcfr+/gainp:10:0.6:pooled/pace:0.1:undo{T}", f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}"]
PMU = f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo{T}"
CAPPED = ["duel:seed=10", "duel:seed=24", "duel:seed=35", "duel:seed=55", "duel:seed=56", "duel:seed=64", "duel:seed=68",
          "duel:seed=9", "duel:seed=27", "duel:seed=65", "duel:seed=932+reveal:0.7", "goofspiel:4:order=random:info=winners:payoff=points",
          "signal:seed=280+mistake:30:0.5:335+noise:0.03:555", "signal:seed=554+mistake:30:1:257", "liars-dice:sides=5:dice=1-1:wild=1",
          "leduc:bets=2-2", "signal:seed=9", "duel:seed=53", "leduc+noise:0.1:953+skew:2:122", "signal:seed=34"]
CAPS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100{T}", f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/pacecap:100{T}",
        f"pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/pacecap:10{T}"]
UC = CAPS[0]
HOLDS = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacehold:{f}{T}" for f in (1, 0.25)]
REFUNDS = [f"pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund:undo{T}", f"pdcfr+/gainp:10:0.6/pace:0.1:1:refund:undo{T}",
           f"pdcfr+/gainp:10:0.6/pace:0.1:0.4:refund{T}"]


def screen(rules, name="e18-mixed.csv"):
    games = sorted(e5.mixed_games().index)
    for chunk, done in e12.chunks(games):
        e12.lab(chunk, rules, 5000, RESULTS / name, e5.JOBS)
        print(f"  {done} of {len(games)} mixed games", flush=True)


def small(rules):
    import e11
    e12.lab(e12.HARD, rules, 100_000, RESULTS / "e18-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), rules, 50_000, RESULTS / "e18-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)


def small_to(rules, name):
    import e11
    e12.lab(e12.HARD, rules, 100_000, RESULTS / f"{name}-hard.csv", e5.JOBS)
    print("  hard games done", flush=True)
    e12.lab(e11.stuck_games(), rules, 50_000, RESULTS / f"{name}-long.csv", e5.JOBS)
    print("  stalled games done", flush=True)


def main():
    e5.LAB = os.environ["LAB"]
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "big":
        e12.big([UNDO], "e18-big")
    elif part == "screen":
        screen(REFUNDS + NO_RESTARTS)
    elif part == "small":
        small(REFUNDS)
    elif part == "pmu":
        small_to([PMU], "e18-pmu")
        e15.queued({**e14.FRESH, **e15.FRESH2}, [PMU], "e18-fresh")
    elif part == "pmu-big":
        e12.big([PMU], "e18-pmu-big")
    elif part == "cap":
        e12.lab(CAPPED, CAPS, 50_000, RESULTS / "e18-cap.csv", e5.JOBS, events=RESULTS / "e18-cap-events.csv")
    elif part == "uc":
        screen([UC], "e18-uc-mixed.csv")
        small_to([UC], "e18-uc")
        e15.queued({**e14.FRESH, **e15.FRESH2}, [UC], "e18-uc-fresh")
    elif part == "capsens":
        rules = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:{cap}{T}" for cap in (10, 3)]
        e12.lab(SENSITIVE, rules, 50_000, RESULTS / "e18-capsens.csv", e5.JOBS)
    elif part == "caps":
        rules = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:{cap}{T}" for cap in (10, 30)]
        screen(rules, "e18-caps-mixed.csv")
        small_to(rules, "e18-caps")
    elif part == "capbig":
        rules = [f"pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:{cap}{T}" for cap in (1000, 10_000, 1_000_000)]
        e12.lab(["goofspiel:6:order=fixed"], rules, 5000, RESULTS / "e18-capbig.csv", e5.JOBS, events=RESULTS / "e18-capbig-events.csv")
        print("  goofspiel done", flush=True)
        e12.lab(["leduc:bets=2-2", "duel:seed=24", "duel:seed=27", "signal:seed=554+mistake:30:1:257"], rules, 50_000,
                RESULTS / "e18-capbig-small.csv", e5.JOBS)
    elif part == "hold":
        e12.lab(SENSITIVE + ["duel:seed=53"], HOLDS, 50_000, RESULTS / "e18-hold.csv", e5.JOBS)
        print("  sensitive games done", flush=True)
        e15.queued({"leduc:ranks=9+mistake:10:0.5": (50_000, 0.45), "goofspiel:6:order=fixed": (5_000, 2.7)}, HOLDS, "e18-hold-big")
    elif part == "gap":
        e12.lab(["duel:seed=51", "duel:seed=24", "leduc:bets=2-2"], [GAINP, UNDO, HOLDS[0]], 50_000, RESULTS / "e18-gap.csv", e5.JOBS,
                events=RESULTS / "e18-gap-events.csv")
    elif part == "uc-big":
        e12.big([UC], "e18-uc-big")
    elif part == "pooled":
        e12.lab(SENSITIVE, POOLED, 50_000, RESULTS / "e18-sens.csv", e5.JOBS, events=RESULTS / "e18-sens-events.csv")
        print("  sensitive games done", flush=True)
        screen(POOLED, "e18-pooled.csv")
    elif part == "sens":
        e12.lab(SENSITIVE, REFUNDS, 50_000, RESULTS / "e18-sens.csv", e5.JOBS, events=RESULTS / "e18-sens-events.csv")
    else:
        sys.exit(__doc__)
    print("done")


if __name__ == "__main__":
    main()
