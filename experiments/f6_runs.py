"""Follow-up F6: the runs            (C:/Users/Sam/.venvs/cfr-lab)

    python experiments/f6_runs.py tests        f6_tests.py
    python experiments/f6_runs.py go           notes the coordinator's word; nothing below runs without it
    python experiments/f6_runs.py rates        the common scale at the rates on 68386 until the choice is made -> HOME/rate.json, and what each rate gave
    python experiments/f6_runs.py games        the common scale at that rate on the five fresh games. Prints times only; then f6_verdict.py verdict
    python experiments/f6_runs.py control      the plain scale at that rate on the same games; refuses unless the verdict said `holds`
    python experiments/f6_runs.py again        the first fresh game once more, bit for bit
    python experiments/f6_runs.py status       what is there, what both follow-ups spent, and the forecast

A part is HOME/parts/SEED-KIND-RATE.csv (written last), .f64, .json, .pt, then HOME/scores/SEED-KIND-RATE.csv. What is there isn't made again. One process at a time under lock20 (t69_runs.python), and the scores are counted in this process.
"""

import json
import os
import sys
import time

sys.dont_write_bytecode = True
import f6_core as F
import t69_runs as R

K, C = F.K, F.C
TABLE, SCORE = 34, 2                                                       # core-seconds: topic 69's tables took 32.5 to 33.6


def part(seed, arm, folder=None):
    folder = folder or F.PARTS
    name, stem = f"{seed}-{arm}", K.stem(seed, arm, folder)
    if not K.there(seed, arm, folder):
        stem.parent.mkdir(parents=True, exist_ok=True)
        R.frozen()
        script = R.EXPERIMENTS / "f6_learn.py" if F.VALUES else K.BIN / "t69_learn.py"
        cpu = R.python(C.TORCH, script, stem, K.json_of(seed), K.SEEDS, K.PASSES, K.variant(arm), 0, seconds=TABLE, what=name)[1]
        print(f"{time.strftime('%H:%M:%S')} {name}: {cpu:.0f} core-seconds", flush=True)
    if folder is F.PARTS and not (F.SCORES / f"{name}.csv").exists():
        import t69_score as S
        F.SCORES.mkdir(parents=True, exist_ok=True)
        with K.turn(SCORE):
            S.part(F.SCORES / name, K.json_of(seed), stem, seed, arm)
        R.METER.write()


def ready():
    for n in ("go", "tests", "verdict-test", "recount-test"):
        if not K.said(n):
            raise SystemExit(f"`{n}` hasn't been said")
    if (x := sum(forecast())) > F.AIM:
        raise SystemExit(f"STOP: the forecast is {x / 3600:.3f} core-hours, above {F.AIM / 3600:g}. The coordinator decides")


def rates():
    import f6_verdict as W
    import pandas as pd
    ready()
    found = {}
    while True:
        more, rate = W.choose(found)
        if rate:
            break
        for r in more:
            part(K.OLD, f"common-{r}")
        d = pd.concat([pd.read_csv(F.SCORES / f"{K.OLD}-common-{r}.csv") for r in F.RATES if K.there(K.OLD, f"common-{r}", F.PARTS)])
        found = {r: x["open"] for r, x in W.rates(d).items()}
    found, _, note = W.of_rates(d)
    (F.HOME / "rate.json").write_text(json.dumps(dict(rate=rate, found=found, note=note, at=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    for r in [r for r in F.RATES if r in found]:
        print(f"  rate {r:>10}: open {found[r]['open']:.4f}, whole {found[r]['err']:.4f}, hidden {found[r]['hidden']:.4f}, moves under 0.1% {found[r]['gone']:.1f}")
    print(f"chosen by the open error: {rate}. {note}")


def games(kind="common"):
    ready()
    rate = F.chosen()
    assert rate, "`rates` comes first"
    for s in K.fresh():
        part(s, f"{kind}-{rate}")


def control():
    if not K.said("control"):
        raise SystemExit("the verdict hasn't asked for a control")
    games("each")


def again():
    s, arm = K.fresh()[0], f"common-{F.chosen()}"
    part(s, arm, F.AGAIN)
    a, b = (str(K.stem(s, arm, f)) for f in (F.PARTS, F.AGAIN))
    same = [open(a + e, "rb").read() == open(b + e, "rb").read() for e in (".f64", ".csv", ".json")]
    print(f"{'ok  ' if all(same) else 'FAIL'} {s}-{arm} once more: {os.path.getsize(a + '.f64') // 8:,} probabilities, readings and index {'the same bit for bit' if all(same) else f'NOT the same {same}'}")


def tests():
    text, cpu, code = R.python(C.TORCH, R.EXPERIMENTS / "f6_tests.py", seconds=30, what="tests", may_fail=True)
    print(f"{text}   [{cpu:.0f} core-seconds]")
    K.say("tests", code == 0)


def go():
    K.say("go", True)
    print("noted: the runs may begin")


def forecast():
    """(spent by both, F6 still to come without a control, F7 still to come)"""
    rate, left = F.chosen(), 0
    left += 0 if rate else sum(not K.there(K.OLD, f"common-{r}", F.PARTS) for r in F.FIRST) * (TABLE + SCORE)
    left += sum(not K.there(s, f"common-{rate}", F.PARTS) for s in K.fresh()) * (TABLE + SCORE)
    left += 0 if K.there(K.fresh()[0], f"common-{rate}", F.AGAIN) else TABLE
    left += 0 if F.VERDICTS.exists() else 25                                # verdict and second count
    f = F.F7 / "ms.json"
    ms = json.loads(f.read_text())["net"] if f.exists() else 80.0
    parts = sum(not (F.F7 / x).exists() for x in ("parts/net-A-alike.csv", "parts/net-A-low.csv", "again/net-A-low.csv"))
    return F.spent(), left, parts * ms + (0 if (C.RESULTS / "f7-verdicts.json").exists() else 20)


def status():
    x, more, control_ = forecast(), 2 * (TABLE + SCORE), 5 * (TABLE + SCORE)
    print(f"{len(list(F.PARTS.glob('*.csv')))} parts of F6, rate {F.chosen()}. Core-seconds: spent {x[0]:.0f}, F6 to come {x[1]:.0f}, F7 to come {x[2]:.0f}: {sum(x):.0f} = {sum(x) / 3600:.3f} core-hours; with two more rates {(sum(x) + more) / 3600:.3f}, with the control {(sum(x) + control_) / 3600:.3f}, "
          f"with both {(sum(x) + more + control_) / 3600:.3f} (forecast at most {F.AIM / 3600:g}, stop {F.MOST / 3600:g})")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    stages = dict(tests=tests, go=go, rates=rates, games=games, control=control, again=again, status=status)
    if what not in stages:
        sys.exit(__doc__)
    C.settle()
    F.HOME.mkdir(exist_ok=True)
    R.METER = K.Meter(f"runs {what}")
    stages[what]()
    R.METER.write()
    print(f"{R.METER.seconds():.0f} core-seconds now, {F.spent():.0f} for both follow-ups so far")
