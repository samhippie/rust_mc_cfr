"""Added after the recount of side-2/F4.md: UC and quiet UC, one run each, on a copy of goofspiel:6:order=fixed (2,669,660 nodes).
    f4_quiet_big.py uc | q100     one run, through th_slot.py. The lab writes its rows at the end, so a stopped run leaves nothing. Hence the cap at 1,400 passes
    f4_quiet_big.py read          -> results/f4-quiet-big.md
The copy (payoffs times 1.0000000003) is new: UC's stored run on the game itself is known to be a bad draw, and topic 42 has run other copies"""
import csv
import subprocess
import sys

import f4_quiet as F

GAME, MOST, RANGE = "goofspiel:6:order=fixed+scale:1.0000000003", 1400, 2.0
MARKS = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
LOOKS = [10]
while LOOKS[-1] < MOST:                                                   # 10% apart to pass 300, then 5%
    LOOKS.append(min(MOST, int(LOOKS[-1] * (1.1 if LOOKS[-1] < 300 else 1.05)) + 1))


def run(arm):
    r = subprocess.run([F.LAB, "run", "--games", GAME, "--algos", F.ARMS[arm], "--est", "full", "--steps", str(MOST), "--at", ",".join(map(str, LOOKS)), "--points", "1",
                        "--stop", str(1e-10 * RANGE), "--jobs", "1", "--nc", "plain"], capture_output=True, text=True, creationflags=0x40)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:])
    (F.HOME / f"big-{arm}.csv").write_text(r.stdout, encoding="utf-8")
    print(arm, r.stdout.splitlines()[-1][-200:])


def read():
    E, say = {}, [f"# F4: `{GAME}`, one run each, at most {MOST} passes", "", "Clock: passes and checks. Error: the better of last strategy and average (or last restart point), as a share of the payoff range.", ""]
    for a in ("uc", "q100"):
        x = list(csv.DictReader(open(F.HOME / f"big-{a}.csv", encoding="utf-8")))
        E[a] = [(int(y["steps"]), min(float(y["nash_conv"]), float(y["nash_conv_last"])) / RANGE, float(y["seconds"])) for y in x]
    to = {a: [next((v[i][0] for i in range(len(v)) if all(e <= m for _, e, _ in v[i:])), None) for m in MARKS] for a, v in E.items()}
    say += ["| | " + " | ".join(f"{m:.0e}" for m in MARKS) + " | ended at | error there | seconds a pass |", "|" + "---|" * 10]
    say += [f"| {a} | " + " | ".join(str(t or "never") for t in to[a]) + f" | {E[a][-1][0]} | {E[a][-1][1]:.1e} | {E[a][-1][2] / E[a][-1][0]:.3f} |" for a in E]
    say.append("| ratio | " + " | ".join(f"{q / u:.2f}" if q and u else "" for q, u in zip(to["q100"], to["uc"])) + " | | | |")
    breaks = any(u and not q for q, u in zip(to["q100"], to["uc"])) or any(u and q and q > 1.5 * u for q, u in list(zip(to["q100"], to["uc"]))[3:5])
    say += ["", "**LINE:** quiet UC " + ("BREAKS there" if breaks else "doesn't break there"), "", "| pass, UC | error | pass, quiet UC | error |", "|---|---|---|---|"]
    n = max(map(len, E.values()))
    say += ["| " + " | ".join(f"{E[a][i][0]} | {E[a][i][1]:.1e}" if i < len(E[a]) else " | " for a in E) + " |" for i in range(n)]
    open("results/f4-quiet-big.md", "w", encoding="utf-8", newline="\n").write("\n".join(say) + "\n")
    print("\n".join(say))


if __name__ == "__main__":
    read() if sys.argv[1] == "read" else run(sys.argv[1])
