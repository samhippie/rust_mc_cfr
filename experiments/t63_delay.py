"""Topic 63, A1: what /delay:N counts in a sampled run, on short runs of duel:seed=39

    python experiments/t63_delay.py

Read in the source: iteration = traversals / (2 x batch) + 1, and iteration t weighs max(t - N, 0). So with N = the last iteration nothing is in the average and it
stays uniform, and with N one less the last iteration alone is in it.
"""

import t63_lib as T

GAME, LAST, PER = "duel:seed=39", 10**6, 2000


def main():
    for est, way in ((T.OS, "one path"), (T.ES, "every move")):
        at = lambda n: T.run(GAME, est, 1, first=LAST, last=LAST, rule=T.RULE + (f"/delay:{n}" if n else ""), folder="delay")[-1]  # noqa: E731
        plain, never = at(0), at(10**9)
        t = (int(plain["steps"]) - 1) // (PER) + 1
        print(f"{way}: {plain['touches']} nodes, {plain['steps']} traversals, last iteration {t} if an iteration is {PER:,} traversals")
        for n in (0, t // 2, t - 1, t, t + 1, 10**9):
            r = at(n)
            print(f"  delay {n:>10}: NashConv {r['nash_conv']}, nodes {r['touches']}{'   = uniform play' if r['nash_conv'] == never['nash_conv'] else ''}")
        assert at(t)["nash_conv"] == never["nash_conv"] != at(t - 1)["nash_conv"]


if __name__ == "__main__":
    T.settle()
    with T.lock():
        main()
