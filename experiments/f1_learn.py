"""Follow-up F1 to topic 55: the table learner on topic 55's ten games, in its settings a, b and c. One process does everything, one part after the other

    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe experiments/f1_learn.py test     the rate and the steps, the average, the scoring, a stored table run of topic 53. Prints no result
    ... f1_learn.py time     one part (first game, arm a), its core-seconds and the price of all 30
    ... f1_learn.py all      what is missing of the 30 parts and their scores, and the scores of topic 55's stored networks with the same code
    ... f1_learn.py again    two parts once more, and one through t55_learn.py's own `train`, compared bit for bit

Plan and amendments: research_topics_6/follow-ups.md in claude-scratch. Trainer: topic 55's pinned one (t55/bin) with `kind:table`, through t55_learn.py: one number for each move and one value for each
place, all from 0, rate 0.003333 falling in a straight line to a tenth, 49,880 games a pass, two rounds of 16 minibatches, a copy after every 100th pass, 1,000 passes, seeds 1 and 2 side by side.

HOME/parts/SEED-ARM.csv, .f64, .json as in topic 55 (`net`: the table itself, `avg`: the trainer's own average, its numbers averaged with 0.99 a pass from pass 200 on), written last, and
SEED-ARM-begun.csv, .f64, .json: the average as in topic 57 (`begun` in t57_pull.rs). It is worked out after the run from the policies of all passes, which are held in memory and not stored:
each pass's plan (how likely a player's own moves are to take each action), after pass 100 with weight 100, then 0.99 times itself plus the new plan; divided out place by place, uniform where it is 0.

SCORES (HOME/scores, and HOME/netscores for the networks), a row for who, seed and kept pass. As in t55_learn.py: as_is, exact, nofold, exact_now, rare, safe, safe_rare, rare_now, fold_rare, fold_common. New:
  exact_low, exact_high      as `exact`, but only at the rare places whose median is under 0.1 visits a pass, or 0.1 and more; rare_low says how many are under it
  now_low, now_high          mean fold at safe places with under 0.1 visits in this very pass, and with 0.1 and more; n_now_low, n_now_high how many
  late_low, late_high        the same with fixed groups: the geometric mean of this run's visits at passes 300, 400 ... 1,000 (as in checks/synthesis_recheck.py); n_late_low, n_late_high
  even_low, even_high        what uniform play folds in these fixed groups
Nothing is started that would run into 15:15 to 16:45.
"""

import atexit
import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ |= dict(T51_CORE="20", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import t55_learn as X                                                       # takes the trainer from t55/bin; sets idle priority, one thread, one logical processor
import torch

V, N, H, L = X.V, X.N, X.H, X.L
DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
T55, HOME = DATA / "t55", DATA / "f1"
SEEDS, PASSES, MOST = "1,2", 1000, 0.5 * 3600                              # core-seconds for the 30 parts
ARMS = {"a": "alpha:0.045,share:0.05", "b": "alpha:0.1,share:0.05", "c": "alpha:0.1"}
FIRST, PAST = 100, 0.99                                                     # of the average as in topic 57
CUT = 0.1
COLUMNS = X.COLUMNS + ",exact_low,exact_high,rare_low,now_low,now_high,n_now_low,n_now_high,late_low,late_high,n_late_low,n_late_high,even_low,even_high"
BEGUN = time.time()


def games():
    """The ten seeds, in the order of topic 55's table"""
    import csv
    s = [int(r["seed"]) for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "results/t55-games.csv")) if r["dropped"] == ""]
    assert len(s) == 10
    return s


def json_of(seed):
    return str(T55 / f"games/signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json")


def variant(arm):
    return f"{arm}=kind:table,{ARMS[arm]},games:{X.GAMES},avg:0.99,avg_from:200"


def wait_for_the_clock(seconds):
    """Ends the program if the next `seconds` touch 15:15 to 16:45 on the plan's day"""
    now, day = datetime.datetime.now(), datetime.date(2026, 12, 25)
    a, b = (datetime.datetime.combine(day, datetime.time(h, m)) for h, m in ((15, 15), (16, 45)))
    if now < b and now + datetime.timedelta(seconds=seconds) > a:
        sys.exit(f"{now:%H:%M}: nothing runs from 15:15 to 16:45")


# ---------------------------------------------------------------- the runs


def averages(game, policies, first=FIRST):
    """policies: pass -> places x actions, every pass from `first` on. Yields (pass, averaged policy)"""
    total = None
    for t in range(first, max(policies) + 1):
        plan = game.plan(policies[t])
        total = plan / (1 - PAST) if t == first else PAST * total + plan
        yield t, game.policy(total)


def write_policies(stem, game, path, index, data):
    V.write(stem + ".f64", torch.stack(data))
    with open(stem + ".json", "w") as f:
        json.dump(dict(game=H.name_of(path), infosets=game.NI, actions=game.A, index=index), f)


def train(stem, path, exact_path, seeds, passes, what):
    """t51_learn.train, which writes what topic 55's parts have, with the policies of all passes in between for the average"""
    usual = N.learn

    def learn(game, runs, passes, o, exact, mixed, keep, kept_avg):
        rows, last = usual(game, runs, passes, o, exact, mixed, keep, kept_avg, keep_at=range(1, passes + 1))
        assert len(keep) == passes
        index, data, lines = [], [], ["seed,t,begun"]
        for r, s in enumerate(runs):
            for t, p in averages(game, {t: x[r] for t, x in keep.items()}):
                if t % 7 == 0 or t % 100 == 0:
                    lines.append(f"{s},{t},{game.nash_conv(p):.17g}")
                if t in X.KEPT:
                    index.append(["begun", s, t]); data.append(p)
        write_policies(stem + "-begun", game, path, index, data)
        Path(stem + "-begun.csv").write_text("\n".join(lines) + "\n")
        for d in (keep, kept_avg):
            for t in [t for t in d if t not in X.KEPT]:
                del d[t]
        return rows, last

    N.learn = learn
    try:
        V.train(stem, path, exact_path, seeds, passes, what)
    finally:
        N.learn = usual


# ---------------------------------------------------------------- the scores


def score(out, path, exact_path, stem):
    game = L.Game(path)
    exact = V.read_exact(exact_path, H.name_of(path))[0][1000]
    d, safe = V.policies(stem), X.safe_places(game)
    if os.path.exists(stem + "-begun.json"):
        d |= V.policies(stem + "-begun")
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    mean = lambda p, m: f"{p[m, 0].mean().item():.17g}" if m.any() else ""  # noqa: E731
    put = lambda m, p: torch.where(m[:, None], exact, p)                    # noqa: E731
    with open(out + ".tmp", "w") as f:
        f.write(COLUMNS + "\n")
        for who in dict.fromkeys(w for w, _, _ in d):
            seeds, passes = (sorted({k[n] for k in d if k[0] == who}) for n in (1, 2))
            seen = {(s, t): V.visits(game, d[who, s, t], X.GAMES) for s in seeds for t in passes}
            rare = H.rare_places([{t: (None, seen[s, t]) for t in X.JUDGED} for s in seeds])
            low = torch.tensor([statistics.median(v) < CUT for v in torch.stack([seen[s, t] for s in seeds for t in X.JUDGED]).T.tolist()])
            assert not (low & ~rare).any()
            for s in seeds:
                late = torch.stack([seen[s, t].clamp_min(1e-9).log() for t in range(300, 1001, 100)]).mean(0).exp() < CUT
                for t in passes:
                    p, now = d[who, s, t], seen[s, t] < 1
                    levels = [game.nash_conv(x) for x in (p, put(rare, p), X.without_folds(p, safe & rare), put(now, p))]
                    more = [game.nash_conv(x) for x in (put(low, p), put(rare & ~low, p))]
                    less, fixed = seen[s, t] < CUT, (safe & late, safe & ~late)
                    f.write(f"{who},{s},{t}," + ",".join(f"{x:.17g}" for x in levels) + f",{int(rare.sum())},{int(safe.sum())},{int((safe & rare).sum())},{int(now.sum())},{mean(p, safe & rare)},{mean(p, safe & ~rare)},"
                            + ",".join(f"{x:.17g}" for x in more) + f",{int(low.sum())},{mean(p, safe & less)},{mean(p, safe & ~less)},{int((safe & less).sum())},{int((safe & ~less).sum())},"
                            + f"{mean(p, fixed[0])},{mean(p, fixed[1])},{int(fixed[0].sum())},{int(fixed[1].sum())},{mean(even, fixed[0])},{mean(even, fixed[1])}\n")
    os.replace(out + ".tmp", out)


# ---------------------------------------------------------------- what is to be done


def took():
    f = HOME / "took.json"
    return json.loads(f.read_text()) if f.exists() else {}


def part(seed, arm, folder="parts"):
    stem = HOME / folder / f"{seed}-{arm}"
    if not Path(f"{stem}.csv").exists():
        stem.parent.mkdir(parents=True, exist_ok=True)
        done = [v for k, v in took().items() if k.startswith("parts")]
        wait_for_the_clock(2 * max(done, default=60))
        begun = time.process_time()
        train(str(stem), json_of(seed), str(T55 / f"exact/{seed}.pt"), SEEDS, PASSES, variant(arm))
        (HOME / "took.json").write_text(json.dumps(took() | {f"{folder}/{seed}-{arm}": time.process_time() - begun}, indent=0))
        print(f"  {time.strftime('%H:%M:%S')} {folder}/{seed}-{arm}: {time.process_time() - begun:.0f} core-seconds", flush=True)
    return stem


def scored(seed, arm, stem, folder):
    out = HOME / folder / f"{seed}-{arm}.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        wait_for_the_clock(10)
        score(str(out), json_of(seed), str(T55 / f"exact/{seed}.pt"), str(stem))


def time_():
    part(games()[0], "a")
    x = took()[f"parts/{games()[0]}-a"]
    print(f"one part, both seeds: {x:.0f} core-seconds, so all 30 about {30 * x / 60:.0f} core-minutes; the limit is {MOST / 60:.0f}")


def all_():
    for seed in games():
        for arm in ARMS:
            if sum(v for k, v in took().items() if k.startswith("parts")) > MOST:
                sys.exit("STOP: the parts have used up their half core-hour")
            scored(seed, arm, part(seed, arm), "scores")
    print(f"{len(list((HOME / 'scores').glob('*.csv')))} parts trained and scored")
    for seed in games():
        for arm in ARMS:
            scored(seed, arm, T55 / f"parts/{seed}-{arm}", "netscores")
    print(f"{len(list((HOME / 'netscores').glob('*.csv')))} parts of topic 55 scored")


def same(new, old, passes=None):
    """Readings without the last column (the time), and the kept policies, bit for bit. passes: only these, where the old part kept fewer"""
    a, b = ([x.rsplit(",", 1)[0] if "seconds" in lines[0] else x for x in lines] for lines in (Path(f"{f}.csv").read_text().splitlines() for f in (new, old)))
    p, q = V.policies(str(new)), V.policies(str(old))
    p = {k: x for k, x in p.items() if passes is None or k[2] in passes}
    ok = a == b and list(p) == list(q) and all(torch.equal(p[k], q[k]) for k in q)
    print(f"  {'ok  ' if ok else 'FAIL'} {Path(new).name} against {Path(old).parent.parent.name}/{Path(old).parent.name}: {len(a) - 1} readings and {len(q)} policies ({sum(x.numel() for x in q.values()):,} numbers), bit for bit")
    return ok


def again():
    ok = []
    for seed, arm in ((games()[4], "a"), (games()[7], "b")):
        new = part(seed, arm, "again")
        ok += [same(f"{new}{x}", HOME / f"parts/{seed}-{arm}{x}") for x in ("", "-begun")]
    seed, arm = games()[8], "c"
    stem = HOME / f"again/{seed}-{arm}-plain"
    if not Path(f"{stem}.csv").exists():                                    # topic 55's own command: no policies of other passes, no second average
        wait_for_the_clock(120)
        X.train(str(stem), json_of(seed), str(T55 / f"exact/{seed}.pt"), SEEDS, PASSES, variant(arm))
    ok.append(same(stem, HOME / f"parts/{seed}-{arm}"))
    sys.exit(not all(ok))


# ---------------------------------------------------------------- tests


def test():
    results = []

    def say(name, ok, text):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)

    # the settings, then the optimizer from outside: every gradient and every state of the table is written down, and Adam done again with the planned rates
    seed = games()[0]
    for arm in ARMS:
        o = N.options(variant(arm))[1]
        want = N.DEFAULTS | dict(kind="table", rate=0.003333, end=0.1, games=49_880, avg=0.99, avg_from=200, alpha=dict(a=.045, b=.1, c=.1)[arm], share=dict(a=.05, b=.05, c=0.0)[arm])
        want |= dict(alpha_end=want["alpha"], share_end=want["share"])
        say(f"settings of {arm}", o == want, f"rate {o['rate']}, end {o['end']}, pull {o['alpha']}, share {o['share']}, copy every {o['every']}, clip {o['clip']}, norm {o['norm']}, {o['games']} games, {o['ref']}, noise {o['noise']}")
    game, passes, states, slopes = L.Game(json_of(seed)), 12, [], []
    policies, mixed = V.read_exact(str(T55 / f"exact/{seed}.pt"), H.name_of(json_of(seed)))
    loss_of, grad = L.loss_of, torch.autograd.grad

    def watched_loss(game, model, *rest):
        states.append([x.detach().clone().double() for x in model()])
        return loss_of(game, model, *rest)

    def watched_grad(*a, **k):
        g = grad(*a, **k)
        slopes.append([x.detach().clone().double() for x in g])
        return g

    end = {}
    L.loss_of, torch.autograd.grad = watched_loss, watched_grad
    try:
        N.learn(game, [1, 2], passes, N.options(variant("a"))[1], policies, mixed, end=end)
    finally:
        L.loss_of, torch.autograd.grad = loss_of, grad
    states.append([x.double() for x in end["weights"]])
    m, v = ([torch.zeros_like(x) for x in states[0]] for _ in "mv")
    worst, found = 0.0, []
    for k, g in enumerate(slopes, 1):
        size = sum((x.flatten(1) ** 2).sum(1) for x in g).sqrt()
        t, ups, moves = (k - 1) // 32 + 1, [], []
        for i, x in enumerate(g):
            x = x * (1 / (size + 1e-6)).clamp_max(1).view(-1, *[1] * (x.dim() - 1))
            m[i], v[i] = 0.9 * m[i] + 0.1 * x, 0.999 * v[i] + 0.001 * x * x
            ups.append(m[i] / (1 - 0.9 ** k) / ((v[i] / (1 - 0.999 ** k)).sqrt() + 1e-8))
            moves.append(states[k - 1][i] - states[k][i])
        planned = 0.003333 * (1 - 0.9 * (t - 1) / (passes - 1))
        u, w = (torch.cat([y.flatten() for y in z]) for z in (ups, moves))
        found.append(((u * w).sum() / (u * u).sum()).item())                # the rate that explains the step best
        worst = max(worst, (w - planned * u).norm().item() / w.norm().item())
    say("the start", not any(x.any() for x in states[0]), "all numbers of the table are 0")
    say("the steps", len(slopes) == 32 * passes, f"{len(slopes)} in {passes} passes, 32 a pass, as the networks'")
    say("the rate", worst < 1e-3 and abs(found[0] / 0.003333 - 1) < 1e-4 and abs(found[-1] / 0.0003333 - 1) < 1e-3, f"read off the steps: {found[0]:.7f} in pass 1, {found[32 * 5]:.7f} in pass 6, {found[-1]:.8f} in pass {passes}; "
        f"Adam done again with the planned rates explains every step to {worst:.0e} of its size")

    # the average, place by place with each pass's weight written out
    draw = torch.Generator().manual_seed(3)
    made = {}
    for t in range(4, 12):
        x = torch.where(game.legal, torch.rand(game.NI, game.A, dtype=torch.float64, generator=draw) ** 3, 0.0)
        made[t] = x / x.sum(1, keepdim=True)
    before = game.before.tolist()
    off = 0.0
    for t, p in averages(game, made, first=4):
        weights = {u: 100 * 0.99 ** (t - 4) if u == 4 else 0.99 ** (t - u) for u in range(4, t + 1)}
        lists = {u: made[u].tolist() for u in weights}
        for i in range(0, game.NI, 7):
            sums = [0.0] * game.A
            for u, w in weights.items():
                j = before[i]
                while j < game.NI * game.A:
                    w *= lists[u][j // game.A][j % game.A]
                    j = before[j // game.A]
                for a in range(game.A):
                    sums[a] += w * lists[u][i][a]
            off = max(off, *(abs(sums[a] / sum(sums) - p[i, a].item()) for a in range(game.A)))
    first = next(averages(game, made, first=4))
    say("the average", off < 1e-12 and first[0] == 4 and (first[1] - made[4]).abs().max() < 1e-12, f"as its weights written out place by place, off by at most {off:.0e}; it begins as the policy itself")

    # the scores, against topic 55's stored ones
    out = HOME / "check"
    out.mkdir(parents=True, exist_ok=True)
    s = games()[3]
    score(str(out / "score.csv"), json_of(s), str(T55 / f"exact/{s}.pt"), str(T55 / f"parts/{s}-a"))
    n = len(X.COLUMNS.split(","))
    a, b = ([",".join(x.split(",")[:n]) for x in Path(f).read_text().splitlines()] for f in (out / "score.csv", T55 / f"scores/{s}-a.csv"))
    say("the scores", a == b, f"{len(a) - 1} rows of a stored network of topic 55 as in its own file, letter by letter")

    # a stored table run of topic 53 with topic 55's pinned trainer
    name, old = "signal_seed_1136", DATA / "t53/parts/signal_seed_1136-table"
    text = json.load(open(f"{old}.json"))["variant"]
    if not (out / f"{name}-table.csv").exists():
        wait_for_the_clock(120)
        V.train(str(out / f"{name}-table"), str(DATA / f"t53/games/{name}.json"), str(DATA / f"t53/exact/{name}.pt"), SEEDS, PASSES, text)
    say("topic 53's table", same(out / f"{name}-table", old), f"`{text}`")
    print(f"{sum(results)} of {len(results)} hold")
    sys.exit(not all(results))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what not in ("test", "time", "all", "again"):
        sys.exit(__doc__)
    (HOME / "cpu").mkdir(parents=True, exist_ok=True)
    mine = HOME / "cpu" / f"{int(BEGUN)}-{what}.json"
    atexit.register(lambda: mine.write_text(json.dumps(dict(what=what, wall=time.time() - BEGUN, cpu=time.process_time()))))
    wait_for_the_clock(60)
    dict(test=test, time=time_, all=all_, again=again)[what]()
