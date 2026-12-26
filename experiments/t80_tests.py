"""Topic 80: tests of t80_core.py and t80_learn.py before use. Under the lab's lock; a part takes 1 to 40 seconds.

    python t80_tests.py exact PART ...      (C:/Users/Sam/.venvs/cfr-lab)       parts: game, plan, worths, mirror, stored, gain, rest, files
    python t80_tests.py learn PART ...      (C:/Users/Sam/.venvs/t29-torch)     parts: seen, play, rows, gradient, schedule, gauge, branches, again

The reader's lines are tested by `t80_read.py test`. `files` reads what `again` has left in the scratch folder: the trainer's scores against the reader's library.
`exact` compares with code that isn't this topic's: the plan's a80_game.py, the coordinator's t80_own.py, and the two scripts in claude-scratch that define the look-ahead readings, run on a joined file.
"""
import collections, contextlib, importlib, io, itertools, json, math, os, re, sys, time
sys.dont_write_bytecode = True
import t80_machine
import t80_core as G

PLAN = "C:/Users/Sam/repos/claude-scratch/research_topics_11/"
SCRATCH = os.environ.get("T80_SCRATCH", "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t80") + "/tests/"
RESULTS = []


def say(name, ok, text):
    RESULTS.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def far(a, b):
    return float(abs(a - b).max())


def joined(M, inputs):
    """Draws as one game in the form of the lab's older trainers: chance deals one of them, then every history is a place of its own. 322 places and 576 ends for each draw. `state`: each place's draw, seat, state;
    `past`: what its player has won before"""
    who, legal, before, own, value, state, past, at = [], [], [], [], [], [], [], {}

    def place(d, p, s, hist, b, won):
        key = d, p, hist
        if key not in at:
            at[key] = len(who)
            who.append(p); legal.append(list(G.LEFT[s][p])); before.append(b); state.append((d, p, s)); past.append(won * (1 - 2 * p))
        return at[key]
    ends = {}
    for d, m in enumerate(M):
        def go(s, hist, last, mine, won):
            if s == G.STATES:
                own.append([list(mine[0]), list(mine[1])]); value.append(won); ends[d, hist] = len(value) - 1
                return
            i, j = (place(d, p, s, hist, last[p], won) for p in (0, 1))
            for a, b in itertools.product(*G.LEFT[s]):
                x = i * 4 + a, j * 4 + b
                go(G.NEXT[s][a][b], hist + ((a, b),), x, (mine[0] + (x[0],), mine[1] + (x[1],)), won + m[a][b] / 3)
        go(0, (), (-1, -1), ((), ()), 0.0)
    n = len(value)
    g = dict(game="four against four", actions=4, player=who, legal=legal, before=before, own=own, value=value, chance=[1 / len(M)] * n, inputs=[inputs(M[d], p, s) for d, p, s in state])
    return g, state, past, ends


def seen_by(m, p, s):
    """The 24 inputs, written from the plan's words"""
    table = [m[i][j] if p == 0 else -m[j][i] for i in range(4) for j in range(4)]
    return table + [float(k in G.LEFT[s][p]) for k in range(4)] + [float(k in G.LEFT[s][1 - p]) for k in range(4)]


# ---------------------------------------------------------------- with numpy


def outside(name, *args):
    """A script of the plan, imported with its command line set"""
    kept, sys.argv = sys.argv, [name, *args]
    sys.path[:0] = [PLAN + "candidates/a-scripts", PLAN + "checks"]
    try:
        return importlib.import_module(name)
    finally:
        sys.argv = kept
        del sys.path[:2]


def rough(np, n, seed, scale=3.0):
    """Made-up policies with many rare moves"""
    there = np.array(G.SIDES) > 0
    z = np.where(there, scale * np.random.default_rng(seed).standard_normal((n, 2, G.STATES, 4)), -np.inf)
    z = np.exp(z - z.max(3, keepdims=True))
    return z / z.sum(3, keepdims=True)


def theirs(np, P):
    """A policy in a80_game's form: by who is left, only the fighters who are there"""
    return {G.LEFT[s]: tuple(P[:, p, s][:, list(G.LEFT[s][p])] for p in (0, 1)) for s in range(G.STATES)}


def exact_game(np):
    M = np.array(G.draws(3, "a test's own"))
    g, state, _, _ = joined(M.tolist(), seen_by)
    say("the game", len(set(G.LEFT)) == G.STATES == 53 and len(state) == 3 * 322 and len(g["value"]) == 3 * 576 and len(set(state)) == 3 * 106, "53 states, 106 places; with histories 322 places and 576 ends for each draw")
    say("draws", G.draws(3, "test") == G.draws(256, "test")[:3] and len({x for m in G.scored() for r in m for x in r}) == 296 * 16 and max(abs(x) for m in G.scored() for r in m for x in r) < 1, "the same every time, all 296 different, within -1 to 1")
    P, w = rough(np, 3, 1), np.zeros(3)
    r = np.zeros((3, G.STATES))
    for v, own in zip(g["value"], g["own"]):                               # every end by itself
        d, chance = state[own[0][0] // 4][0], 1.0
        for x in own[0] + own[1]:
            chance *= P[*state[x // 4], x % 4]
        w[d] += chance * v
        for x in own[0]:
            r[d, state[x // 4][2]] += chance
    say("value and visits, end by end", far(G.value(M, P, P), w) < 1e-14 and far(G.visits(P), r) < 1e-14, f"off by {far(G.value(M, P, P), w):.0e} and {far(G.visits(P), r):.0e}")


def exact_plan(np):
    """The plan's own script, and the coordinator's solver"""
    A, O = outside("a80_game", "1", "1"), importlib.import_module("t80_own")
    M = np.random.default_rng(1).uniform(-1, 1, (128, 4, 4))
    E = G.even(M)
    a = G.Ahead(M, E, 0.08)
    e, w = G.error(M, E).mean(), a.wins(a.go).mean()
    say("a80_game.py 128 1, even play", f"{e:.3f}" == "0.277" and f"{w:.4f}" == "0.0596", f"error {e:.4f}, the look-ahead wins {w:.4f}")
    n = 40
    M, worst = M[:n], collections.defaultdict(float)
    for scale in (1.0, 3.0):
        P = rough(np, n, 2, scale)
        Q = theirs(np, P)
        V, K = A.values(M, Q)
        e, vis, ovis = G.error(M, P), G.visits(P), O.visits(*[{s: Q[s][p] for s in Q} for p in (0, 1)])
        worst["error"] = max(worst["error"], far(e, A.error(M, Q)))
        worst["error, t80_own"] = max(worst["error, t80_own"], far(e, O.error(M, *[{s: Q[s][p] for s in Q} for p in (0, 1)])))
        worst["visits, t80_own"] = max(worst["visits, t80_own"], max(far(vis[:, s], ovis[G.LEFT[s]]) for s in range(G.STATES)))
        for bar in G.BARS:
            x = G.Ahead(M, P, bar)
            (D, jumps), (S, _) = A.jump(Q, K, bar), A.jump(Q, K, bar, 1e-3)
            worst["share of jumps"] = max(worst["share of jumps"], abs(x.share(x.go).mean() - jumps))
            worst["win"] = max(worst["win"], far(x.wins(x.go), A.win(M, D, Q)))
            worst["win by sunk moves"] = max(worst["win by sunk moves"], far(x.wins(x.sunk), A.win(M, S, Q)))
            worst["error of the look-ahead"] = max(worst["error of the look-ahead"], far(G.error(M, x.player(x.go)), A.error(M, D)))
            for k in range(3):
                one = {s: D[s] if len(s[0]) == 4 - k else Q[s] for s in Q}
                worst["win of one round's jumps"] = max(worst["win of one round's jumps"], far(x.wins(x.round(k)), A.win(M, one, Q)))
            assert x.wins(x.sunk).mean() > 1e-3 or scale < 2
    for k, v in worst.items():
        say(f"{k}, against the plan's script" if "own" not in k else k, v < 1e-12, f"off by at most {v:.0e} on {n} draws, two rough policies{', both bars' if 'error' not in k or 'look' in k else ''}")


def exact_worths(np):
    """A value is linear in the chances at one place, so a finite difference is the reach times the worth"""
    M, P = np.array(G.draws(2, "a test's own")), rough(np, 2, 3, 1.0)
    W, vis, worst, n = G.sweep(M, P)[1], G.visits(P), 0.0, 0
    v = G.value(M, P, P)
    for p, s in itertools.product((0, 1), range(G.STATES)):
        for k in G.LEFT[s][p]:
            Q = P.copy()
            Q[:, p, s, k] += 1e-3
            worst, n = max(worst, far((G.value(M, Q, Q) - v) * (1 - 2 * p) / 1e-3, vis[:, s] * W[:, p, s, k])), n + 1
    say("worths against finite differences", worst < 1e-11 and n == 2 * (4 + 16 * 3 + 36 * 2), f"all {n} moves of the 106 places, off by at most {worst:.0e}")
    say("a best answer is one", all((g >= (1 - 2 * p) * v - 1e-15).all() for p, g in enumerate(G.gains(M, P))), "it never gets less than the play itself")


def turned(X, M, P):
    """The game with the seats exchanged"""
    other = [G.LEFT.index((b, a)) for a, b in G.LEFT]
    return -M.swapaxes(1, 2), X.stack([P[:, 1][:, other], P[:, 0][:, other]], 1), other


def exact_mirror(np):
    M, P = np.array(G.draws(20, "a test's own")), rough(np, 20, 4)
    N, Q, other = turned(np, M, P)
    say("the mirrored game", far(G.value(N, Q, Q), -G.value(M, P, P)) < 1e-15 and far(G.error(N, Q), G.error(M, P)) < 1e-15 and all(far(a[b > -9], b[b > -9]) < 1e-15 for a, b in [(G.sweep(N, Q)[1][:, 0][:, other], G.sweep(M, P)[1][:, 1])]), "the value changes its sign, the error stays, seat 1's worths there are seat 2's here")


def exact_stored(np):
    """The two scripts that define the look-ahead readings, on four draws joined in one file and made-up runs of eight readings and an averaged play that have nothing to do with each other"""
    import tempfile
    import t80_read as R
    L = outside("lookahead_exploitable")
    M = np.array(G.draws(4, "a test's own"))
    g, state, _, _ = joined(M.tolist(), seen_by)
    at, off, wrong, seen = tuple(np.array(state).T), 0.0, 0.0, []
    text = open(PLAN + "checks/sunk_recount.py", encoding="utf-8").read()
    for old, new in (("s.v = v * 2 / (v.max() - v.min())", "s.v = v"), ("in jobs(sys.argv[1]):", "in [FILES]:"), ("sys.argv[1]", "'made up'")):      # it scales payoffs to a range of 2; here they are what they are
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as folder:
        f = folder + "/four.json"
        json.dump(g, open(f, "w"))
        run = L.Game(f)
        run.v = np.array(g["value"])
        assert run.order and not run.turns
        for k in range(8):
            P, final = [rough(np, 4, 100 * k + t, 3 + k % 3) for t in range(8)], rough(np, 4, 100 * k + 50, 3 + k % 3)
            q, x = final[at], G.Ahead(M, final, 0.08)
            D, lead = run.jump(q, run.worth(q, q, q, q))
            off = max(off, abs(run.best(q) - G.error(M, final).mean() / 2), abs(run.best(D) - G.error(M, x.player(x.go)).mean() / 2), abs(run.win(D, q) - x.wins(x.go).mean()), far(np.where(np.isfinite(lead), lead, 0), np.where(np.isfinite(x.lead), x.lead, 0)[at]))
            np.stack([y[at] for y in [*P, final]]).tofile(folder + "/run.f64")
            json.dump(dict(index=[["last", 1, 100 * t] for t in range(1, 9)] + [["avg", 1, 800]]), open(folder + "/run.json", "w"))
            d = dict(FILES=(f, folder + "/run"))
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(text, "sunk_recount", "exec"), d)
            m, w, p, l = R.look(M, final, P, 0.08), d["w"], d["p"], d["l"]
            led = l > .04
            first = np.where(led.any(1), led.argmax(1), -1)
            chance = np.array([p[j, i] if i >= 0 else np.nan for j, i in enumerate(first)])
            want = dict(win=d["R"][0, 0], sunk=d["R"][0, 1], poor=(w * (chance < 1e-3)).sum(), led_first=(w * (first == 0)).sum(), never=(w * (first < 0)).sum())
            wrong = max(wrong, max(abs(m[k] - v) for k, v in want.items()))
            seen.append(want)
    say("lookahead_exploitable.py on a joined file", off < 1e-14, f"eight made-up runs: a perfect answer's win from the network and from the look-ahead, the look-ahead's win, every lead off by at most {off:.0e}")
    spans = {k: (min(x[k] for x in seen), max(x[k] for x in seen)) for k in seen[0]}
    say("sunk_recount.py on the same runs", wrong < 1e-12 and spans["poor"][1] - spans["poor"][0] > 0.05 and spans["led_first"][1] - spans["led_first"][0] > 0.2, ", ".join(f"{k} {a:.3f} to {b:.3f}" for k, (a, b) in spans.items()) + f"; the reader's off by at most {wrong:.0e}")


def exact_gain(np):
    A = outside("a80_game", "1", "1")
    M, old, new = np.array(G.draws(30, "a test's own")), rough(np, 30, 5, 1.0), rough(np, 30, 6, 1.0)
    Q, N = theirs(np, old), theirs(np, new)
    V, K = A.values(M, Q)
    r, want = A.visits(Q), 0
    for s in Q:
        for p in (0, 1):
            adv = K[s][p] - (K[s][p] * Q[s][p]).sum(1, keepdims=True)
            want = want + r[s] * (Q[s][p] * (N[s][p] / Q[s][p] - 1) * adv).sum(1) / 6
    e = G.exact_gain(M, old, new)
    say("the gain without luck", far(e, want) < 1e-14 and abs(e.mean()) > 1e-4, f"off by {far(e, want):.0e} from (new / old - 1) x advantage written out with the plan's script")


def exact_rest(np):
    """The floor at rest, against the two other solvers given enough rounds"""
    A, O = outside("a80_game", "1", "1"), importlib.import_module("t80_own")
    M = np.array(G.draws(3, "a test's own"))
    P = G.rest(M, 0.05, copies=2)
    H = A.held(M, 0.05, 2, 700)
    say("at rest, pull 0.05, share 5%, two copies", max(far(P[1][:, p, s][:, list(G.LEFT[s][p])], H[G.LEFT[s]][p]) for s in range(G.STATES) for p in (0, 1)) < 1e-6, "every chance as a80_game.held's after 700 rounds")
    P, one, two = G.rest(M, 0.05, 0.0, 2), O.solved(M, 0.05, 1, 700), O.solved(M, 0.05, 2, 700)
    off = lambda mine, z, some: max(far(mine[:, p, s][:, list(G.LEFT[s][p])], z[p][G.LEFT[s]]) for s in some for p in (0, 1))      # noqa: E731
    say("the same without the share", max(off(P[0], one, range(53)), off(P[1], two, range(17, 53))) < 1e-6, "one copy as t80_own.solved's after 700 rounds, and round 3 after two. (Before that the two differ by design: there each state goes "
        "through all its copies before an earlier one begins; here, as in the trainer, all rounds are copied at the same time)")
    P, flat = G.rest(M, 0.0045), G.even(M)
    copy, W = 0.95 * P[6] + 0.05 * flat, G.sweep(M, P[7])[1]
    there = np.array(G.SIDES) > 0
    z = np.where(there, np.log(np.where(there, copy, 1)) + np.where(there, W, 0) / 0.0045, -np.inf)
    z = np.exp(z - z.max(3, keepdims=True))
    z /= z.sum(3, keepdims=True)
    say("at rest, the smallest pull, eighth copy", far(z, P[7]) < 1e-5, f"every play is its copy times exp(worth / pull), off by at most {far(z, P[7]):.0e}")


def exact_files(np):
    """What the trainer wrote, read by the reader"""
    import t80_read as R
    for arm, seed in (("new", 7), ("four", 7), ("table", 7)):
        r = R.Run(SCRATCH + f"{arm}-0.01-{seed}")
        n, worst = 0, 0.0
        for (part, t, who), P in r.policies.items():
            e = G.error(r.M, P)
            for k, (a, b) in r.sets.items():
                worst, n = max(worst, abs(e[a:b].mean() - r.error[part, t, who, k])), n + 1
        own = r.sets.get("own")
        good = own is None or np.array_equal(r.M[own[0]:own[1]], np.array(G.draws(4, "four", seed)))
        say(f"files of {arm}", worst < 1e-6 and n >= 5 and good and all(far(P.sum(3), np.ones((len(r.M), 2, 53))) < 1e-6 for P in r.policies.values()), f"{n} scores of the trainer's as from its stored policies, off by at most {worst:.0e}; parts {sorted({k[0] for k in r.policies})}")


# ---------------------------------------------------------------- with PyTorch


def weights(R, l, seed=1, more=0.0):
    """Weights a little off the start, so that play depends on the place"""
    w = l.net.start(seed)
    return w + more * R.torch.randn(len(w), generator=R.T.stream("rough", seed)).to(w)


def learn_seen(R):
    torch = R.torch
    M = G.draws(5, "a test's own")
    x = R.inputs(torch.tensor(M, dtype=torch.float64))
    say("what the network sees", all(x[d, p, s].tolist() == seen_by(M[d], p, s) for d in range(5) for p in (0, 1) for s in range(53)), "the 24 inputs of all 106 places, written out from the plan's words")
    l = R.Learner("new", 0.01, 1, double=1)
    w, X = weights(R, l, more=0.3), torch.tensor(M, dtype=torch.float64)
    P = l.policies(w, X)
    N, Q, other = turned(torch, X, P)
    say("seat 2's turned view", torch.equal(R.inputs(N)[:, 0][:, other], x[:, 1]) and far(l.policies(w, N), Q) < 1e-14 and far(G.error(N, Q), G.error(X, P)) < 1e-15, f"the network plays the mirrored game as seat 1 as it plays this one as seat 2 (off by {far(l.policies(w, N), Q):.0e})")
    seen, hidden = set(), {x for m in G.scored() for r in m for x in r}
    for arm in ("new", "four"):
        l = R.Learner(arm, 0.01, 3, games=320, gauge=1)
        real, got = l.play, []
        l.play = lambda *a: got.append(real(*a)) or got[-1]
        s = l.begin(l.net.start(3))
        l.train(s, 12, lambda t: (0.01, 0.05), lambda t: 1e-3, gauge=(12,))
        T = torch.cat([b.M for b in got])
        if arm == "new":
            seen = {x for m in T.tolist() for r in m for x in r}
            say("every game a new draw", len(seen) == 16 * len(T) == 16 * (12 * 320 + 2 * 0 + 20 * 320) and not seen & hidden and abs(T.mean()) < 0.01 and abs(T.std() - 3 ** -0.5) < 0.01, f"{len(T)} games, the gauge's among them, no draw twice and none of the 296 for scoring; mean {T.mean():.3f}, spread {T.std():.3f}")
        else:
            own = {json.dumps(m) for m in G.draws(4, "four", 3)}
            say("four draws", {json.dumps(m) for m in T.tolist()} == own == {json.dumps(m) for m in G.scored()[slice(*G.own_four(3))]}, "only the run's own four, which stand in the list for scoring")
    a, b = (R.Learner(x, 0.01, 2, games=160) for x in ("new", "new4"))
    x, y = (l.play(l.net.start(2), 160, l.streams["draws"], l.streams["luck"]) for l in (a, b))
    say("four passes, same seed", torch.equal(x.M, y.M) and torch.equal(x.action, y.action) and torch.equal(a.net.start(2), b.net.start(2)) and b.o["passes"] == 4 and b.o["stop"] == 400 and b.o["rounds"] == 800, "the first pass has the same weights, draws and games as the run with one pass")


def learn_play(R):
    """How often each state and each move is met, against the exact visits on the games' own draws"""
    torch = R.torch
    for arm, n in (("four", 200_000), ("new", 24_000)):
        l = R.Learner(arm, 0.01, 1)
        w = weights(R, l, more=0.35)
        b = l.play(w, n, l.streams["draws"], l.streams["luck"])
        state, act, want, var = torch.zeros(n, 3, dtype=torch.long), b.action.view(n, 3, 2), 0, 0
        for k in (1, 2):
            state[:, k] = R.NEXT[state[:, k - 1], act[:, k - 1, 0], act[:, k - 1, 1]]
        for a in range(0, n, 4000):
            P = l.policies(w, b.M[a:a + 4000])
            x = G.visits(P)[:, None, :, None] * P
            want, var = want + x.sum(0), var + (x * (1 - x)).sum(0)
        have = torch.stack([torch.bincount((state * 4 + act[:, :, p]).flatten(), minlength=212).view(53, 4) for p in (0, 1)])
        ok = var > 5
        z = ((have - want) / var.clamp_min(1e-9).sqrt())[ok]
        say(f"play, {arm}", abs(z.square().mean() - 1) < 0.35 and z.abs().max() < 4.5 and bool((have[want == 0] == 0).all()) and abs(b.won.sum(1).mean() - G.sweep(b.M[:4000], l.policies(w, b.M[:4000]))[0][:, 0].mean()) < 0.02,
            f"{n} games: {int(ok.sum())} moves of all places met as often as the exact visits say (mean square of z {z.square().mean():.2f}, largest {z.abs().max():.1f}); chances from {float(want[want > 0].min() / n):.0e} to {float(want.max() / n):.2f}")


def learn_rows(R):
    """Every number of a batch, by hand"""
    torch = R.torch
    for arm in ("new", "four", "table"):
        l = R.Learner(arm, 0.01, 1, double=1)
        w = weights(R, l, more=0.3)
        b, off = l.play(w, 160, l.streams["draws"], l.streams["luck"]), 0.0
        P = l.policies(w, b.M if arm == "new" else l.pool)
        for g in range(160):
            m, s, won, v, pay = b.M[g].tolist(), 0, [], [[], []], []
            for k in range(3):
                i, j = b.action[6 * g + 2 * k:6 * g + 2 * k + 2].tolist()
                for p in (0, 1):
                    r = 6 * g + 2 * k + p
                    d = g if arm == "new" else G.draws(4, "four", 1).index(m)
                    legal = [f in G.LEFT[s][p] for f in range(4)]
                    off = max(off, far(b.old[r].exp() * b.legal[r], P[d, p, s]), 0.0 if b.legal[r].tolist() == legal and int(b.g[r]) == g else 9.0)
                    if arm != "table":
                        x = torch.tensor(seen_by(m, p, s), dtype=torch.float64)[None]
                        off = max(off, abs(l.net(w, x)[1].item() - b.value[r].item()))
                    v[p].append(b.value[r].item())
                pay.append(m[i][j] / 3)
                s = G.NEXT[s][i][j]
            assert s == G.STATES
            for p in (0, 1):
                q, u = [x * (1 - 2 * p) for x in pay], v[p] + [0.0]
                for k in range(3):
                    a = sum(0.95 ** (j - k) * (q[j] + u[j + 1] - u[j]) for j in range(k, 3))
                    r = 6 * g + 2 * k + p
                    off = max(off, abs(b.adv[r].item() - a), abs(b.ret[r].item() - a - u[k]))
        say(f"rows, {arm}", off < 1e-12, f"160 games: chances, values, who may move, advantages and returns off by at most {off:.0e}")


def learn_gradient(R):
    """Four draws joined in one file: the older trainer's loss and gradient, minibatch by minibatch, with its own network on its own inputs"""
    torch, L, N = R.torch, R.L, R.N
    import t52_tests as old_tests
    os.makedirs(SCRATCH, exist_ok=True)
    for arm in ("four", "table"):
        for real in (1, 0):
            l = R.Learner(arm, 0.01, 1, double=real)
            w, copy, now = (weights(R, l, s, 0.2 if arm == "four" else 1.0) for s in (1, 2, 3))
            now, copy = w + 0.3 * (now - w), w + 0.5 * (copy - w)
            g, state, past, ends = joined(l.pool.tolist(), seen_by)
            path = SCRATCH + "joined.json"
            json.dump(g, open(path, "w"))
            game = L.Game(path)
            game.final = torch.cat([game.value, -game.value]).to(l.real)     # the older trainer rounds payoffs to single precision
            place = torch.tensor([d * R.PLACES + p * G.STATES + s for d, p, s in state])
            before = torch.tensor(past, dtype=l.real)

            class Old:
                """t29_learn's network on the joined file; its value plus what the player has won so far, as that file pays at the end"""
                def __init__(s, w):
                    s.w = w.clone().requires_grad_(True)
                    if arm == "four":
                        s.m = L.Network(game, [1]).to(l.real)
                        s.m.x = s.m.x.to(l.real) if not real else torch.tensor(g["inputs"], dtype=torch.float64)
                        with torch.no_grad():
                            for p, x in zip(s.m.parameters(), w.split([p.numel() for p in s.m.parameters()]), strict=True):
                                p.copy_(x.view(p.shape))

                def __call__(s):
                    if arm == "four":
                        z, v = s.m()
                        return z, v + before
                    return s.w[:4 * 424].view(424, 4)[place][None], (s.w[4 * 424:][place] + before)[None]

                def grad(s, loss):
                    return torch.cat([x.flatten() for x in torch.autograd.grad(loss.sum(), list(s.m.parameters()) if arm == "four" else [s.w])])
            logs = lambda m: torch.log_softmax(torch.where(game.legal, m()[0].detach(), L.MASKED), 2)      # noqa: E731
            b, model = l.play(w, 800, l.streams["draws"], l.streams["luck"]), Old(w)
            toward, reference, was = l.reference(copy, 0.05, b), N.with_share(game, logs(Old(copy)), 0.05), logs(model)
            adv, ret = (old_tests.advantages64 if real else L.advantages)(game, model()[1].detach()[0])
            draw = [[x.tolist() for x in l.pool].index(m) for m in b.M.tolist()]
            leaf = torch.tensor([ends[d, tuple(map(tuple, a))] for d, a in zip(draw, b.action.view(-1, 3, 2).tolist())])
            n = torch.bincount(leaf, minlength=game.L).to(l.real)[game.d_leaf]
            spread = ((n * (adv - (n * adv).sum() / n.sum()) ** 2).sum() / n.sum()).sqrt() + 1e-8
            m, worst, clipped = Old(now), 0.0, 0.0
            for rows in l.minibatches(b, l.streams["order"]):
                count = torch.bincount(leaf[b.g[rows].unique()], minlength=game.L)[:, None].to(l.real)
                parts = [x[None, 0] for x in N.sums(game, adv, ret, count, l.real)]
                ga = m.grad(L.loss_of(game, m, was, reference, spread[None], torch.tensor([0.01], dtype=l.real), *parts))
                y = now.clone().requires_grad_(True)
                gb, = torch.autograd.grad(l.loss(y, b, rows, toward, 0.01), y)
                worst = max(worst, ((ga - gb).norm() / ga.norm()).item())
                ratio = (l.on(now, b, rows)[0] - b.old[rows]).gather(1, b.action[rows, None]).exp()
                clipped += ((ratio - 1).abs() > 0.2).double().mean().item() / 16
            say(f"the older trainer's gradient, {arm}, {'double' if real else 'single'} precision", worst < (1e-11 if real else 1e-4) and abs(spread / b.spread - 1) < (1e-12 if real else 1e-5) and 0.02 < clipped < 0.98,
                f"16 minibatches off by at most {worst:.0e} of the gradient, the spread by {abs(spread / b.spread - 1):.0e}; {clipped:.0%} of the ratios are clipped")


def learn_schedule(R):
    """What a trunk does in its passes, seen from outside"""
    torch = R.torch
    for arm in ("new", "new4"):
        l = R.Learner(arm, 0.022, 5, games=32)
        update, reference, log = R.Learner.update, R.Learner.reference, []
        def spy_update(self, s, b, toward, alpha, rate, passes, order):
            log[-1].update(alpha=alpha, rate=rate, passes=passes, steps=s["steps"]); return update(self, s, b, toward, alpha, rate, passes, order)
        def spy_reference(self, copy, share, b):
            r = reference(self, copy, share, b)
            q = b.legal / b.legal.sum(1, keepdim=True) if copy is None else (1 - share) * torch.softmax(torch.where(b.legal, self.net(copy, b.x)[0], -math.inf), 1) + share * b.legal / b.legal.sum(1, keepdim=True)
            log.append(dict(copy=copy if copy is None else copy.clone(), share=share, off=far(r.exp() * b.legal, q))); return r
        after, avg = [], []
        R.Learner.update, R.Learner.reference = spy_update, spy_reference
        try:
            s, o = l.begin(l.net.start(5)), l.o
            real, seen = R.Learner.train, {}
            def spy_train(self, s, upto, schedule, rate, **k):
                read = k.pop("reading")
                def both(t, w, a): after.append(w.clone()); avg.append(None if a is None else a.clone())
                return real(self, s, upto, schedule, rate, reading=both, **k)
            R.Learner.train = spy_train
            folder = SCRATCH + f"schedule-{arm}"; os.makedirs(folder, exist_ok=True)
            for f in os.listdir(folder): os.remove(f"{folder}/{f}")
            finish, R.finish = R.finish, lambda *x: None
            try: R.trunk(folder, arm, 0.022, 5, games=32)
            finally: R.finish = finish
        finally:
            R.Learner.update, R.Learner.reference, R.Learner.train = update, reference, real
        n = 800 if arm == "new" else 400
        rate = max(abs(x["rate"] - (0.001 - 0.0009 * t / 799)) for t, x in enumerate(log))
        copies = all((x["copy"] is None) if t < 100 else torch.equal(x["copy"], after[t - t % 100 - 1]) for t, x in enumerate(log))
        run, worst = None, 0.0
        for t, w in enumerate(after, 1):
            if t >= 200:
                run = w.double().clone() if run is None else 0.99 * run + 0.01 * w.double()
                worst = max(worst, far(run, avg[t - 1].double()))
        say(f"schedule, {arm}", len(log) == n and rate < 1e-18 and copies and worst < 1e-5 and all(a is None for a in avg[:199]) and all(x["alpha"] == 0.022 and x["share"] == 0.05 and x["off"] < 1e-6 and x["passes"] == o["passes"] and x["steps"] == 16 * o["passes"] * t for t, x in enumerate(log)),
            f"{n} passes of {o['passes']} x 16 steps, the rate from {log[0]['rate']:.4f} to {log[-1]['rate']:.6f} on the line for 800, pull and share fixed, even play as the reference for 100 passes, then the copy of the last hundred with 5% of even play, averaged weights from pass 200 (off by {worst:.0e})")


def learn_gauge(R):
    torch = R.torch
    for arm in ("new", "four"):
        sched = dict(schedule=lambda t: (0.01, 0.05), rate=lambda t: 1e-3)
        a, b = (R.Learner(arm, 0.01, 4, games=320) for _ in "ab")
        x, y = a.begin(a.net.start(4)), b.begin(b.net.start(4))
        a.train(x, 14, **sched, avg_from=5)
        update, play, ups, plays = b.update, b.play, [], []
        def spy(s, bb, toward, alpha, rate, passes, order):
            was = s["w"].clone(), s["steps"], s["m"].clone(); update(s, bb, toward, alpha, rate, passes, order); ups.append((*was, s["w"].clone(), rate, passes, s["steps"], bb, alpha))
        b.update, b.play = spy, lambda *k: plays.append((k[0].clone(), play(*k))) or plays[-1][1]
        out = b.train(y, 14, **sched, avg_from=5, gauge=(7, 14))
        same = all(torch.equal(x[k], y[k]) for k in ("w", "m", "v", "average")) and x["steps"] == y["steps"] and all(torch.equal(a.streams[k].get_state(), b.streams[k].get_state()) for k in a.streams)
        say(f"the gauge changes nothing, {arm}", same and [(r["t"], r["step"]) for r in out] == [(7, "small"), (7, "large"), (14, "small"), (14, "large")], "weights, Adam's memory, average and random streams bit for bit after 14 passes")
        small, large = ups[-2], ups[-1]                                    # pass 14: the run's own update, then the one thrown away
        say(f"the two steps, {arm}", all(torch.equal(small[k], large[k]) for k in (0, 2)) and small[1] == large[1] and small[7] is large[7] and small[4:6] == (1e-3, 1) and large[4:6] == (3e-3, 4) and small[6] - small[1] == 16 and large[6] - large[1] == 64 and small[8] == large[8],
            "from the same weights, Adam and batch; one pass at the rate, four at three times the rate")
        fresh = [q for w, q in plays[-1:]] if len(plays) == 14 + 2 else None
        assert fresh and torch.equal(plays[-1][0], small[0]) and fresh[0].games == 6400
        for step, new, r in (("small", small[3], out[2]), ("large", large[3], out[3])):
            got = []
            for q in (small[7], fresh[0]):
                f = lambda w: torch.softmax(torch.where(q.legal, b.net(w.double(), x_of(b, q).double())[0], -math.inf), 1).gather(1, q.action[:, None])[:, 0]      # noqa: E731
                adv = q.adv.double()
                got.append(((f(new) / f(small[0]) - 1) * (adv - adv.mean()) / adv.std(correction=0)).mean().item())
            say(f"own and fresh by hand, {arm}, {step} step", abs(got[0] / r["own"] - 1) < 1e-3 and abs(got[1] / r["fresh"] - 1) < 3e-2 and r["decisions"] == 1920 and r["fresh_decisions"] == 38400, f"own {r['own']:.5f} ({got[0]:.5f}), fresh {r['fresh']:.5f} ({got[1]:.5f})")
        M = b.pool if arm == "four" else 2 * torch.rand(2000, 4, 4, dtype=torch.float64, generator=R.T.stream("t80", "gauge", "exact", 4, 14)) - 1
        e = G.exact_gain(M, b.policies(small[0], M), b.policies(large[3], M))
        say(f"without luck, {arm}", e.mean().item() == out[3]["exact"] and (arm == "four") == (out[3]["exact_se"] == 0), f"{len(M)} draws, {out[3]['exact']:.2e} in payoffs, scatter of the draws {out[3]['exact_se']:.0e}")


def x_of(l, b):
    return b.x if l.pool is None else l.places[b.place]


def small_run(R, folder, arm="new", what="trunk", **more):
    os.makedirs(folder, exist_ok=True)
    o = dict(games=160, rounds=300, gauge=arm in ("new", "four")) | more
    return R.trunk(folder, arm, 0.01, 7, **o) if what == "trunk" else R.branch(folder, what, arm, 0.01, 7, **o)


def files_of(folder, *names):
    out = []
    for n in names:
        out.append(open(f"{folder}/{n}", "rb").read())
    return out


def learn_branches(R):
    """keep and eased against topic 52's code and words"""
    torch, T = R.torch, R.T
    folder = SCRATCH + "new-0.01-7"
    small_run(R, folder)
    for name in ("keep", "eased"):                                          # an earlier test may have left them
        if os.path.exists(f"{folder}/{name}.csv"): os.remove(f"{folder}/{name}.csv")
    k, logs, avgs = torch.load(folder + "/trunk.pt"), {}, {}
    for name, fall in (("keep", None), ("eased", None), ("eased", (0.01, 0.05))):
        tag, log, after, avg = name + ("" if fall is None else ", nothing falls"), [], [], []
        update, reference = R.Learner.update, R.Learner.reference
        def spy_update(self, s, b, toward, alpha, rate, passes, order):
            log[-1].update(alpha=alpha, rate=rate, w=s["w"].clone(), steps=s["steps"], M=b.M); return update(self, s, b, toward, alpha, rate, passes, order)
        def spy_reference(self, copy, share, b):
            log.append(dict(copy=copy.clone(), share=share)); return reference(self, copy, share, b)
        R.Learner.update, R.Learner.reference = spy_update, spy_reference
        finish, last = R.finish, {}
        R.finish = lambda f, nm, n, w: last.update(w, rows=n.rows)
        try: R.branch(folder, name + ("-unchanged" if fall else ""), "new", 0.01, 7, fall=fall, see=lambda p, t, w, a: (after.append(w.clone()), avg.append(a.clone())), games=160, rounds=300)
        finally: R.Learner.update, R.Learner.reference, R.finish = update, reference, finish      # nothing was written: `finish` is spied on
        logs[tag], avgs[tag] = log, (after, avg, last)
        if fall: continue
        e = name == "eased"
        want = [((0.01 + (0.002 - 0.01) * t / 199, 0.05 * 0.1 ** (t / 199)) if e else (0.01, 0.05)) for t in range(200)] + [(0.002, 0.005) if e else (0.01, 0.05)] * 100
        off = max(max(abs(x["alpha"] - a), abs(x["share"] - s)) for x, (a, s) in zip(log, want))
        good = [len(log) == 300, off < 1e-15, all(x["rate"] == 1e-4 for x in log), torch.equal(log[0]["w"], k["average"]), all(torch.equal(x["copy"], k["average"]) for x in log[:100]), all(torch.equal(x["copy"], after[99]) for x in log[100:200]),
                torch.equal(log[200]["w"], avg[199]), all(torch.equal(x["copy"], avg[199]) for x in log[200:]), [log[i]["steps"] for i in (0, 199, 200, 299)] == [0, 199 * 16, 0, 99 * 16], torch.equal(last["last"], after[-1]) and torch.equal(last["average"], avg[-1])]
        run = k["average"].double()
        for w in after[:200]: run = 0.99 * run + 0.01 * w.double()
        run2 = avg[199].double()
        for w in after[200:]: run2 = 0.99 * run2 + 0.01 * w.double()
        good += [far(run, avg[199].double()) < 1e-6, far(run2, avg[299].double()) < 1e-6]
        say(f"{name}", all(good), f"pull and share off topic 49's lines by {off:.0e}, rate 0.0001, starts, copies, new Adam and averages: {sum(good)} of {len(good)}")
    a, b = avgs["keep"], avgs["eased, nothing falls"]
    say("eased with no fall is keep", all(torch.equal(x, y) for x, y in zip(a[0] + a[1], b[0] + b[1])) and len(a[0]) == 300 and [r[3:] for r in a[2]["rows"]] == [r[3:] for r in b[2]["rows"]], "all 300 passes, last and averaged weights bit for bit")
    x, y = logs["keep"], logs["eased"]
    say("both see the same draws and part by the easing", all(torch.equal(p["M"], q["M"]) for p, q in zip(x, y)) and torch.equal(avgs["keep"][0][0], avgs["eased"][0][0]) and far(avgs["keep"][0][150], avgs["eased"][0][150]) > 1e-5, "the first pass, with nothing eased yet, is the same bit for bit")


def learn_again(R):
    """A run stopped in the middle and started again, against one that wasn't; both arms, trunk and branches"""
    import shutil
    for arm in ("new", "four", "table"):
        one, two = (SCRATCH + x for x in (f"{arm}-0.01-7", f"again-{arm}"))
        shutil.rmtree(two, ignore_errors=True)
        small_run(R, one, arm)
        small_run(R, two, arm, quit=100)
        first = sorted(os.listdir(two))
        play, n = R.Learner.play, [0]
        def dies(self, w, games, *x):
            n[0] += games == 160
            if n[0] == 151: raise KeyboardInterrupt
            return play(self, w, games, *x)
        R.Learner.play = dies                                              # and then dies in the middle of a hundred
        try: small_run(R, two, arm)
        except KeyboardInterrupt: n[0] = -1
        finally: R.Learner.play = play
        small_run(R, two, arm)
        names = ["trunk.csv", "trunk.f32", "trunk.json"] + (["gauge.csv"] if arm != "table" else [])
        a, b = (R.torch.load(f + "/trunk.pt") for f in (one, two))
        weights_same = all(R.torch.equal(a[k], b[k]) for k in ("last", "average")) and all(R.torch.equal(a["streams"][k], b["streams"][k]) for k in a["streams"])
        def text(f):
            x = files_of(f, *names); x[2] = json.loads(x[2]); x[2]["settings"].pop("quit"); return x
        say(f"stopped twice and started again, {arm}", first == ["state.pt"] and n[0] == -1 and text(one) == text(two) and weights_same and "state.pt" not in os.listdir(two), f"after pass 100 and in pass 251 of 300: {', '.join(names)}, weights and random streams the same bit for bit")
        size = os.path.getmtime(f"{two}/trunk.csv")
        small_run(R, two, arm)
        say(f"a finished part isn't made again, {arm}", size == os.path.getmtime(f"{two}/trunk.csv"), "")
        if arm != "table":
            for name in ("keep", "eased"):
                small_run(R, one, arm, name)
                if arm == "new": small_run(R, two, arm, name)
            if arm == "new": say("branches twice", all(files_of(one, f"{x}.csv", f"{x}.f32") == files_of(two, f"{x}.csv", f"{x}.f32") for x in ("keep", "eased")), "bit for bit")


if __name__ == "__main__":
    side, *parts = sys.argv[1:]
    begun = time.time()
    os.makedirs(SCRATCH, exist_ok=True)
    t80_machine.begin(f"tests {side} {' '.join(parts)}", tests=True)
    with t80_machine.C.lock(60):
        if side == "exact":
            import numpy as library
        else:
            import t80_learn as library
        for part in parts:
            globals()[f"{side}_{part}"](library)
    print(f"{sum(RESULTS)} of {len(RESULTS)} hold, {time.time() - begun:.0f} s"); print(f"cpu {time.process_time():.2f}")
    sys.exit(not all(RESULTS))
