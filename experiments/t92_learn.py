"""Topic 92: the teaching, with PyTorch (C:/Users/Sam/.venvs/t29-torch, no numpy). Run from its pinned copy in t92/bin, by t92_runs.py

    python t92_learn.py own PLAYER ...          the stored players' own guesses -> own/PLAYER; their fresh games -> fresh/PLAYER
    python t92_learn.py rate                    `on` and `apart` of thin-1_1-S-s1 with both rates; the four losses on 200,000 games of their own -> rate.json. Prints these four numbers and nothing else of a value
    python t92_learn.py price                   `both` of that player whole (it counts), a few passes of the other builds -> price.json
    python t92_learn.py run LAST                values in their order up to player number LAST of 24. Stops at t92/STOP, a quiet time or the limit

It takes the lock itself, value by value, and lets go of it after about 100 seconds. t92_probe.py imports it under the tests' lock. A teaching's loss is the trainer's (t29_learn.loss_of without its gain),
its step is t45_learn.learn's; t92_tests.py `steps` holds both against the pinned trainer files beside this one.
"""

import ctypes
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
import t92_core as K

M, TURN = K.M, None


def under(seconds, what):
    """The lock for about so many seconds, and the name under which they are counted"""
    global TURN
    if TURN is None:
        M.begin("start")
        TURN = M.Turn(K.TURN)
    elif TURN.held:
        M.note(M.WHAT)
    TURN.piece(seconds)
    M.WHAT = what


if __name__ == "__main__":
    M.settle()
    under(6, "start")                                                       # before PyTorch is loaded
import torch

torch.set_num_threads(1)
import t29_learn as L

F = torch.nn.functional


def unpack(path):
    where, body = K.opened(path)
    out = {}
    for k, (kind, shape, at) in where.items():
        n = math.prod(shape)
        out[k] = torch.frombuffer(bytearray(body[at:at + 8 * n]), dtype=torch.int64 if kind == "i" else torch.float64).view(*shape)
    return out


def write(stem, header, *data):
    """Rows of plain doubles, then the JSON file, which marks a finished one"""
    stem = str(stem)
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    x = torch.cat([d.double().reshape(1, -1) for d in data]).contiguous()
    assert len(x) == len(header["rows"])
    with open(stem + ".tmp", "wb") as f:
        f.write(ctypes.string_at(x.data_ptr(), 8 * x.numel()))
    os.replace(stem + ".tmp", stem + ".f64")
    M.write(stem + ".json", json.dumps(header | dict(finite=bool(x.isfinite().all())), indent=1))


# ---------------------------------------------------------------- players and networks


GAMES = {}


class Player:
    def __init__(s, p):
        stem = K.game(p["bet"]).stem
        if stem not in GAMES:
            GAMES.clear()
            GAMES[stem] = unpack(K.HOME / "packs" / f"{stem}.pack")
        s.p, g, a = p, GAMES[stem], unpack(K.HOME / "packs" / f"{p['name']}.pack")
        s.plain, s.facts, s.legal, s.places, s.final, s.foe = g["inputs"].float(), g["facts"].float(), g["legal"].bool(), g["places"], g["final"], g["foe"]
        s.valid, s.L = s.places < K.PLACES, len(s.final) // 2
        s.ends, s.odd_ends, s.flag, s.up, s.weight, s.play = (a[k] for k in ("ends", "odd_ends", "flag", "up", "weight", "play"))
        s.pt = torch.load(f"{K.stored(p)}.pt")

    def weights(s, which="weights"):
        """The stored network: three matrices, three rows of offsets"""
        return [w[s.p["seed"] - 1].clone() for w in s.pt[which]]

    def inputs(s, build):
        """What a build sees: a row for each place; `both`: for each place and card of the foe, place x 20 + card"""
        if build == "facts":
            return torch.cat([s.plain, s.facts], 1)
        if build != "both":
            return s.plain
        card = torch.cat([torch.eye(K.CARDS), torch.arange(K.CARDS)[:, None] / (K.CARDS - 1)], 1)
        return torch.cat([s.plain.repeat_interleave(K.CARDS, 0), card.repeat(K.PLACES, 1)], 1)


def begin(x, o, own):
    """The weights at the start, the trainer's own way for a fresh network"""
    if o["begin"] == "player":
        return own
    usual, L.WIDTH = L.WIDTH, o["width"]
    try:
        net = L.Network(type("Shape", (), dict(inputs=x, A=K.MOVES)), [o["begin"]])
    finally:
        L.WIDTH = usual
    return [p.detach()[0].clone() for p in net.parameters()]


def says(w, x):
    """The last layer's outputs: moves, then the value"""
    for k in range(3):
        x = torch.matmul(x, w[k]) + w[3 + k]
        if k < 2:
            x = F.gelu(x)
    return x


def guess(s, build, w, x):
    """-> the guess at each place in payoffs of the seat that acts there; for `both` also the one for each card"""
    with torch.no_grad():
        v = says(w, x)[:, -1].double()
    if build != "both":
        return v, None
    v = v.view(K.PLACES, K.CARDS)
    return (s.weight * v).sum(1), v


# ---------------------------------------------------------------- games


def draw(ends, n, die):
    """Ends of n games, as the trainer draws them"""
    return torch.searchsorted(ends, torch.rand(n, dtype=torch.float64, generator=die) * ends[-1], right=True).clamp_max(len(ends) - 1)


def lessons(s, o, die):
    """One pass's games -> for every lesson: number of the game, what it is about (place, or place x 20 + the foe's card), the result for the seat, how much it counts (None: all alike)"""
    n, odd = o["games"], o["odd"]
    ends = draw(s.odd_ends if odd else s.ends, n, die)
    rows = torch.cat([ends, ends + s.L])
    on, count = s.valid[rows], None
    if odd:
        plain = torch.rand(2 * n, on.shape[1], dtype=torch.float64, generator=die) >= s.flag[rows]      # the move was the player's own
        after = plain.long().flip(1).cumprod(1).flip(1) > 0                                             # this one and all later own ones
        foe = plain.all(1)
        on = on & after & torch.cat([foe[n:], foe[:n]])[:, None]
        count = s.up[rows][on]
    row, _ = on.nonzero(as_tuple=True)
    about = s.places[rows][on]
    if o["build"] == "both":
        about = about * K.CARDS + s.foe[rows][row]
    return row % n, about, s.final[rows][row], count


def dealt(game, about, aim, count, part, die, many):
    """One round's minibatches: what each is about, how often, and the sum of the results"""
    order = torch.randperm(len(part), generator=die)
    of = torch.empty_like(order)
    of[order] = part
    key, back = torch.unique(of[game] * many + about, return_inverse=True)
    n = torch.bincount(back, weights=count, minlength=len(key))
    total = torch.bincount(back, weights=aim if count is None else aim * count, minlength=len(key))
    sizes = torch.bincount(key // many, minlength=K.MINIBATCHES).tolist()
    return zip((key % many).split(sizes), n.float().split(sizes), total.float().split(sizes))


def loss_of(out, n, total, o, legal, still):
    """The trainer's: 0.5 x the mean of (value - result)^2 less what doesn't depend on the value, and the KL that holds the moves"""
    v = out[:, -1]
    loss = o["value"] * ((n * v * v - 2 * total * v).sum() / n.sum())
    if still is not None:
        logp = torch.log_softmax(torch.where(legal, out[:, :-1], L.MASKED), 1)
        loss = loss + o["kl"] * ((n * (logp.exp() * (logp - still)).sum(1)).sum() / n.sum())
    return loss


def teach(s, o, hold=None):
    """-> latest weights, averaged ones, how many lessons there were. hold: whether the KL is worked out (a test does so with size 0)"""
    x = s.inputs(o["build"])
    assert x.shape[1] == o["inputs"]
    w = begin(x, o, s.weights())
    many, sizes = len(x), [p.numel() for p in w]
    flat = torch.cat([p.flatten() for p in w])
    w = [q.view(p.shape).requires_grad_() for q, p in zip(flat.split(sizes), w)]
    still = None
    if o["build"] == "held" if hold is None else hold:
        with torch.no_grad():
            still = torch.log_softmax(torch.where(s.legal, says(w, x)[:, :-1], L.MASKED), 1)
    first, second, mean, step, count = torch.zeros_like(flat), torch.zeros_like(flat), None, 0, 0
    die, part = torch.Generator().manual_seed(o["draws"]), torch.arange(o["games"]) * o["minibatches"] // o["games"]
    for t in range(1, o["passes"] + 1):
        rate = o["rate"] * (1 - (1 - o["end"]) * (t - 1) / max(1, o["passes"] - 1))
        got = lessons(s, o, die)
        count += len(got[0])
        for _ in range(o["rounds"]):
            for at, n, total in dealt(*got, part, die, many):
                loss = loss_of(says(w, x[at]), n, total, o, None if still is None else s.legal[at], None if still is None else still[at])
                d = torch.cat([g.flatten() for g in torch.autograd.grad(loss, w)])
                step += 1
                d *= (o["norm"] / (d.square().sum().sqrt() + 1e-6)).clamp_max(1.0)
                first.mul_(0.9).add_(d, alpha=0.1)
                second.mul_(0.999).addcmul_(d, d, value=0.001)
                with torch.no_grad():
                    flat.sub_(rate * (first / (1 - 0.9 ** step)) / ((second / (1 - 0.999 ** step)).sqrt() + 1e-8))
        if t >= o["avg_from"]:
            if mean is None:
                mean = flat.clone()
            else:
                mean.mul_(o["avg"]).add_(flat, alpha=1 - o["avg"])
    shaped = lambda f: [q.view(p.shape).clone() for q, p in zip((flat if f is None else f).split(sizes), w)]      # noqa: E731
    return shaped(None), shaped(mean), dict(updates=step, lessons=count)


# ---------------------------------------------------------------- fresh games and the ordinary loss


def fresh(s, seed, n=K.FRESH):
    """Counts of n new games of the still player: by place and foe's card, how often it came up and the sum of the results; and the sum of the squares over all"""
    ends = draw(s.ends, n, torch.Generator().manual_seed(seed))
    rows = torch.cat([ends, ends + s.L])
    row, _ = s.valid[rows].nonzero(as_tuple=True)
    key, r = s.places[rows][s.valid[rows]] * K.CARDS + s.foe[rows][row], s.final[rows][row]
    many = K.PLACES * K.CARDS
    return torch.bincount(key, minlength=many).view(-1, K.CARDS), torch.bincount(key, weights=r, minlength=many).view(-1, K.CARDS), torch.bincount(key, weights=r * r, minlength=many).view(-1, K.CARDS)


def ordinary(counts, v, first=0, last=K.PLACES):
    """Mean over the own places of these games of (guess - result)^2, payoffs from -1 to 1. v by place, or by place and foe's card"""
    n, r, sq = (c[first:last].double() for c in counts)
    v = (v if v.dim() == 2 else v[:, None])[first:last]
    return ((n * v * v - 2 * r * v + sq).sum() / n.sum()).item()


def value(s, o, stem, counts):
    """Teaches one value and writes all there is of it: STEM.f64/.json/.pt, for `both` also STEM-cards"""
    begun = time.process_time()
    os.makedirs(os.path.dirname(str(stem)), exist_ok=True)
    latest, mean, did = teach(s, o)
    x, build = s.inputs(o["build"]), o["build"]
    (v, vc), (m, mc) = (guess(s, build, w, x) for w in (latest, mean))
    loss = {k: dict(all_places=ordinary(counts, y), real_choices=ordinary(counts, y, 0, K.REAL)) for k, y in (("latest", v), ("averaged", m))}
    if vc is not None:
        for k, y in (("latest", vc), ("averaged", mc)):
            loss[k].update(all_places_told_the_card=ordinary(counts, y), real_choices_told_the_card=ordinary(counts, y, 0, K.REAL))
        write(f"{stem}-cards", dict(rows=["latest", "averaged"], shape=[K.PLACES, K.CARDS], says="guess at each place for each card of the foe, place x 20 + card"), vc, mc)
    torch.save(dict(weights=latest, avg=mean), f"{stem}.pt")
    write(stem, dict(rows=["latest", "averaged"], settings=o, loss=loss, **did, seconds=time.process_time() - begun, weights_finite=all(bool(w.isfinite().all()) for w in latest + mean)), v, m)
    return time.process_time() - begun


def counts_of(s):
    """The 200,000 fresh games, as `own` wrote them"""
    x = unpack_rows(K.HOME / "fresh" / s.p["name"])
    return [y.view(-1, K.CARDS) for y in x]


def unpack_rows(stem):
    h = json.loads(open(f"{stem}.json").read())
    b = bytearray(open(f"{stem}.f64", "rb").read())
    return torch.frombuffer(b, dtype=torch.float64).view(len(h["rows"]), -1)


# ---------------------------------------------------------------- commands


def own(*names):
    for n in names:
        under(3, "own")
        s = Player(K.player(n))
        a, b = (guess(s, "on", s.weights(k), s.plain)[0] for k in ("weights", "avg"))
        write(K.HOME / "own" / n, dict(rows=["latest", "averaged"], says="the stored player's own guess at each place, by its latest weights (those that play) and by its averaged ones"), a, b)
        write(K.HOME / "fresh" / n, dict(rows=["count", "sum", "squares"], shape=[K.PLACES, K.CARDS], games=K.FRESH, seed=s.p["fresh"], says="200,000 fresh games of the still player: by place and foe's card, how often, sum of the results for the seat, sum of their squares"),
              *fresh(s, s.p["fresh"]))


def there(p, build):
    return (K.HOME / "values" / f"{p['name']}-{build}.json").exists()


def rate():
    assert not (K.HOME / "rate.json").exists()
    p, out, took = K.PLAYERS[0], {}, {}
    s = Player(p)
    for build in ("on", "apart"):
        for r in K.RATES:
            under(20, f"rate/{build}-{r}")
            stem = K.HOME / "rate" / f"{p['name']}-{build}-{r}"
            took[f"{build} {r}"] = value(s, K.settings(p, build, r), stem, counts_of(s))
            w = [x.clone() for x in torch.load(f"{stem}.pt")["avg"]]
            out[f"{build} {r}"] = ordinary(fresh(s, p["choice"]), guess(s, build, w, s.inputs(build))[0])
    mean = {r: math.sqrt(out[f"on {r}"] * out[f"apart {r}"]) for r in K.RATES}
    best = min(mean, key=mean.get)
    M.write(K.HOME / "rate.json", json.dumps(dict(player=p["name"], says="mean squared error of the averaged weights' guess over all own places of 200,000 games drawn for this choice alone", games_seed=p["choice"], loss=out, geometric_mean={str(k): v for k, v in mean.items()}, rate=best, seconds=took), indent=1))
    for k, v in out.items():
        print(f"  {k}: {v:.6f}")
    print("  geometric means " + ", ".join(f"{r}: {v:.6f}" for r, v in mean.items()) + f" -> rate {best}", flush=True)


def chosen():
    return json.loads((K.HOME / "rate.json").read_text())["rate"]


def one(s, build):
    """A value that counts. Those of the rate's choice are taken over: same settings, same games"""
    p, r = s.p, chosen()
    o, stem = K.settings(p, build, r), K.HOME / "values" / f"{p['name']}-{build}"
    old = K.HOME / "rate" / f"{p['name']}-{build}-{r}"
    if os.path.exists(f"{old}.json") and json.loads(open(f"{old}.json").read())["settings"] == o:
        os.makedirs(stem.parent, exist_ok=True)
        for end in (".f64", ".pt", ".json"):
            with open(f"{old}{end}", "rb") as a, open(f"{stem}{end}", "wb") as b:
                b.write(a.read())
        return 0.0
    return value(s, o, stem, counts_of(s))


def price():
    p, few = K.PLAYERS[0], 20
    s, took = Player(p), {}
    under(30, "price/both")
    took["both"] = one(s, "both") if not there(p, "both") else json.loads((K.HOME / "values" / f"{p['name']}-both.json").read_text())["seconds"]
    for b in K.BUILDS:
        if b in ("both", "on", "apart"):
            continue
        under(8, "price/short")
        o = K.settings(p, b, chosen())
        begun = time.process_time()
        teach(s, o | dict(passes=few))
        took[b] = (time.process_time() - begun) * o["passes"] / few + 0.3
    past = json.loads((K.HOME / "rate.json").read_text())["seconds"]
    took |= {b: past[f"{b} {chosen()}"] for b in ("on", "apart")}
    M.write(K.HOME / "price.json", json.dumps(dict(seconds={b: took[b] for b in K.BUILDS}, a_player=sum(took.values())), indent=1))
    print("  core-seconds a value: " + ", ".join(f"{b} {took[b]:.1f}" for b in K.BUILDS) + f"; a player {sum(took.values()):.0f}", flush=True)


def run(last):
    each = json.loads((K.HOME / "price.json").read_text())["seconds"]
    for p in K.PLAYERS[:int(last)]:
        s = None
        for b in K.BUILDS:
            if there(p, b):
                continue
            under(1.15 * each[b] + 2, f"values/{p['name']}")
            if s is None:
                s = Player(p)
            one(s, b)
        if s is not None:
            print(f"  {time.strftime('%H:%M:%S')} {p['name']}: all {len(K.BUILDS)} values there; {M.spent() + M.JOB.seconds() - M.JOB.noted:.0f} core-seconds in all", flush=True)


if __name__ == "__main__":
    commands = dict(own=own, rate=rate, price=price, run=run)
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        commands[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
    if TURN is not None:
        TURN.end()
