"""Topic 86: the parts that need PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in t86/bin, by t86_runs.py. Topic 87's t87_learn.py does most of it

    python t86_learn.py exact EXACT GAME.json                                       exact play as the trainer reads it, for its readings only
    python t86_learn.py train STEM GAME.json EXACT.pt SEEDS PASSES NAME=SETTINGS    one part, two seeds side by side
    python t86_learn.py again STEM GAME.json EXACT.pt NAME=SETTINGS PASS OLDER      the stored part OLDER once more, left after PASS of 1,000 passes: policies and visits bit for bit. Writes nothing
    python t86_learn.py settings                                                    every arm's text as the trainer reads it, against t86_core.plan
    python t86_learn.py hold GAME.json EXACT.pt PASSES                              every arm for PASSES of 1,000 passes: when the reference changes, what is in it and how much even play, and how strongly it pulls,
                                                                                    all from the numbers the trainer's loss is given
    python t86_learn.py touch GAME.json EXACT.pt PASSES ARM                         the first PASSES of 1,000 passes with touch:1 and touch:0 in double precision, which decides at 1e-9; single is told
    python t86_learn.py check STEM GAME.json [STEM GAME.json ...]                   all numbers finite; the stored last weights, latest and averaged, give the policies kept after the last pass

None of them prints an error of a player.
"""

import contextlib
import io
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import t86_core as K                                                        # moves t87_core's HOME, so it comes first
import t87_learn as P

assert os.path.normcase(os.path.dirname(os.path.abspath(K.__file__))) == os.path.normcase(str(K.HOME / "bin")) and P.K.HOME == K.HOME == K.C.HOME and K.C.KEPT == K.KEPT
torch, T, V, N, L = P.torch, P.T, P.V, P.N, P.L


def settings():
    for arm in K.ARMS:
        found, want = N.options(K.text(arm))[1], K.plan(arm)
        P.say(f"settings of {arm}", found == want, f"all {len(want)} as in the hand-written list" if found == want else str({k: (found.get(k), want.get(k)) for k in {*found, *want} if found.get(k) != want.get(k)}))


def hold(path, exact_path, last):
    """What the loss is given in every minibatch: `toward` at the places it visits, and the pull. Expected, from the policies the trainer keeps after every pass: before the first renewal even play, then the policy after the last pass
    that `every` divides, mixed with `share` of even play. Beside it one loss a pass worked out here with the plan's pull"""
    last, (policies, mixed), game = int(last), V.read_exact(exact_path, T.H.name_of(path)), L.Game(path)
    even, which = game.legal.double() / game.legal.sum(1, keepdim=True), torch.arange(2)[:, None]
    for arm in K.ARMS:
        o, want = N.options(K.text(arm))[1], K.plan(arm)
        every, share, pull = (want[k] for k in ("every", "share", "alpha"))
        keep, seen, usual = {}, [], (N.with_share, N.loss_of)
        s = dict(off=0.0, early=0.0, loss=0.0, up=0.0, down=0.0, changed=[], pulls=set(), n=0)

        def with_share(g, copy, x):
            y = usual[0](g, copy, x)
            if seen and not torch.equal(y, seen[-1]):
                s["changed"].append(len(seen))                              # after this many passes
            seen.append(y.clone())
            s["n"] = 0
            return y

        def loss_of(g, there, old, toward, spread, alpha, batch, turned, brake):
            loss, t = usual[1](g, there, old, toward, spread, alpha, batch, turned, brake), len(seen)
            at = dict(zip(there.__code__.co_freevars, (c.cell_contents for c in there.__closure__)))["at"]      # the places of this minibatch
            renewed = (t - 1) // every * every
            copy = keep[renewed] if renewed else even.expand(2, -1, -1)
            mine = ((1 - share) * copy + share * even)[which, at]
            given = toward.double().exp() * g.legal
            s["off"] = max(s["off"], (given - mine).abs().max().item())
            if t > 100 and renewed == 0:                                    # what a renewal after pass 100 would have made of it
                s["early"] = max(s["early"], (given - ((1 - share) * keep[100] + share * even)[which, at]).abs().max().item())
            if renewed:                                                     # the share by least squares
                a, b = (given - copy[which, at]), (even - copy)[which, at]
                s["up"], s["down"] = s["up"] + (a * b).sum().item(), s["down"] + (b * b).sum().item()
            s["pulls"] |= {round(x, 6) for x in alpha.tolist()}
            if s["n"] == 0:
                logits, values = (x.detach().double() for x in there())
                up, down, visits, returns = (x.double() for x in batch)
                logp = torch.log_softmax(logits.masked_fill(~g.legal, -1e9), 2)
                ratio = (logp - old.double()).exp().flatten(1)
                count = visits.sum(1)
                kl = (visits * (logp.exp() * (logp - mine.clamp_min(1e-300).log()) * g.legal).sum(2)).sum(1) / count
                gain = (ratio.clamp(max=1.2) * up + ratio.clamp(min=0.8) * down).sum(1) / count
                own = (pull * kl - gain) / spread.double() + 0.5 * (visits * values ** 2 - 2 * returns * values).sum(1) / count
                s["loss"] = max(s["loss"], (own - loss.detach().double()).abs().max().item())
            s["n"] += 1
            return loss
        N.with_share, N.loss_of = with_share, loss_of
        try:
            N.learn(L.Game(path), [1, 2], 1000, o, policies, mixed, keep, {}, keep_at=range(1, last + 1), kept_seen=Until(last))
            raise SystemExit("it was to be left before its end")
        except P.Stop:
            pass
        finally:
            N.with_share, N.loss_of = usual
        wanted = [t for t in range(1, last) if t % every == 0]
        measured = s["up"] / s["down"]
        ok = s["changed"] == wanted and s["off"] < 1e-6 and abs(measured - share) < 1e-6 and s["loss"] < 1e-5 and s["pulls"] == {pull} and s["n"] == 32 and (every == 100 or s["early"] > 0.01)
        P.say(f"hold, {arm}", ok, f"{last} of 1,000 passes, the reference changes after passes {s['changed']}; what the loss is given is the policy after the last of them (before: even play) with a share of {share}, to {s['off']:.1e}; "
              f"even share measured {measured:.7f}; pull {sorted(s['pulls'])}, one loss a pass worked out anew with {pull}: to {s['loss']:.1e}" + (f"; a renewal after pass 100 would be off by {s['early']:.2f}" if every > 100 else ""))


class Until(dict):
    """For kept_seen: ends the training after pass `last`; the pass's policies are kept by then"""

    def __init__(self, last):
        super().__init__()
        self.last = last

    def __setitem__(self, t, x):
        super().__setitem__(t, x)
        if t == self.last:
            raise P.Stop


def touch(path, exact_path, passes, arm):
    policies, mixed = V.read_exact(exact_path, T.H.name_of(path))
    passes, o = int(passes), N.options(K.text(arm))[1]

    def way(how, double):
        return P.left_after(passes, lambda: N.learn(L.Game(path), [1, 2], 1000, o | dict(touch=how, double=double), policies, mixed, {}, {}, keep_at=[passes], kept_seen={}))
    game = L.Game(path)
    even = game.legal.double() / game.legal.sum(1, keepdim=True)
    told = {}
    for double in (1, 0):
        a, b = way(1, double), way(0, double)
        told[double] = (a[0] - b[0]).abs().max().item(), torch.equal(a[1], b[1]), (b[0] - even).abs().max().item(), not torch.equal(a[0][0], a[0][1])
    (gap, same, moved, two), (gap1, same1, _, _) = told[1], told[0]
    P.say(f"touch, {T.H.name_of(path)}, {arm}", gap < 1e-9 and same and moved > 0.01 and two, f"{o['games']:,} games, after {passes} of 1,000 passes in double precision: largest gap of a probability {gap:.1e}, visits by place "
          f"{'the same' if same else 'NOT the same'}; since the start they moved by up to {moved:.2f}. In single precision, only told: {gap1:.1e}, visits {'the same' if same1 else 'not the same'}")


def check(*pairs):
    broken, other = [], []
    for stem, path in zip(pairs[::2], pairs[1::2], strict=True):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            P.R.finite(stem)
        if not said.getvalue().startswith("not finite: 0 of 1"):
            broken.append(os.path.basename(stem))
        m, kept, w, game = json.load(open(stem + ".json")), V.policies(stem), torch.load(stem + ".pt"), L.Game(path)
        seeds = sorted({s for _, s, _ in m["index"]})
        for who, key in (("net", "weights"), ("avg", "avg")):
            model = L.Network(game, seeds)
            with torch.no_grad():
                for p, x in zip(model.parameters(), w[key], strict=True):
                    assert p.shape == x.shape
                    p.copy_(x)
                y = torch.log_softmax(torch.where(game.legal, model()[0], L.MASKED), 2).double().exp()
            if not torch.equal(y, torch.stack([kept[who, s, m["passes"]] for s in seeds])):
                other.append(f"{os.path.basename(stem)} {who}")
    n = len(pairs) // 2
    P.say("finite", not broken, f"{n - len(broken)} of {n} parts have only finite numbers in policies, weights and readings {broken or ''}")
    P.say("the last weights", not other, f"{2 * n - len(other)} of {2 * n} (latest and averaged) give the policies kept after the last pass bit for bit {other or ''}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    dict(exact=T.exact, train=P.R.train, again=P.again, settings=settings, hold=hold, touch=touch, check=check)[what](*rest)
    print(f"cpu {time.process_time():.2f}")
    sys.exit(bool(P.FAILED))
