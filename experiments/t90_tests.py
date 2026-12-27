"""Topic 90: tests of t90_exact.py with PyTorch (C:/Users/Sam/.venvs/t29-torch), from the pinned copies in t90/bin. Compares for equality, prints no error of play. The other half, written another way, is t90_slow.py

    python t90_tests.py same BET        test 1: 200 passes without share and without errors against t84_trainer.run, bit for bit after every pass
    python t90_tests.py credit BET      test 3: the learner's own credit (t29_learn.advantages with the stored guesses), averaged over all ends with exact chances, less the true advantage
    python t90_tests.py cases BET       tests 2 and 4: plays, errors and misjudgments -> t90/tests/cases, for t90_slow.py
"""

import sys

sys.dont_write_bytecode = True
import t90_core as K
import t90_exact as E
import torch

T, L = E.T, E.L


def say(ok, text):
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)
    return bool(ok)


def same(bet):
    game, n = L.Game(K.game(bet)), 200
    seen = []
    T.run(game, alpha=K.ALPHA, every=K.EVERY, passes=n, seen=seen)
    ok = [t for t, _, _ in seen] == list(range(1, n + 1)) and not torch.equal(seen[0][1], seen[-1][1])
    nothing = torch.zeros(game.NI, dtype=torch.float64)
    out = []
    for what, more in (("no errors", {}), ("errors of 0, lambda 0", dict(e=nothing)), ("errors of 0, lambda 0.5", dict(e=nothing, lam=0.5))):
        kept = E.run(game, passes=n, share=0.0, keep=range(1, n + 1), **more)
        equal = [torch.equal(kept[t], pol) for t, pol, _ in seen]
        out.append(say(ok and all(equal) and len(equal) == n, f"1 same as t84_trainer.run on {bet}, share 0, {what}: {sum(equal)} of {n} passes bit for bit"))
    kept = E.run(game, passes=n, keep=(100, 200))                           # with the share: against the trainer's own with_share, one step at a time
    pol, copied = game.legal.double() / game.legal.sum(1, keepdim=True), None
    copied = pol.clone()
    for t in range(1, n + 1):
        toward = T.with_share(game, copied.clamp_min(1e-300).log(), K.SHARE)
        for p in (0, 1):
            q, _ = T.values(game, pol, p)
            x = torch.where(game.legal, (pol.clamp_min(1e-300).log() + K.ALPHA * toward + q) / (1 + K.ALPHA), -torch.inf)
            pol = torch.where((game.player == p)[:, None], torch.softmax(x, 1), pol)
        if t % K.EVERY == 0:
            copied = pol.clone()
            off = (pol - kept[t]).abs().max().item()
            out.append(say(off < 1e-11, f"1 with the share, reference by the trainer's with_share, pass {t}: largest difference {off:.1e}"))
    return all(out)


def credit(bet):
    game, out = L.Game(K.game(bet)), []
    game.final = torch.cat([game.value, -game.value])                       # t29_learn keeps the payoffs in single precision, which alone is 2e-8 off
    errs = E.read_errors(bet)
    many = (game.legal.sum(1) > 1)[:, None] & game.legal
    for s, (policy, guess) in zip(K.SEEDS, E.stored(game, bet)[0]):
        x = torch.cat([policy.flatten(), torch.ones(1, dtype=torch.float64)])[game.slots]      # ends for player 1, then for player 2, x own moves
        whole = x.prod(1)
        foe = torch.cat([whole[game.L:], whole[:game.L]])
        later = torch.stack([x[:, k + 1:].prod(1) for k in range(x.shape[1])], 1)
        w = (torch.cat([game.chance, game.chance]) * foe)[:, None] * later
        w = w[game.valid]
        den = torch.zeros(game.NI * game.A, dtype=torch.float64).index_add_(0, game.d_slot, w).view(game.NI, game.A)
        true = torch.zeros(game.NI, game.A, dtype=torch.float64)
        m = {lam: torch.zeros(game.NI, game.A, dtype=torch.float64) for lam in (0.0, 0.5, 0.95)}
        for p in (0, 1):
            q, reach = T.values(game, policy, p)
            true += q - torch.where(game.player == p, (q * policy).sum(1), 0.0)[:, None]
            for lam in m:
                m[lam] += E.misjudgment(game, policy, p, reach, errs[s]["e"], lam)
        for lam in m:
            L.LAMBDA = lam
            adv, _ = L.advantages(game, guess)
            assert L.LAMBDA == lam and adv.dtype == torch.float64
            mean = torch.zeros(game.NI * game.A, dtype=torch.float64).index_add_(0, game.d_slot, w * adv).view(game.NI, game.A) / den.clamp_min(1e-300)
            off = mean - true - m[lam]                                      # should be minus the place's own error, whatever the move
            a = (off + errs[s]["e"][:, None]).abs()[game.legal].max().item()
            centred = lambda y: y - (y * policy).sum(1, keepdim=True)       # noqa: E731
            b = (centred(mean - true) - centred(m[lam])).abs()[many].max().item()
            big = centred(m[lam]).abs()[many].max().item()
            out.append(say(max(a, b) < 1e-10 and big > 0.01, f"3 credit on {bet}, seed {s}, lambda {lam}: mean credit less true advantage against the misjudgment, less its play-weighted mean {b:.1e}; with the place's own error {a:.1e} (largest misjudgment {big:.2f})"))
    return all(out)


def cases(bet):
    game, errs = L.Game(K.game(bet)), E.read_errors(bet)
    first = E.stored(game, bet)[0][0][0]
    moved = E.run(game, passes=60, e=errs[2]["e"], lam=0.5, keep=(60,))[60]
    level = [0.1 * (game.player == p).double() for p in (0, 1)]
    names, data = [], []
    for name, policy, e, lams in (("stored play, its errors", first, errs[1]["e"], (0.0, 0.5, 0.9)), ("play after 60 passes with errors", moved, errs[2]["e"], (0.0, 0.5, 0.9)),
                                  ("stored play, 0.1 everywhere for player 1", first, level[0], (0.0, 0.5)), ("stored play, 0.1 everywhere for player 2", first, level[1], (0.0, 0.5))):
        for lam in lams:
            m = sum(E.misjudgment(game, policy, p, T.values(game, policy, p)[1], e, lam) for p in (0, 1))
            names.append((name, lam))
            data.append(torch.cat([policy, e[:, None], m], 1))
    E.write(K.HOME / "tests/cases", torch.stack(data), dict(bet=bet, cases=names, columns="play (3 moves), errors, misjudgment (3 moves)"))
    return True


if __name__ == "__main__":
    good = dict(same=same, credit=credit, cases=cases)[sys.argv[1]](sys.argv[2])
    sys.exit(not good)
