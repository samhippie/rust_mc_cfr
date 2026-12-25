"""Batch 6, follow-up F2, step 1: what the OLD trainer did in a few passes, written out so that a second program can be given the same start and the same games

    C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe experiments/f2_old_export.py [limit]

The pinned trainer (t45_learn.py and t29_learn.py in F:/claude-hdd-scratch/rust_mc_cfr-lab/t55/bin) runs unchanged; its calls of bincount, autograd.grad, L.Network, L.advantages and
L.loss_of are recorded. For two games, arms c and d, one pass (a copy every 100) and six passes (a copy after every second one), in double precision, in single, and with nothing in single at all (`-full`):
  HOME/replay/NAME/   task.json, start.f64, games.i32: all the new program gets (format: research_topics_6/f2-description.md in claude-scratch, section 7)
  HOME/old/NAME.f64   the weights after each pass, in the order of start.f64;  HOME/old/NAME.json: loss, its terms, the gradient's norm, the spread, and how often the clip was active
"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "F:/claude-hdd-scratch/rust_mc_cfr-lab/t55/bin"); os.environ.setdefault("T51_CORE", "22")
import torch
import t51_learn as V                                                       # idle priority, one thread, one logical processor
N, L = V.N, V.L
HOME, FILES = "F:/claude-hdd-scratch/rust_mc_cfr-lab/f2", "F:/claude-hdd-scratch/rust_mc_cfr-lab/t55"
GAMES, M = 49_880, L.MINIBATCHES
ARMS = {"c": dict(alpha=0.1, share=0.0, odd=0.0), "d": dict(alpha=0.045, share=0.05, odd=0.25)}
ORDER = [("W1", 0, 0), ("b1", 1, 0), ("W2", 0, 1), ("b2", 1, 1), ("W3", 0, 2), ("b3", 1, 2)]


def flat(net):
    return torch.cat([(net.weights if kind == 0 else net.biases)[k].detach()[0].double().flatten() for _, kind, k in ORDER])


def export(seed, arm, passes, every, double, full=False, games=GAMES, rate=0.001, label="", limit=1.0):
    """full: nothing at all in single precision. Even with `double:1` the old trainer rounds two things to single precision first and turns them into doubles then: the payoffs it reads
    (Game.final) and the logarithm of uniform play, the first copy. Here PyTorch's default is double, and the payoffs are the file's"""
    if full: torch.set_default_dtype(torch.float64)
    path = f"{FILES}/games/signal_seed_{seed}_ranks_5_cap_3_suits_1_rounds_2_independent_0.json"
    game, a = L.Game(path), ARMS[arm]
    if full: game.final = torch.cat([game.value, -game.value])
    name = f"{seed}-{arm}-{passes}" + label + ("-full" if full else "" if double else "-single")
    exact, mixed = V.read_exact(f"{FILES}/exact/{seed}.pt", V.H.name_of(path))
    nets, weights, rounds, steps, spreads = [], [], [], [], []
    old = dict(bincount=torch.bincount, grad=torch.autograd.grad, Network=L.Network, advantages=L.advantages, loss_of=L.loss_of)

    def network(*x):
        nets.append(old["Network"](*x)); return nets[-1]

    def advantages(*x):                                                     # called once at the start of a pass
        weights.append(flat(nets[0])); return old["advantages"](*x)

    def bincount(x, minlength=0):
        if minlength in (M * game.L, 3 * M * game.L):                       # one round's games: minibatch + 16 * (end + ends * who is odd)
            code = x // M
            rounds.append(torch.stack([code % game.L, code // game.L, x % M], 1).to(torch.int32))
        return old["bincount"](x, minlength=minlength)

    def loss_of(g, model, was, toward, spread, alpha, up, down, visits, returns):
        with torch.no_grad():
            logits, values = model()
            logp = torch.log_softmax(torch.where(g.legal, logits, L.MASKED), 2); ratio = (logp - was).exp().flatten(1); n = visits.sum(1)
            high, low = (up > 0) & (ratio > 1 + L.CLIP), (down < 0) & (ratio < 1 - L.CLIP)
            steps.append(dict(gain=(-(ratio.clamp_max(1 + L.CLIP) * up + ratio.clamp_min(1 - L.CLIP) * down).sum(1) / n / spread).item(),
                              pull=(alpha * (visits * (logp.exp() * (logp - toward)).sum(2)).sum(1) / n / spread).item(), clipped=int(high.sum() + low.sum()), played=int(((up > 0) | (down < 0)).sum())))
            if not spreads or spreads[-1] != spread.item(): spreads.append(spread.item())
        return old["loss_of"](g, model, was, toward, spread, alpha, up, down, visits, returns)

    def grad(loss, params, **k):
        g = old["grad"](loss, params, **k)
        steps[-1].update(loss=loss.item(), norm=sum((x ** 2).sum() for x in g).sqrt().item()); return g

    torch.bincount, torch.autograd.grad, L.Network, L.advantages, L.loss_of = bincount, grad, network, advantages, loss_of
    try:
        _, o = N.options(f"{arm}=alpha:{a['alpha']},share:{a['share']},odd:{a['odd']},games:{games},rate:{rate},norm:{limit},every:{every},double:{int(double)}")
        end = {}
        N.learn(game, [1], passes, o, exact, mixed, end=end)
    finally:
        torch.bincount, torch.autograd.grad, L.Network, L.advantages, L.loss_of = (old[k] for k in ("bincount", "grad", "Network", "advantages", "loss_of"))
        torch.set_default_dtype(torch.float32)
    weights.append(flat(nets[0]))
    assert len(weights) == passes + 1 and len(rounds) == 2 * passes and len(steps) == 2 * M * passes and len(spreads) == passes
    assert all((torch.sort(rounds[2 * t][:, 0] + game.L * rounds[2 * t][:, 1])[0] == torch.sort(rounds[2 * t + 1][:, 0] + game.L * rounds[2 * t + 1][:, 1])[0]).all() for t in range(passes)), "other games in round 2"
    folder = f"{HOME}/replay/{name}"
    os.makedirs(folder, exist_ok=True); os.makedirs(f"{HOME}/old", exist_ok=True)
    V.write(f"{folder}/start.f64", weights[0]); V.write(f"{HOME}/old/{name}.f64", torch.stack(weights[1:]))
    open(f"{folder}/games.i32", "wb").write(bytes(torch.stack(rounds).contiguous().view(torch.uint8).flatten().tolist()))
    shapes = [[n, list((nets[0].weights if kind == 0 else nets[0].biases)[k].shape[1:]) if kind == 0 else [nets[0].biases[k].shape[2]]] for n, kind, k in ORDER]
    json.dump(dict(game=path, alpha=a["alpha"], share=a["share"], every=every, passes=passes, games=games, rate=o["rate"], end=o["end"], weights=shapes), open(f"{folder}/task.json", "w"))
    json.dump(dict({k: [s[k] for s in steps] for k in steps[0]}, spread=spreads), open(f"{HOME}/old/{name}.json", "w"))
    by = [sum(s["clipped"] for s in steps[2 * M * t:2 * M * (t + 1)]) / sum(s["played"] for s in steps[2 * M * t:2 * M * (t + 1)]) for t in range(passes)]
    print(name, "rate", o["rate"], "clip active, share of the played moves by pass:", " ".join(f"{x:.1%}" for x in by), "| largest norm", f"{max(s['norm'] for s in steps):.2f}, over the limit in {sum(s['norm'] > limit for s in steps)} of {len(steps)} steps", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["limit"]:
        for seed in (72685, 40750): export(seed, "d", 12, 5, True, True, 800, 0.01, "-limit", 0.05)     # the gradient's norm never comes near the usual limit of 1 in these games
        sys.exit()
    for seed in (72685, 40750):
        for arm in "cd":
            for passes, every in ((1, 100), (6, 2)):
                for double, full in ((True, False), (False, False), (True, True)): export(seed, arm, passes, every, double, full)
