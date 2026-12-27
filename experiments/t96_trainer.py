"""Topic 45: topic 29's trainer (t29_learn.py) with one thing changed at a time, and more written down

    python t45_learn.py OUT.csv GAME.json SEEDS PASSES VARIANT [VARIANT ...]        (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)
    python t45_learn.py exact OUT.csv GAME.json PASSES KIND [KIND ...]              the exact update (rung 1) with other references

COPIED from research_notes/network-lag/learn.py in claude-scratch (analysis session, 2026-12-24), with `values` and `run` from exact.py beside it.
New here: `ref:ema` with `decay`, the guard for a game without a mixed infoset (or without any other), the command `exact`, and the last line
with the processor time. t45_tests.py shows that everything else gives the same rows bit for bit.
Topic 51 added `games` for noise:1, `alpha_end`, `share`, `share_end`, `fall`, `avg` and `avg_from`, and `learn` takes `kept_avg`, `start` and `end`. All of it is off
by default, and off it changes no number (t51_tests.py).
Topic 64 added `touch`, and `learn` takes `kept_seen`. The same holds for them (t64_tests.py).
Topic 54 added `last_copy`, `odd` and `width`, and `learn` takes `keep_at`. The same holds for them (t54_tests.py).
Batch 11's follow-up F14 added `turned` and `brake` (t64_trainer.py is otherwise unchanged). The same holds for them (b11_f14_tests.py).
Topic 96 added `tries`, `learn` takes `forced`, `kept_tries`, `kept_push` and `kept_weights`, and pass 0 can be kept, too (b11_f14_trainer.py is otherwise unchanged). The same holds for them (t96_tests.py).

A VARIANT is NAME=key:value,key:value. Keys, with what the lab's program does in brackets:
  kind    table | net | own (one input per infoset)                               [net]
  rate    learning rate at the start                                              [0.001, table 0.003333]
  end     share of it left at the last pass                                       [0.1]
  noise   1 = `games` sampled games a pass, 0 = the expected batch,               [1]
          2 = counts per leaf drawn directly (Poisson batch, binomial split into minibatches), `games` a pass
  noisy   all | mixed | others: where the sampled counts are used; the expected ones elsewhere   [all]
  games   for noise 1 and 2; it needn't divide by the number of minibatches       [50000]
  value   shared | table (a table of its own, trained as the lab's table)         [shared]
  layers  shared | apart (with `own`: a copy of the later layers per infoset) | players (one per player)     [shared]
  scale   each | common (Adam's second moment averaged over the policy table)     [each]
  norm    limit on the gradient's norm, 0 = none                                  [1]
  clip    PPO's clip, 0 = none                                                    [0.2]
  ref     own | exact (references of the exact run) | mean (mean policy of the last half of the period)     [own]
          | ema (the policy of the model with averaged weights: they start as the starting weights and become
            decay * themselves + (1 - decay) * the model's after each pass)
          | weights (part 2: the policy of the model with its mean weights over the last `window` passes of each period, all alike)
  decay   only for ref:ema                                                        [0.99]
  window  only for ref:weights                                                    [50]
  double  1 = double precision                                                    [0]
  alpha, every                                                                    [0.1, 100]
  share   uniform play over the legal actions in the reference: (1 - share) * copy + share * uniform, made anew from the raw copy in every pass     [0]
  alpha_end, share_end   what the pull and the share fall to                      [as alpha, share]
  fall    how many passes the fall takes, as in topic 49: pass 1 has the first value, pass `fall` and all after it the end value; in between the pull
          goes in a straight line and the share by a constant factor a pass       [0: no fall]
  avg     decay a pass of the weights averaged beside the network, 0 = none. Nothing in training sees them; their policy's level is one more column     [0]
  avg_from   the pass after which that average begins, as the weights of then; 0 = as the starting weights     [200]
  last_copy  no new copy of the reference after this pass; the one it has then stays to the end. 0 = no such limit     [0]
  width   of both hidden layers of a network                                      [64]
  touch   1 = only the games drawn are looked at, and in each minibatch only the places these games visit: the same sums with the zeros left out (t64_tests.py).  [0]
          Needs noise:1 and an ordinary table or network. The optimizer still steps through every number, as it does without
  tries   chance of a forced try at each visit to a place of `forced`; only with touch:1. See FORCED TRIES           [0]
  odd     share of a pass's games with an odd seat; only for noise 1 and noisy:all. See ODD OPPONENTS     [0]
  turned  SIZE x KL(reference with its share || policy) beside the usual pull                             [0]
  brake   SIZE x KL(policy || play at the pass's start)                                                   [0]
          Both stand inside PPO's fraction (divided by the spread of the advantages) and count a place by its visits, as in t79_learn.loss_of; with touch:1 over the places a minibatch visits
All seeds of a variant run side by side.

ODD OPPONENTS. In a share `odd` of a pass's games one seat plays (its policy + uniform play over the legal actions) / 2 at every decision, player 1 in half of
them and player 2 in the other half. They take the place of ordinary games. Only the other seat, which plays its policy, learns from such a game: the odd seat's
decisions count neither in the loss (gain, pull and value, and the number of decisions these are divided by) nor in the advantages' mean and spread. The other
seat's advantages and returns are those of the game as it was played. Each of the three kinds of games is shuffled on its own and dealt evenly over the minibatches, in every round.

FORCED TRIES (topic 96). `forced` is a list of slots (place * actions + move). At each visit of a pass's games to one of their places, whatever is played there, an extra game is played on from there with chance `tries`: the move is made, and
both seats go on by the pass's play. Its end is drawn from the ends whose way has this slot, by chance's part * the other seat's part * the seat's own chances after the move. Of this end only the one decision counts, by its usual credit (L.advantages
with the pass's values), not weighted back: it is added to the sum of credits, `up` or `down`, of the minibatch its game is in, in both rounds, and to nothing else: no visit, so not in what the loss divides by, no value, no pull, no spread.
The draws come from a generator of their own, two numbers a visit whatever the chance is, so the usual games are the same with and without.

A KIND is what the exact update (alpha 0.1, every 100) copies: last | mean (of the last 50 policies) | logs:DECAY | probs:DECAY (the averaged
log-probabilities or probabilities, which start as the uniform policy's and take 1 - DECAY of the new policy after each pass).
"""
import ctypes, math, os, sys, time, types
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40); torch.set_num_threads(1)
import t29_learn as L
BATCH, M = 50_000, L.MINIBATCHES
DEFAULTS = dict(kind="net", rate=None, end=0.1, noise=1, noisy="all", value="shared", layers="shared", games=50000, scale="each", norm=1.0, clip=0.2, ref="own", decay=0.99, window=50, double=0, alpha=0.1, every=100,
                share=0.0, alpha_end=None, share_end=None, fall=0, avg=0.0, avg_from=200, last_copy=0, width=64, odd=0.0, touch=0, turned=0.0, brake=0.0, tries=0.0)
TRY = 96_000                                                                # a run's generator of forced tries starts at TRY + its seed
COLUMNS = "game,variant,passes,seed,t,level,exact_at_mixed,exact_at_others,off_mixed,off_others,norm_bites,moved20,spread,step_mixed,seconds"


# ---------------------------------------------------------------- from exact.py


def values(game, policy, p):
    """q by slot for player p: counterfactual value and counterfactual reach of the infoset, under `policy`"""
    plan = game.plan(policy); n = game.NI * game.A
    w = game.chance * plan[game.last[1 - p]]
    out = []
    for pay in ((game.value if p == 0 else -game.value) * w, w):
        g = torch.zeros(n + 1, dtype=torch.float64); g.index_add_(0, game.last[p], pay)
        for level in reversed(game.levels):
            mine = level[game.player[level] == p]
            g.index_add_(0, game.before[mine], (g[:-1].view(game.NI, game.A)[mine] * policy[mine]).sum(1))
        out.append(g[:-1].view(game.NI, game.A).clone())
    reach = (out[1] * policy).sum(1, keepdim=True)
    return out[0] / reach.clamp_min(1e-300), reach[:, 0]


def run(game, eta=1., alpha=.1, every=100, passes=1000, keep=(), ref="last", decay=0.99, seen=None):
    """The exact update; `seen` gets (pass, policy after it, reference after it)"""
    pol = game.legal.double() / game.legal.sum(1, keepdim=True); copied = pol.clone(); kept = {}; lev = {}
    log = lambda x: x.clamp_min(1e-300).log()
    slow = log(pol) if ref == "logs" else pol.clone()
    for t in range(1, passes + 1):
        for p in (0, 1):
            q, _ = values(game, pol, p); m = game.player == p
            x = (log(pol) + eta * alpha * log(copied) + eta * q) / (1 + eta * alpha)
            x = torch.where(game.legal, x, -math.inf); new = torch.softmax(x, 1)
            pol = torch.where(m[:, None], new, pol)
        if ref == "mean":
            k = (t - 1) % every
            if k == every // 2: slow = torch.zeros_like(pol)
            if k >= every // 2: slow += pol / (every - every // 2)
        elif ref != "last": slow = decay * slow + (1 - decay) * (log(pol) if ref == "logs" else pol)
        if t % every == 0:
            copied = pol.clone() if ref == "last" else torch.softmax(torch.where(game.legal, slow, -math.inf), 1) if ref == "logs" else slow.clone()
        if t % 7 == 0 or t in keep or t % every == 0: lev[t] = game.nash_conv(pol)
        if t in keep: kept[t] = pol.clone()
        if seen is not None: seen.append((t, pol.clone(), copied.clone()))
    return pol, copied, lev, kept


# ---------------------------------------------------------------- from learn.py


def eased(o, t):
    """The pull and the share in pass t"""
    if not o["fall"]: return o["alpha"], o["share"]
    if t >= o["fall"]: return o["alpha_end"], o["share_end"]
    f = (t - 1) / (o["fall"] - 1)
    return o["alpha"] + (o["alpha_end"] - o["alpha"]) * f, o["share"] if o["share_end"] == o["share"] else o["share"] * (o["share_end"] / o["share"]) ** f


def with_share(game, copy, share):
    """The log of the copy (log-policies) with a share of uniform play over the legal actions"""
    uniform = game.legal.to(copy.dtype) / game.legal.sum(1, keepdim=True)
    return torch.where(game.legal, ((1 - share) * copy.exp() + share * uniform).log(), copy)


def loss_of(game, model, old, toward, spread, alpha, batch, turned, brake):
    """Each run's loss: L.loss_of's, and beside its pull the turned one and the brake. batch: what `sums` or `touched` gives. Without the two it is L.loss_of itself"""
    if turned is None and brake is None: return L.loss_of(game, model, old, toward, spread, alpha, *batch)
    logits, values = model(); visits = batch[2]
    loss = L.loss_of(game, lambda: (logits, values), old, toward, spread, alpha, *batch)
    logp = torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2)
    if turned is not None: loss = loss + turned * (visits * (toward.exp() * (toward - logp)).sum(2)).sum(1) / visits.sum(1) / spread
    if brake is not None: loss = loss + brake * (visits * (logp.exp() * (logp - old)).sum(2)).sum(1) / visits.sum(1) / spread
    return loss


def learn(game, seeds, passes, o, exact_policies, mixed, keep=None, kept_avg=None, start=None, end=None, keep_at=None, kept_seen=None, forced=None, kept_tries=None, kept_push=None, kept_weights=None):
    """forced: the slots that get forced tries, see FORCED TRIES; None = no such thing. kept_tries: a dict that gets after every pass how many every place got in it (runs x infosets, int16); kept_push: after the passes of keep_at the sum of
    their credits so far, by place (runs x infosets). kept_weights: a dict that gets the weights after the passes of keep_at, in the form `start` takes. With 0 in keep_at all of them but kept_tries get what there is before the first pass, too.
    kept_seen: a dict that gets after the same passes how often every place was visited so far in the games that were played (runs x infosets).
    keep: a dict that gets every run's policy after every 100th pass (runs x infosets x actions); kept_avg: the same for the averaged weights, once there are any.
    keep_at: the passes after which both get one, instead of every 100th.
    start: weights to begin with instead of the seeds' own, one tensor per parameter with the run as its first dimension. The optimizer and the average begin anew,
    and the first copy is the policy of these weights, as in topic 49's branches. The seeds still choose the games. end: a dict that gets the last weights
    (`weights`) and the averaged ones (`avg`), in the form `start` takes.
    With `avg` every row has one more entry at its end, the level of the averaged weights' policy, None before there are any"""
    R, table = len(seeds), o["kind"] == "table"
    some, rest = bool(mixed.any()), bool((~mixed).any())
    real = torch.float64 if o["double"] else torch.float32
    usual, L.WIDTH = L.WIDTH, o["width"]
    try: model = (L.Table if table else L.Network)(game, seeds)
    finally: L.WIDTH = usual
    if o["double"]: model.double(); game.final = game.final.double()
    else: game.final = game.final.float()
    if not table: model.x = model.x.to(real)
    if o["layers"] != "shared": model = Apart(model, game, torch.arange(game.NI) if o["layers"] == "apart" else game.player)
    apart = torch.nn.Parameter(torch.zeros(R, game.NI, dtype=real)) if o["value"] == "table" else None
    def forward():
        logits, v = model()
        return logits, v if apart is None else apart
    class Both:                                                            # what loss_of calls
        def __call__(self): return forward()
    both = Both()
    params = list(model.parameters())
    groups = [dict(params=params, lr=o["rate"], start=o["rate"])]
    if apart is not None: groups.append(dict(params=[apart], lr=0.003333, start=0.003333))
    everything = [p for g in groups for p in g["params"]]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in everything]
    L.CLIP = o["clip"] if o["clip"] else 1e9
    if start is not None:
        with torch.no_grad():
            for p, w in zip(everything, start, strict=True):
                if p.shape != w.shape: raise ValueError("start")
                p.copy_(w)
    draws = [torch.Generator().manual_seed(1000 + s) for s in seeds]
    alpha = torch.full((R,), o["alpha"], dtype=real)
    turned, brake = (torch.full((R,), o[k], dtype=real) if o[k] else None for k in ("turned", "brake"))
    reference = torch.log_softmax(torch.where(game.legal, 0.0, L.MASKED), 1).to(real).repeat(R, 1, 1)
    batch = o["games"] if o["noise"] == 1 else BATCH
    part = torch.arange(batch) * M // batch
    odd = min(batch // 2, int(o["odd"] * batch / 2 + 0.5))                 # games in which player 1 is the odd one, and as many with player 2
    seen = game
    if odd:                                                                 # counts are then by row (leaf and seat), not by leaf: the seats learn from different games
        seen = types.SimpleNamespace(NI=game.NI, A=game.A, d_leaf=game.d_row, d_slot=game.d_slot, d_infoset=game.d_infoset)
        kinds = [batch - 2 * odd, odd, odd]                                 # ordinary games, player 1 odd, player 2 odd
        part = torch.cat([torch.arange(c) * M // max(1, c) for c in kinds])
        uniform = game.legal.double() / game.legal.sum(1, keepdim=True)
        by_row = lambda n: torch.cat([n[0] + n[2], n[0] + n[1]])            # who learns: player 1 unless player 1 is odd, and so player 2
    keep_at = set(range(100, passes + 1, 100) if keep_at is None else keep_at)
    visited = torch.zeros(R, game.NI, dtype=torch.int64)
    if o["touch"]: which, full = torch.arange(R)[:, None], None if table else model.x
    if forced is not None:
        if not o["touch"]: raise ValueError("forced tries are for touch:1")
        forced, more = Forced(game, forced), [torch.Generator().manual_seed(TRY + s) for s in seeds]
        pushed = torch.zeros(R, game.NI, dtype=torch.float64)
    elif o["tries"]: raise ValueError("tries without places")
    def now():
        with torch.no_grad():
            logits, v = forward()
            return torch.log_softmax(torch.where(game.legal, logits, L.MASKED), 2), v.clone()
    def policy_with(weights):
        """The log-policy of the model with other weights; its own are put back"""
        with torch.no_grad():
            kept = [p.clone() for p in everything]
            for p, w in zip(everything, weights): p.copy_(w)
            x = now()[0]
            for p, w in zip(everything, kept): p.copy_(w)
        return x
    averaged = [p.detach().clone() for p in everything] if o["ref"] == "ema" else None
    if o["ref"] == "weights" and not 1 <= o["window"] <= o["every"]: raise ValueError("window")
    old, values = now(); plans = [game.plan(x) for x in old.double().exp()]
    if start is not None: reference = old.clone()
    beside = [p.detach().clone() for p in everything] if o["avg"] and o["avg_from"] == 0 else None
    if 0 in keep_at:
        if keep is not None: keep[0] = old.double().exp()
        if kept_seen is not None: kept_seen[0] = visited.clone()
        if kept_push is not None: kept_push[0] = pushed.clone()
        if kept_weights is not None: kept_weights[0] = [p.detach().clone() for p in everything]
    rows, steps, bites, moved, far = [], 0, torch.zeros(R), torch.zeros(R), torch.zeros(R)
    for t in range(1, passes + 1):
        for g in groups: g["lr"] = g["start"] * (1 - (1 - o["end"]) * (t - 1) / max(1, passes - 1))
        pull, share = eased(o, t)
        if o["fall"]: alpha = torch.full((R,), pull, dtype=real)
        toward = with_share(game, reference, share) if share else reference
        played = []
        if kept_tries is not None: kept_tries[t] = torch.zeros(R, game.NI, dtype=torch.int16)
        for r in range(R):
            chances = game.reach(plans[r])
            if o["touch"]:
                ends = chances.cumsum(0)
                leaves = torch.searchsorted(ends, torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
                drawn = Drawn(game, leaves); adv, ret = L.advantages(drawn, values[r])
                extra = None
                if forced is not None:
                    extra = forced.draw(game, drawn, plans[r], old[r].double().exp(), values[r], o["tries"], more[r])
                    pushed[r].index_add_(0, extra.place, extra.adv.double())
                    if kept_tries is not None: kept_tries[t][r] = torch.bincount(extra.place, minlength=game.NI).to(torch.int16)
                played.append((drawn, adv, ret, ((adv - adv.mean()) ** 2).mean().sqrt() + 1e-8, extra))
                visited[r] += torch.bincount(drawn.place, minlength=game.NI)
                continue
            adv, ret = L.advantages(game, values[r])
            if odd:
                own, loose = plans[r], game.plan((old[r].double().exp() + uniform) / 2); a, b = game.last
                ends = [(game.chance * x[a] * y[b]).cumsum(0) for x, y in ((own, own), (loose, own), (own, loose))]
                u = torch.rand(batch, dtype=torch.float64, generator=draws[r]).split(kinds)
                leaves = torch.cat([k * game.L + torch.searchsorted(e, x * e[-1], right=True).clamp_max(game.L - 1) for k, (e, x) in enumerate(zip(ends, u))])
                n = by_row(torch.bincount(leaves, minlength=3 * game.L).view(3, game.L).to(real))
            elif o["noise"] == 2: leaves, n = None, torch.poisson((chances * o["games"]).to(real), generator=draws[r])
            elif o["noise"]:
                ends = chances.cumsum(0)
                leaves = torch.searchsorted(ends, torch.rand(batch, dtype=torch.float64, generator=draws[r]) * ends[-1], right=True).clamp_max(game.L - 1)
                n = torch.bincount(leaves, minlength=game.L).to(real)
            else: leaves, n = None, (chances * BATCH).to(real)
            nd = n[seen.d_leaf]; mean = (nd * adv).sum() / nd.sum()
            if kept_seen is not None: visited[r] += torch.zeros(game.NI, dtype=torch.float64).index_add_(0, seen.d_infoset, nd.double()).round().long()
            played.append((leaves, adv, ret, ((nd * (adv - mean) ** 2).sum() / nd.sum()).sqrt() + 1e-8, n))
        spread = torch.stack([x[3] for x in played])
        whole = None if o["noise"] else [torch.stack(x, 1)[0] for x in zip(*[sums(game, adv, ret, n[:, None], real) for _, adv, ret, _, n in played])]
        for _ in range(2):
            if o["touch"]: minibatches = touched(game, played, [torch.randperm(batch, generator=d) for d in draws], part, real)
            elif o["noise"]:
                parts = []
                for r, (leaves, adv, ret, _, n) in enumerate(played):
                    if odd:
                        order = torch.cat([k + torch.randperm(c, generator=draws[r]) for k, c in zip((0, kinds[0], kinds[0] + odd), kinds)])
                        weight = by_row(torch.bincount(part + M * leaves[order], minlength=3 * M * game.L).view(3, game.L, M).to(real))
                    elif o["noise"] == 1:
                        order = torch.randperm(batch, generator=draws[r])
                        weight = torch.bincount(part + M * leaves[order], minlength=M * game.L).view(game.L, M).to(real)
                    else: weight = split(n, draws[r])
                    parts.append(sums(seen, adv, ret, weight, real))
                parts = [torch.stack(x, 1) for x in zip(*parts)]               # minibatch, run, slot or infoset
                if o["noisy"] != "all":
                    if whole is None: whole = [torch.stack(x, 1)[0] / M for x in zip(*[sums(game, adv, ret, (game.reach(plans[r]) * batch).to(real)[:, None], real) for r, (_, adv, ret, _, _) in enumerate(played)])]
                    here = mixed if o["noisy"] == "mixed" else ~mixed
                    parts = [torch.where(here.repeat_interleave(game.A) if x.shape[2] > game.NI else here, x, w) for x, w in zip(parts, whole)]
                minibatches = list(zip(*parts))
            else: minibatches = [whole] * M
            for minibatch in minibatches:
                if o["touch"]:                                             # the pinned loss, given only these places; every run has its own
                    at, *rest = minibatch
                    if not table: model.x = full[at]
                    def there():
                        if table: return model.logits[which, at], model.values[which, at]
                        return model()
                    loss = loss_of(types.SimpleNamespace(legal=game.legal[at]), there, old[which, at], toward[which, at], spread, alpha, rest, turned, brake)
                    if not table: model.x = full
                else: loss = loss_of(game, both, old, toward, spread, alpha, minibatch, turned, brake)
                grads = torch.autograd.grad(loss.sum(), everything)
                norm = sum((g.flatten(1) ** 2).sum(1) for g in grads).sqrt()
                shrink = (o["norm"] / (norm + 1e-6)).clamp_max(1.0) if o["norm"] else torch.ones(R, dtype=real)
                bites += shrink < 1; steps += 1
                with torch.no_grad():
                    k = 0
                    for g in groups:
                        for p in g["params"]:
                            m, v = moments[k]; d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1)); k += 1
                            m.mul_(0.9).add_(d, alpha=0.1); v.mul_(0.999).addcmul_(d, d, value=0.001)
                            w = v
                            if o["scale"] == "common" and p.dim() == 3: w = (v.sum((1, 2)) / game.legal.sum()).view(-1, 1, 1)
                            p.sub_(g["lr"] * (m / (1 - 0.9 ** steps)) / ((w / (1 - 0.999 ** steps)).sqrt() + 1e-8))
        before = old
        old, values = now()
        moved += ((old - before).exp() - 1).abs().masked_fill(~game.legal, 0).flatten(1).max(1).values > 0.2
        if some: far += (old.exp() - before.exp()).abs().amax(2)[:, mixed].mean(1)
        if o["ref"] == "mean":
            k = (t - 1) % o["every"]
            if k == o["every"] // 2: gathered = torch.zeros_like(old)
            if k >= o["every"] // 2: gathered += old.exp() / (o["every"] - o["every"] // 2)
        if averaged is not None:
            with torch.no_grad():
                for a, p in zip(averaged, everything): a.mul_(o["decay"]).add_(p, alpha=1 - o["decay"])
        if o["ref"] == "weights" and (k := (t - 1) % o["every"] - (o["every"] - o["window"])) >= 0:
            with torch.no_grad():
                if k == 0: total = [torch.zeros_like(p) for p in everything]
                for a, p in zip(total, everything): a.add_(p)
        if o["avg"] and t >= max(1, o["avg_from"]):
            with torch.no_grad():
                if beside is None: beside = [p.detach().clone() for p in everything]
                else:
                    for a, p in zip(beside, everything): a.mul_(o["avg"]).add_(p, alpha=1 - o["avg"])
        if t % o["every"] == 0 and not 0 < o["last_copy"] < t:
            if o["ref"] == "own": reference = old.clone()
            elif o["ref"] == "mean": reference = torch.where(game.legal, gathered.clamp_min(1e-30).log(), old)
            elif o["ref"] == "ema": reference = policy_with(averaged)
            elif o["ref"] == "weights": reference = policy_with([a / o["window"] for a in total])
            elif o["ref"] == "exact": reference = exact_policies[t].clamp_min(1e-30).log().to(real).repeat(R, 1, 1)
            else: raise ValueError(o["ref"])
        policies = old.double().exp(); plans = [game.plan(x) for x in policies]
        if keep is not None and t in keep_at: keep[t] = policies.clone()
        if kept_seen is not None and t in keep_at: kept_seen[t] = visited.clone()
        if kept_push is not None and t in keep_at: kept_push[t] = pushed.clone()
        if kept_weights is not None and t in keep_at: kept_weights[t] = [p.detach().clone() for p in everything]
        if beside is not None and (t % 7 == 0 or t % 100 == 0 or kept_avg is not None and t in keep_at):
            smooth = policy_with(beside).double().exp()
            if kept_avg is not None and t in keep_at: kept_avg[t] = smooth.clone()
        if t % 7 == 0 or t % 100 == 0:
            e = exact_policies[t]
            for r in range(R):
                x = policies[r]
                a, b = (torch.where(k[:, None], e, x) for k in (mixed, ~mixed))    # exact at the mixed infosets; exact at the others
                gap = (x - e).abs().amax(1)
                rows.append((seeds[r], t, game.nash_conv(x), game.nash_conv(a) if some else None, game.nash_conv(b), gap[mixed].max().item() if some else None, gap[~mixed].max().item() if rest else None,
                             (bites[r] / steps).item(), (moved[r] / t).item(), spread[r].item(), (far[r] / t).item() if some else None)
                            + ((game.nash_conv(smooth[r]) if beside is not None else None,) if o["avg"] else ()))
    if end is not None: end.update(weights=[p.detach().clone() for p in everything], avg=beside)
    return rows, policies


class Drawn:
    """The games drawn in one run's pass, one after the other, in the form L.advantages reads: rows are games for player 1, then for player 2"""

    def __init__(self, game, leaves):
        rows = torch.cat([leaves, leaves + game.L])
        self.infosets, self.valid, self.final = game.infosets[rows], game.valid[rows], game.final[rows]
        self.place = self.infosets[self.valid]                              # decision by decision, in the order of L.advantages
        self.action = game.slots[rows][self.valid] - game.A * self.place
        self.game = torch.arange(len(leaves)).repeat(2)[:, None].expand_as(self.valid)[self.valid]


class Forced:
    """Everything about the forced slots that doesn't change with the play: each slot's ends, one after the other, and the seat's own later slots on the way to them"""

    def __init__(self, game, slots):
        slots, none = torch.as_tensor(slots, dtype=torch.long), game.NI * game.A
        self.place, self.action = slots // game.A, slots % game.A
        if len(slots) != len(self.place.unique()) or not game.legal[self.place, self.action].all(): raise ValueError("forced")
        self.of_place = torch.full((game.NI,), -1).index_put_((self.place,), torch.arange(len(slots)))
        group = torch.full((none + 1,), -1).index_put_((slots,), torch.arange(len(slots)))[game.slots]      # by row and step: which forced slot this is, -1 = none
        row, step = (group >= 0).nonzero().T
        order = group[row, step].argsort(stable=True)
        self.row, self.step = row[order], step[order]
        self.group, self.leaf = group[self.row, self.step], self.row % game.L
        self.other = torch.where(self.row < game.L, game.last[1][self.leaf], game.last[0][self.leaf])      # the other seat's last slot: its plan is this seat's part in the way
        self.later = torch.where(torch.arange(game.slots.shape[1]) > self.step[:, None], game.slots[self.row], none)
        n = torch.bincount(self.group, minlength=len(slots))
        self.last = n.cumsum(0) - 1
        self.first = self.last - n + 1

    def draw(self, game, drawn, plan, policy, values, chance, generator):
        """The forced tries of one run's pass -> game (which of the pass's games), place, action, adv (the credit), leaf"""
        slot = self.of_place[drawn.place]
        at = (slot >= 0).nonzero()[:, 0]
        u = torch.rand(2, len(at), dtype=torch.float64, generator=generator)
        chosen = u[0] < chance
        at, u, slot = at[chosen], u[1][chosen], slot[at[chosen]]
        weight = game.chance[self.leaf] * plan[self.other] * torch.cat([policy.flatten(), torch.ones(1, dtype=torch.float64)])[self.later].prod(1)
        weight = weight / torch.zeros(len(self.first), dtype=torch.float64).index_add_(0, self.group, weight)[self.group].clamp_min(1e-300)      # each slot's add up to 1
        ends = weight.cumsum(0)
        low = torch.where(self.first > 0, ends[self.first - 1], 0.0)
        end = torch.searchsorted(ends, low[slot] + u * (ends[self.last] - low)[slot], right=True).clamp(self.first[slot], self.last[slot])
        rows, step = self.row[end], self.step[end]
        ways = types.SimpleNamespace(infosets=game.infosets[rows], valid=game.valid[rows], final=game.final[rows])
        here = torch.zeros_like(ways.valid).index_put_((torch.arange(len(rows)), step), torch.tensor(True))
        return types.SimpleNamespace(game=drawn.game[at], place=self.place[slot], action=self.action[slot], adv=L.advantages(ways, values)[0][here[ways.valid]], leaf=self.leaf[end])


def touched(game, played, orders, part, real):
    """The minibatches of one round: the places its games visit (runs x places, filled up with place 0 and counts of 0), then the four sums of `sums` for them alone. Forced tries go into the first two, in the minibatch of their game"""
    out = []
    for (drawn, adv, ret, _, extra), order in zip(played, orders):
        of = torch.empty_like(order); of[order] = part                      # the minibatch of every game, as part + M * leaves[order] has it
        key, slot = torch.unique(of[drawn.game] * game.NI + drawn.place, return_inverse=True)
        n = len(key); up = torch.zeros(2 * n * game.A, dtype=real).index_add_(0, slot * game.A + drawn.action + n * game.A * (adv < 0), adv)
        if extra is not None:
            at = torch.searchsorted(key, of[extra.game] * game.NI + extra.place)      # it is there: the game visits the place
            up.index_add_(0, at * game.A + extra.action + n * game.A * (extra.adv < 0), extra.adv)
        visits = torch.bincount(slot, minlength=n).to(real)
        out.append((key // game.NI, key % game.NI, up[:n * game.A].view(n, game.A), up[n * game.A:].view(n, game.A), visits, torch.zeros(n, dtype=real).index_add_(0, slot, ret)))
    sizes = [torch.bincount(x[0], minlength=M).tolist() for x in out]
    out = [[x.split(s) for x in run[1:]] for run, s in zip(out, sizes)]
    for m in range(M):
        most = max(s[m] for s in sizes)
        at, up, down, visits, returns = ([torch.cat([run[k][m], run[k][m].new_zeros(most - s[m], *run[k][m].shape[1:])]) for run, s in zip(out, sizes)] for k in range(5))
        yield torch.stack(at), torch.stack(up).flatten(1), torch.stack(down).flatten(1), torch.stack(visits), torch.stack(returns)


class Apart(torch.nn.Module):
    """The same network from the same start, with its own copy of everything after the first layer's weights for each group of infosets. Needs one input per infoset."""

    def __init__(self, net, game, group):
        super().__init__()
        self.group, groups = group, int(group.max()) + 1
        each = lambda x: torch.nn.Parameter(x.detach()[:, None].repeat(1, groups, *[1] * (x.dim() - 1)))
        self.first = torch.nn.Parameter(net.weights[0].detach().clone())
        self.weights = torch.nn.ParameterList(each(net.weights[k]) for k in (1, 2))
        self.biases = torch.nn.ParameterList(each(net.biases[k][:, 0]) for k in range(3))

    def forward(self):
        h = torch.nn.functional.gelu(self.first + self.biases[0][:, self.group])
        for k in (0, 1):
            h = torch.matmul(h[:, :, None], self.weights[k][:, self.group])[:, :, 0] + self.biases[k + 1][:, self.group]
            if k == 0: h = torch.nn.functional.gelu(h)
        return h[..., :-1], h[..., -1]


def split(n, draw):
    """Counts per leaf -> counts per leaf and minibatch"""
    left, parts = n.clone(), []
    for k in range(M, 1, -1):
        x = torch.binomial(left, torch.full_like(left, 1 / k), generator=draw); parts.append(x); left = left - x
    return torch.stack(parts + [left], 1)


def sums(game, adv, ret, weight, real):
    """The lab's `sums`, in the precision asked for"""
    if real == torch.float32: return L.sums(game, adv, ret, weight)
    w, m, slots = weight[game.d_leaf], weight.shape[1], game.NI * game.A
    signed = torch.zeros(2 * slots, m, dtype=real).index_add_(0, game.d_slot + slots * (adv < 0), w * adv[:, None])
    visits = torch.zeros(game.NI, m, dtype=real).index_add_(0, game.d_infoset, w)
    returns = torch.zeros(game.NI, m, dtype=real).index_add_(0, game.d_infoset, w * ret[:, None])
    return signed[:slots].T, signed[slots:].T, visits.T, returns.T


def mixed_infosets(game, policy):
    """Reached with some weight in the exact policy, and no action above 0.98 there"""
    plan = game.plan(policy); _, r0 = values(game, policy, 0); _, r1 = values(game, policy, 1)
    reach = torch.where(game.player == 0, r0, r1) * plan[game.before]
    return (policy.amax(1) < 0.98) & (reach > 0.001)


def options(text):
    """`NAME=key:value,...` -> the name and every setting"""
    label, _, more = text.partition("=")
    o = dict(DEFAULTS)
    for x in filter(None, more.split(",")):
        k, w = x.split(":"); o[k] = type(o[k])(w) if o[k] is not None else float(w)
    if o["rate"] is None: o["rate"] = 0.003333 if o["kind"] == "table" else 0.001
    for k in ("alpha", "share"):
        if o[k + "_end"] is None: o[k + "_end"] = o[k]
        elif not o["fall"]: raise ValueError(f"{k}_end needs fall")
    if not 0 <= o["share"] < 1 or not 0 <= o["share_end"] <= o["share"] or not 0 <= o["avg"] < 1: raise ValueError("share or avg")
    if not 0 <= o["odd"] <= 1 or o["odd"] and (o["noise"] != 1 or o["noisy"] != "all"): raise ValueError("odd is a share, for noise:1 and noisy:all")
    if o["last_copy"] < 0 or o["width"] < 1: raise ValueError("last_copy or width")
    if o["turned"] < 0 or o["brake"] < 0: raise ValueError("turned or brake")
    if not 0 <= o["tries"] <= 1 or o["tries"] and not o["touch"]: raise ValueError("tries is a chance, for touch:1")
    if o["touch"] and (o["noise"] != 1 or o["noisy"] != "all" or o["value"] != "shared" or o["layers"] != "shared" or o["odd"] or o["kind"] == "own"): raise ValueError("touch is for noise:1 and an ordinary table or network")
    return label, o


def main(out, path, seeds, passes, *variants):
    seeds = [int(s) for s in seeds.split(",")]; passes = int(passes)
    base = L.Game(path); name = os.path.basename(path)[:-5]
    marks = [t for t in range(1, passes + 1) if t % 7 == 0 or t % 100 == 0]
    exact = {}
    new = not os.path.exists(out)
    averages = any(options(v)[1]["avg"] for v in variants)                  # then the file has one more column, `average`
    columns = COLUMNS.replace(",seconds", ",average,seconds") if averages else COLUMNS
    if not new and open(out).readline().strip() != columns: raise ValueError("the file has other columns")
    with open(out, "a") as f:
        if new: f.write(columns + "\n")
        for v in variants:
            label, o = options(v)
            key = (o["alpha"], o["every"])
            if key not in exact:
                _, _, _, exact[key] = run(base, alpha=o["alpha"], every=o["every"], passes=passes, keep=set(marks))
            mixed = mixed_infosets(base, exact[key][marks[-1]])
            if v == variants[0]: print("mixed infosets:", mixed.nonzero()[:, 0].tolist(), flush=True)
            game = L.Game(path)
            if o["kind"] == "own": game.inputs = torch.eye(game.NI)
            start = time.process_time()
            rows, _ = learn(game, seeds, passes, o, exact[key], mixed)
            sec = (time.process_time() - start) / len(seeds)
            if averages and not o["avg"]: rows = [(*r, None) for r in rows]
            for r in rows: f.write(f"{name},{label},{passes}," + ",".join("" if x is None else f"{x:.6g}" for x in r) + f",{sec:.2f}\n")
            f.flush()
            fifth = [r for r in rows if r[1] > passes * 0.8 and r[1] % 7 == 0]
            each = [math.exp(sum(math.log(max(r[2], 1e-17)) for r in fifth if r[0] == s) / sum(r[0] == s for r in fifth)) for s in seeds]
            print(f"{label}: {sec:.1f} s a run; levels", " ".join(f"{x:.2e}" for x in each), f"mean {math.exp(sum(map(math.log, each)) / len(each)):.3e}", flush=True)


def main_exact(out, path, passes, *kinds):
    game, new = L.Game(path), not os.path.exists(out)
    with open(out, "a") as f:
        if new: f.write("game,reference,decay,passes,t,level\n")
        for kind in kinds:
            ref, _, decay = kind.partition(":")
            if ref not in ("last", "mean", "logs", "probs"): raise ValueError(kind)
            _, _, lev, _ = run(game, passes=int(passes), ref=ref, decay=float(decay or 0.99))
            for t, x in lev.items(): f.write(f"{os.path.basename(path)[:-5]},{ref},{decay},{passes},{t},{x:.10e}\n")


if __name__ == "__main__":
    (main_exact if sys.argv[1] == "exact" else main)(*sys.argv[2 if sys.argv[1] == "exact" else 1:])
    print(f"cpu {time.process_time():.2f}")
