"""Topic 82: a small network of tokens and attention for liar's dice with four sides, several runs side by side            (Python with PyTorch: C:/Users/Sam/.venvs/t29-torch)

    Attention(game, seeds, layers=2, width=16)()        -> logits (run, place, move) and values (run, place), as t29_learn.py's Network; every weight has the run as its first dimension

THE BUILD. Ten tokens: the eight bids (count, face, already made), the own die, the field (seat). Each kind has its own input layer, each of the ten its own learned vector. Attention layers with the norm first, two heads, an inner layer
of twice the width with gelu, a last norm. A bid's logit: its token joined with the field's, one head for all bids. The call's logit and the value come from the field's token, the value through tanh times 1.2.
6,019 weights with two layers of width 16, 5,703 with one of width 20.
START: linear layers as torch.nn.Linear starts them, norms at 1 and 0, the ten vectors normal with 0.02 (as the bot's net.py), the last weights of both logit heads times 0.01 (as Network).

WHAT IT DOESN'T WORK OUT, because no loss can see it (t82_run.py test holds the outputs and gradients against PyTorch's own modules, which leave nothing out):
- Before the first layer there are only 22 different tokens (8 bids made or not, 4 dice, 2 seats), so its scores are 22 x 22 for all places together, and a place sums over the kinds it has.
- In the last layer only tokens that a head reads are renewed: the field's, and those of legal bids where there is a choice. The other logits stay 0: they are illegal, or alone.
- `only`: places that no game of a minibatch came to have weight 0 in its loss. They give 0 in that training step.
INSIDE, features come before tokens and tokens before places: sums over 8 or 16 features are slow in PyTorch when these lie side by side. Places are sorted by their highest bid, so that the places where a bid is legal are the first ones.
"""

import math

import torch
from torch.nn.functional import gelu

BIDS, SIDES, HEADS, KINDS, TOKENS, TOP = 8, 4, 2, 22, 10, 1.2


class Norm(torch.autograd.Function):
    """Layer norm over dimension 1 with its gain and shift. PyTorch's own is slow for many short rows"""

    @staticmethod
    def forward(ctx, x, gain, shift):
        x = x - x.mean(1, keepdim=True)
        by = (x * x).mean(1, keepdim=True).add_(1e-5).rsqrt_()
        x *= by
        ctx.save_for_backward(x, by, gain)
        return torch.addcmul(shift, x, gain)

    @staticmethod
    def backward(ctx, g):
        x, by, gain = ctx.saved_tensors
        down = g * gain
        return torch.addcmul(down - down.mean(1, keepdim=True), x, (down * x).mean(1, keepdim=True), value=-1).mul_(by), (g * x).sum(2, keepdim=True), g.sum(2, keepdim=True)


class Firsts(torch.autograd.Function):
    """x (..., places) -> for every bid the first `many` places of x, then x whole, joined. own: x has the tokens before the places, and each bid and the field take their own token's row"""

    @staticmethod
    def forward(ctx, x, many, own):
        ctx.many, ctx.own, ctx.shape = many, own, x.shape
        return torch.cat([*((x[:, :, b, :n] if own else x[..., :n]) for b, n in enumerate(many)), x[:, :, TOKENS - 1] if own else x], -1)

    @staticmethod
    def backward(ctx, g):
        parts = g.split([*ctx.many, ctx.shape[-1]], -1)
        if ctx.own:
            x = g.new_zeros(ctx.shape)
            x[:, :, TOKENS - 1] = parts[-1]
        else:
            x = parts[-1].clone()
        for b, (n, y) in enumerate(zip(ctx.many, parts)):
            if n:
                (x[:, :, b, :n] if ctx.own else x[..., :n]).add_(y)
        return x, None, None


class Attention(torch.nn.Module):
    def __init__(self, game, seeds, layers=2, width=16):
        super().__init__()
        self.layers, self.d, self.runs, self.NI, self.A = layers, width, len(seeds), game.NI, game.A
        assert layers in (1, 2)
        seat, die, made = game.inputs[:, 0].long(), game.inputs[:, 1:1 + SIDES], game.inputs[:, 1 + SIDES:].long()
        assert game.A == BIDS + 1 and made.shape[1] == BIDS and bool((die.sum(1) == 1).all()) and set(game.inputs.unique().tolist()) == {0.0, 1.0}
        self.kind = torch.cat([torch.arange(BIDS) + BIDS * made, 2 * BIDS + die.argmax(1, keepdim=True), 2 * BIDS + SIDES + seat[:, None]], 1)      # each place's ten tokens among the 22
        self.token = torch.tensor([*range(BIDS), *range(BIDS), *[BIDS] * SIDES, BIDS + 1, BIDS + 1])      # where a kind stands
        bid = torch.arange(2 * BIDS)
        count, face = torch.nn.functional.one_hot(bid % BIDS // SIDES, 2), torch.nn.functional.one_hot(bid % SIDES, SIDES)      # bids go by count, then by face
        self.bid = torch.cat([count, face, (bid >= BIDS).long()[:, None]], 1).float().T
        self.high = (made * torch.arange(1, BIDS + 1)).amax(1)              # the highest bid made, 0 for none; legal are the bids from there on, and the call after any bid
        assert torch.equal(game.legal, torch.cat([torch.arange(BIDS) >= self.high[:, None], self.high[:, None] > 0], 1))
        starts = [self.start(s) for s in seeds]
        self.shapes = {k: x.shape for k, x in starts[0].items()}
        self.all = torch.nn.Parameter(torch.stack([torch.cat([y.flatten() for y in x.values()]) for x in starts]))      # one tensor, run x weight: the trainer's Adam is then one piece of work and not 44
        self.everywhere = self.parts(torch.arange(game.NI))
        self.steps = []                                                     # the parts of the next training steps, by `only`

    def start(self, seed):
        torch.manual_seed(seed)
        d, w = self.d, {}

        def linear(name, a, b, times=1.0):
            x = torch.nn.Linear(a, b)
            w[name], w[name + "_0"] = x.weight.detach() * times, x.bias.detach()[:, None] * times

        def norm(name):
            w[name], w[name + "_0"] = torch.ones(d, 1), torch.zeros(d, 1)
        linear("bid", 2 + SIDES + 1, d)
        linear("die", SIDES, d)
        linear("field", 2, d)
        w["place"] = 0.02 * torch.randn(TOKENS, d).T
        for k in range(self.layers):
            norm(f"norm{k}")
            linear(f"qkv{k}", d, 3 * d)
            linear(f"out{k}", d, d)
            norm(f"inner{k}")
            linear(f"up{k}", d, 2 * d)
            linear(f"down{k}", 2 * d, d)
        norm("last")
        linear("bids", 2 * d, d)
        linear("bids_", d, 1, 0.01)
        linear("call", d, d)
        linear("call_", d, 1, 0.01)
        linear("value", d, d)
        linear("value_", d, 1)
        return w

    def named(self):
        """The weights by name, run x features out x features in"""
        return {k: x.view(self.runs, *s) for (k, s), x in zip(self.shapes.items(), self.all.split([s.numel() for s in self.shapes.values()], 1))}

    # ------------------------------------------------------------ which places and tokens are worked out

    def parts(self, places):
        """Everything about these places that doesn't depend on the weights"""
        high, order = self.high[places].sort(stable=True)
        places, n = places[order], len(places)
        many = (high[:, None] <= torch.arange(BIDS)).sum(0).tolist()        # for each bid the places where it is legal
        kind = self.kind[places].T                                          # token x place
        has = torch.zeros(KINDS, n).scatter_(0, kind, 1.0)
        which = torch.zeros(KINDS, TOKENS * n).scatter_(0, kind.reshape(1, -1), 1.0)
        return dict(places=places, n=n, many=many, has=has, which=which, reads=sum(many), call=slice(many[0], many[-1]),
                    slots=torch.cat([*(places[:m] * self.A + b for b, m in enumerate(many)), places[many[0]:many[-1]] * self.A + BIDS]))

    def only(self, visits):
        """visits: minibatch x place, all runs' added. The next training steps, one a minibatch, work out only places that were visited"""
        self.steps = [self.parts((v > 0).nonzero()[:, 0]) for v in visits]

    # ------------------------------------------------------------ the layers; everything is run x features x columns

    def linear(self, x, name, rows=slice(None)):
        return torch.baddbmm(self.w[name + "_0"][:, rows], self.w[name][:, rows], x)

    def norm(self, x, name):
        return Norm.apply(x, self.w[name], self.w[name + "_0"])

    def tokens(self):
        """The 22 different tokens as they enter the first layer"""
        w = self.w
        return torch.cat([torch.matmul(w["bid"], self.bid) + w["bid_0"], w["die"] + w["die_0"], w["field"] + w["field_0"]], 2) + w["place"].index_select(2, self.token)

    def inner(self, x, k):
        return x + self.linear(gelu(self.linear(self.norm(x, f"inner{k}"), f"up{k}")), f"down{k}")

    def first(self, x, at):
        """The first layer: for all ten tokens of every place, or, if it is the last one, for those that are read"""
        R, h, s, n = self.runs, HEADS, self.d // HEADS, at["n"]
        q, k, v = self.linear(self.norm(x, "norm0"), "qkv0").view(R, 3, h, s, KINDS).unbind(1)
        score = torch.matmul(q.transpose(2, 3), k) / math.sqrt(s)
        e = (score - score.detach().amax(3, keepdim=True)).exp()[:, :, None]      # run, head, 1, kind that looks, kind that is looked at
        each = torch.cat([e * v[:, :, :, None], e], 2)
        total = torch.matmul(each.view(R, -1, KINDS), at["has"]).view(R, h * (s + 1), KINDS, n)
        if self.layers == 1:                                                # a legal bid isn't made yet
            field = (total[:, :, -2:] * at["has"][-2:]).sum(2, keepdim=True)
            total = Firsts.apply(torch.cat([total[:, :, :TOKENS - 1], field], 2), at["many"], True)
            old = Firsts.apply(torch.matmul(x, at["which"]).view(R, self.d, TOKENS, n), at["many"], True)
        else:
            total = total * at["has"]
            bids, die, field = total[:, :, :2 * BIDS].view(R, -1, 2, BIDS, n).sum(2), total[:, :, 2 * BIDS:-2].sum(2, keepdim=True), total[:, :, -2:].sum(2, keepdim=True)
            total, old = torch.cat([bids, die, field], 2), torch.matmul(x, at["which"])
        total = total.view(R, h, s + 1, -1)
        return self.inner(old + self.linear((total[:, :, :s] / total[:, :, s:]).view(R, self.d, -1), "out0"), 0)

    def second(self, x, at):
        """The second layer, for the tokens that are read"""
        R, h, d, s, n = self.runs, HEADS, self.d, self.d // HEADS, at["n"]
        z = self.norm(x, "norm1")
        q = self.linear(Firsts.apply(z.view(R, d, TOKENS, n), at["many"], True), "qkv1", slice(0, d)).view(R, h, s, 1, -1)
        kv = Firsts.apply(self.linear(z, "qkv1", slice(d, None)).view(R, 2 * d, TOKENS, n), at["many"], False).view(R, 2, h, s, TOKENS, -1)
        share = torch.softmax((q * kv[:, 0]).sum(2, keepdim=True) / math.sqrt(s), 3)
        mixed = (share * kv[:, 1]).sum(3).view(R, d, -1)
        return self.inner(Firsts.apply(x.view(R, d, TOKENS, n), at["many"], True) + self.linear(mixed, "out1"), 1)

    def forward(self):
        at = self.steps.pop(0) if self.steps and torch.is_grad_enabled() else self.everywhere
        self.w = self.named()
        x = self.first(self.tokens(), at)
        if self.layers == 2:
            x = self.second(x, at)
        x, R = self.norm(x, "last"), self.runs
        bids, field = x[:, :, :at["reads"]], x[:, :, at["reads"]:]
        bid = self.linear(gelu(self.linear(torch.cat([bids, torch.cat([field[:, :, :m] for m in at["many"]], 2)], 1), "bids")), "bids_")
        call = self.linear(gelu(self.linear(field[:, :, at["call"]], "call")), "call_")
        value = TOP * torch.tanh(self.linear(gelu(self.linear(field, "value")), "value_"))
        logits = torch.zeros(R, self.NI * self.A).index_copy(1, at["slots"], torch.cat([bid, call], 2)[:, 0]).view(R, self.NI, self.A)
        return logits, torch.zeros(R, self.NI).index_copy(1, at["places"], value[:, 0])


def count(model):
    """Weights of one run"""
    return sum(p[0].numel() for p in model.parameters())


def by_torch(model, r):
    """Run r's network from PyTorch's own modules with the same weights, in double precision, nothing left out -> a function that gives logits (place, move), the illegal and the lone ones too, and values; and the modules' weights by name.
    The tests hold Attention against it"""
    w, d, F = {k: v[r].detach().double().clone() for k, v in model.named().items()}, model.d, torch.float64
    layers = [torch.nn.TransformerEncoderLayer(d, HEADS, 2 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True, dtype=F).train() for _ in range(model.layers)]      # `train`: the written-out way, not PyTorch's fast path
    modules = {k: torch.nn.Linear(s[1], s[0], dtype=F) for k, s in model.shapes.items() if k in ("bid", "die", "field", "bids", "bids_", "call", "call_", "value", "value_")} | dict(last=torch.nn.LayerNorm(d, dtype=F))
    for k, layer in enumerate(layers):
        modules |= {f"out{k}": layer.self_attn.out_proj, f"norm{k}": layer.norm1, f"inner{k}": layer.norm2, f"up{k}": layer.linear1, f"down{k}": layer.linear2}
    own = {name + end: getattr(m, what) for name, m in modules.items() for end, what in (("", "weight"), ("_0", "bias"))}
    own |= {f"qkv{k}{end}": getattr(layer.self_attn, "in_proj_" + what) for k, layer in enumerate(layers) for end, what in (("", "weight"), ("_0", "bias"))} | dict(place=torch.nn.Parameter(torch.zeros(TOKENS, d, dtype=F)))
    assert set(own) == set(w)
    with torch.no_grad():
        for name, p in own.items():
            p.copy_(w[name].T if name == "place" else w[name].view(p.shape))
    seat, die, made = model.kind[:, -1] - 2 * BIDS - SIDES, model.kind[:, BIDS] - 2 * BIDS, model.kind[:, :BIDS] >= BIDS
    facts = torch.tensor([[[float(b // SIDES == 0), float(b // SIDES == 1), *(float(b % SIDES == f) for f in range(SIDES)), float(row[b])] for b in range(BIDS)] for row in made.tolist()], dtype=F)      # from the plan's words
    one = lambda x, n: torch.nn.functional.one_hot(x, n).double()           # noqa: E731
    head = lambda x, name: modules[name + "_"](gelu(modules[name](x)))[..., 0]      # noqa: E731

    def run():
        x = torch.cat([modules["bid"](facts), modules["die"](one(die, SIDES))[:, None], modules["field"](one(seat, 2))[:, None]], 1) + own["place"]
        for layer in layers:
            x = layer(x)
        x = modules["last"](x)
        field = x[:, -1]
        return torch.cat([head(torch.cat([x[:, :BIDS], field[:, None].expand(-1, BIDS, -1)], 2), "bids"), head(field, "call")[:, None]], 1), TOP * torch.tanh(head(field, "value"))
    return run, own
