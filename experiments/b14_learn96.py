"""Follow-up F28 of batch 14, topic 96's thin poker: the training, with PyTorch (C:/Users/Sam/.venvs/t29-torch). Run from its pinned copy in b14/bin/96/bin, by b14_run28.py. Prints no result

    python b14_learn96.py STEM JOB        t96_learn.py's `train` and STEM-steps.csv; the job is b14_core28.py's `job`. For the arm Scattered: the stored part once more, held against it; writes STEM.csv alone, the length of its steps

Beside it lie topic 96's pinned files as they are. Changed in this process, all in t45_learn.py (t96_trainer.py): `eased`, called once a pass, looks for STOP; `touched`, which deals the minibatches out, compares the weights before and after each one's step (the log: it only reads); and if the job names silent places,
  touched   also notes which places the minibatch has
  loss_of   is given logits that are constants at the silent places. The loss is the pinned one with the same numbers in it, the same divisor and the same part for the value; but gain and pull hand no gradient to the logits there
And if the job wants `larger_divider` (Hush), `learn` itself is the pinned one with the four lines of LINES changed, put in when the program starts: each step has two gradients at the same weights, the full one and the silenced one. The cap on the length comes from the full one and is
used for both. Adam's first memory takes the silenced one. There are two second memories, one of each; the divider is the larger of the two at every weight. (Both have the same correction for their age, so the larger one is the larger one after it, too.)
"""

import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
BIN = Path(__file__).resolve().parent
HOME = BIN.parents[2]                                                       # b14
import t96_core as K
K.HOME = BIN.parent                                                         # t96_learn.py takes the trainer from HOME/bin and makes sure of it
import t96_learn as T
import torch

N = T.N
usual, dealt, eased, plain = N.loss_of, N.touched, N.eased, N.learn
NOW = dict(silent=None, at=None, full=None, second=[])                      # by place: is it silent (None: no such thing); the places of the minibatch at work, runs x places; for Hush its loss without the silence, and the silenced gradient's second memory by group of weights
LOG = dict(on=False, model=None, t=None, rate=None, steps={})               # by pass its steps: (sum of squares over the weights, longest single one) by run, as the weights moved
LINES = (("grads = torch.autograd.grad(loss.sum(), everything)", "hushed, grads = two_gradients(loss, everything)"),      # from here on `grads` is the full one, as the lines after it have it
         ("d = grads[k] * shrink.view(-1, *[1] * (p.dim() - 1)); k += 1", "d, q = (x[k] * shrink.view(-1, *[1] * (p.dim() - 1)) for x in (grads, hushed)); k += 1"),
         ("m.mul_(0.9).add_(d, alpha=0.1); v.mul_(0.999).addcmul_(d, d, value=0.001)", "m.mul_(0.9).add_(q, alpha=0.1); v.mul_(0.999).addcmul_(d, d, value=0.001); u = silenced(k - 1, q)"),
         ("w = v\n", "w = torch.maximum(v, u)\n"))


def look(o, t):
    if (HOME / "STOP").exists():
        print(f"STOP is there: ended before pass {t}", flush=True)
        sys.exit(3)                                                         # the files are written after the last pass
    LOG.update(t=t, rate=o["rate"])
    return eased(o, t)


def touched(game, *rest):
    assert NOW["silent"] is None or len(NOW["silent"]) == game.NI
    for minibatch in dealt(game, *rest):
        NOW["at"] = minibatch[0]
        before = weights() if LOG["on"] else None
        yield minibatch                                                     # the trainer makes the step and then asks for the next one
        if LOG["on"]:
            x = (weights() - before).abs()
            LOG["steps"].setdefault(LOG["t"], []).append((x.square().mean(1), x.max(1).values))


class Network(T.L.Network):
    def __init__(self, *x):
        super().__init__(*x)
        LOG["model"] = self


def weights():
    """All of them in a row, by run; a copy"""
    return torch.cat([p.detach().flatten(1) for p in LOG["model"].parameters()], 1).double()


def lengths():
    """{pass: [(root mean square over all weights and the pass's steps, longest single one) by run]}, in units of the rate"""
    out = {}
    for t, steps in LOG["steps"].items():
        squares, longest = (torch.stack(x) for x in zip(*steps))
        assert len(steps) == 32
        out[t] = [(a / LOG["rate"], b / LOG["rate"]) for a, b in zip(squares.mean(0).sqrt().tolist(), longest.max(0).values.tolist())]
    return out


def write_lengths(path, job):
    rows = lengths()
    assert list(rows) == list(range(1, job["passes"] + 1)) and N.options(job["variant"])[1]["end"] == 1      # the rate stays
    with open(path + ".tmp", "w") as f:
        f.write("t,seed,rms,longest\n" + "".join(f"{t},{s},{rms:.6g},{longest:.6g}\n" for t, by in rows.items() for s, (rms, longest) in zip(job["seeds"], by)))
    os.replace(path + ".tmp", path)


def loss_of(game, model, *rest):
    if NOW["silent"] is None:
        return usual(game, model, *rest)

    logits, values = model()
    if N.learn is hush:
        NOW["full"] = usual(game, lambda: (logits, values), *rest)
    return usual(game, lambda: (torch.where(NOW["silent"][NOW["at"]][:, :, None], logits.detach(), logits), values), *rest)


def two_gradients(loss, everything):
    """The silenced one and the full one, from the same way through the network"""
    full = torch.autograd.grad(NOW["full"].sum(), everything, retain_graph=True)
    return torch.autograd.grad(loss.sum(), everything), full


def silenced(k, q):
    """The silenced gradient's second memory of the k-th group of weights, one step on"""
    if k == len(NOW["second"]):
        NOW["second"].append(torch.zeros_like(q))
    return NOW["second"][k].mul_(0.999).addcmul_(q, q, value=0.001)


def changed():
    """The pinned `learn` with LINES changed; it reads the pinned file's other functions, and ours, where that one does"""
    source, out = inspect.getsource(plain), {}
    for old, new in LINES:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    exec(compile(source, "learn of t45_learn.py, four lines changed", "exec"), N.__dict__, out)
    return out["learn"]


T.L.Network = Network
N.eased, N.touched, N.loss_of, N.two_gradients, N.silenced = look, touched, loss_of, two_gradients, silenced
hush = changed()


def silent(job):
    """None: no such thing; "outside": the places with a raise that aren't in the tenth; or a list"""
    if job["silent"] is None:
        return None
    m = json.load(open(job["marks"]))
    some = sorted(set(m["raise"]) - set(m["tenth"])) if job["silent"] == "outside" else job["silent"]
    return torch.zeros(K.PLACES, dtype=torch.bool).index_fill_(0, torch.tensor(some, dtype=torch.long), True)


def ready(job):
    assert not job["larger_divider"] or job["silent"] is not None and N.options(job["variant"])[1]["scale"] == "each"
    NOW.update(silent=silent(job), at=None, full=None, second=[])
    LOG.update(on=job["log"], model=None, t=None, rate=None, steps={})
    N.learn = hush if job["larger_divider"] else plain


def learn(job):
    """Every run and every test that trains goes through here or `train`"""
    ready(job)
    return T.learn(job)


def stored(job, kept):
    """What isn't the stored rival's bit for bit at the kept passes: play, visits, weights"""
    rival, out = job["rival"], []
    m = json.load(open(rival + ".json"))
    passes = list(dict.fromkeys(t for _, _, t in m["index"]))
    play, saved = T.V.policies(rival), torch.load(rival + ".pt")["at"]
    seen = torch.frombuffer(bytearray(open(rival + "-seen.i64", "rb").read()), dtype=torch.int64).view(len(passes), len(m["seeds"]), m["infosets"])
    for t in job["keep"]:
        out += [f"play at {t}"] if not all(torch.equal(kept["keep"][t][r], play["net", s, t]) for r, s in enumerate(job["seeds"])) else []
        out += [f"visits at {t}"] if not torch.equal(kept["kept_seen"][t], seen[passes.index(t)]) else []
        out += [f"weights at {t}"] if len(kept["kept_weights"][t]) != len(saved[t]["weights"]) or not all(torch.equal(a, b) for a, b in zip(kept["kept_weights"][t], saved[t]["weights"])) else []
    return out


def again(stem, job):
    """The stored part once more, for the length of its steps"""
    _, _, kept, _, _ = learn(job)
    off = stored(job, kept)
    assert not off and list(kept["keep"]) == job["keep"], f"not the stored part: {', '.join(off)}"
    print(f"the stored part bit for bit at passes {', '.join(map(str, job['keep']))}: play, visits, weights", flush=True)
    write_lengths(stem + ".csv", job)


def train(stem, text):
    job = json.loads(text)
    for path in (job["game"], job["marks"]):
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == job["sha"][os.path.basename(path)], f"{path} has changed"
    if job["arm"] == "Scattered":
        return again(stem, job)
    ready(job)
    T.train(stem, text)
    write_lengths(stem + "-steps.csv", job)
    m = json.load(open(stem + ".json")) | {k: job[k] for k in ("step", "rival", "differs")} | dict(silent=None if NOW["silent"] is None else int(NOW["silent"].sum()))
    with open(stem + ".json.tmp", "w") as f:
        json.dump(m, f)
    os.replace(stem + ".json.tmp", stem + ".json")


if __name__ == "__main__":
    assert len(sys.argv) == 3 and HOME.name == "b14", __doc__
    train(*sys.argv[1:])
    print(f"cpu {time.process_time():.2f}")
