"""Batch 13's follow-ups, the coordinator's measures beside b12_lib's: a stored learner's own guesses, the credit it trains on, and its sight. Written from the learner's file format; checked against the kept play and, by `try` of the scripts that use it, against the known numbers."""
import io, json, math, pickle, zipfile
import numpy as np
import b12_lib as L


class _Read(pickle.Unpickler):
    """tensors of a torch.save file without torch"""
    def __init__(s, z): s.z = z; s.top = z.namelist()[0].split("/")[0]; super().__init__(io.BytesIO(z.read(s.top + "/data.pkl")))
    def persistent_load(s, p): return np.frombuffer(s.z.read(f"{s.top}/data/{p[2]}"), {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8"}[p[1] if isinstance(p[1], str) else p[1].__name__])
    def find_class(s, m, n):
        if n == "_rebuild_tensor_v2": return lambda d, o, size, step, *a: np.lib.stride_tricks.as_strided(d[o:], size, [k * d.itemsize for k in step]).copy()
        if n in ("FloatStorage", "DoubleStorage", "LongStorage"): return n
        if n == "OrderedDict": return dict
        raise ValueError(f"{m}.{n}")


def weights(stem, t): at = _Read(zipfile.ZipFile(stem + ".pt")).load()["at"]; return (at[t] if t in at else at[str(t)])["weights"]


ERF = np.vectorize(math.erf, otypes=[float])


def net(g, inputs, w, r):
    """play and guesses of run r: two layers of GELU, then the moves' logits and the value"""
    x = inputs
    for k in range(3):
        x = x @ w[k][r].astype(float) + w[k + 3][r].astype(float).reshape(1, -1)
        if k < 2: x = x * .5 * (1 + ERF(x / 2 ** .5))
    l = np.where(g.ok, x[:, :-1], -np.inf); l = np.exp(l - l.max(1, keepdims=True)); return l / l.sum(1, keepdims=True), x[:, -1]


def credit(g, q, V, lam):
    """expected credit of every move (before the guess at the place itself is taken off): lam of what follows, 1 - lam of the guess at the seat's next own place; the result where none follows"""
    c = g.chances(q); come = [x.prod(1) for x in c]; root = g.n * g.A; num, den = np.zeros(root + 1), np.zeros(root + 1)
    for p in (0, 1):
        w = g.way[p]; later = np.cumprod(np.concatenate([np.ones((g.N, 1)), c[p][:, :0:-1]], 1), 1)[:, ::-1]; aim = g.pay * (1 - 2 * p)
        for k in range(w.shape[1] - 1, -1, -1):
            z = g.luck * come[1 - p] * later[:, k]; num += np.bincount(w[:, k], z * aim, root + 1); den += np.bincount(w[:, k], z, root + 1); on = w[:, k] < root; aim = np.where(on, (1 - lam) * np.append(V, 0)[np.where(on, w[:, k] // g.A, g.n)] + lam * aim, aim)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)[:-1].reshape(g.n, g.A)


def sight(g, q, C):
    """of the clear leads (best move over the play there by more than 0.08, range 2): [hole, what the credit shows of it], share of the range; all, best move under 0.5%, to 10%, over 10%; and rms of the credit's error at moves played 10 to 50%"""
    W, vis = g.worths(q); i = np.arange(g.n); top = np.where(g.ok, W, -9).argmax(1); lead = W[i, top] - (W * q).sum(1); shown = C[i, top] - (C * q).sum(1); m = g.free & (lead > .08); p = q[i, top]
    parts = [[(vis * lead)[k].sum() / 2, (vis * shown)[k].sum() / 2] for k in (m, m & (p < .005), m & (p >= .005) & (p < .1), m & (p >= .1))]
    e = (C - (C * q).sum(1, keepdims=True)) - (W - (W * q).sum(1, keepdims=True)); k = g.ok & g.free[:, None] & (q >= .1) & (q <= .5); w = np.broadcast_to(vis[:, None], q.shape)[k]; return np.array(parts), (w @ e[k] ** 2 / w.sum()) ** .5


def look(g, path, stem, lam, passes, kept):
    """rows of sight for both runs of a part at the saved passes; the weights' play has to be the kept one"""
    x = np.array(json.load(open(path))["inputs"], float); out = []
    for t in passes:
        w = weights(stem, t)
        for r, s in enumerate((1, 2)):
            q, V = net(g, x, w, r); assert ("net", s, t) not in kept or abs(q - np.where(g.ok, kept["net", s, t], 0)).max() < 2e-5, (stem, t, s); S, off = sight(g, q, credit(g, q, V, lam)); out.append(dict(seed=s, t=t, off=off, **{n + a: S[k][z] for k, n in enumerate(("all", "u05", "mid", "over10")) for z, a in enumerate((" hole", " shown"))}))
    return out


def show(z):
    """pooled over bets and seeds"""
    u = z.mean(numeric_only=True); return "  ".join(f"{n} {u[n + ' shown'] / max(u[n + ' hole'], 1e-12):.2f} ({u[n + ' hole']:.4f})" for n in ("all", "u05", "mid", "over10")) + f" | unseen {u['all hole'] - u['all shown']:.4f} | credit off at 10 to 50% {(z.off ** 2).mean() ** .5:.4f}"
