"""The same replay the slow way, for testing f2new.py: every decision is a row of its own,
PyTorch works out the slopes, limits them and takes the steps. Shares no code with it.
Usage: slow_replay.py FOLDER ..."""
import array
import ctypes
import json
import math
import statistics
import sys

k = ctypes.windll.kernel32
k.GetCurrentProcess.restype = ctypes.c_void_p
k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x40)
k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(1 << 22))
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def one(folder):
    task = json.load(open(folder + "/task.json"))
    g = json.load(open(task["game"]))
    A = g["actions"]
    X = torch.tensor([[float(x) for x in row] for row in g["inputs"]])
    legal = torch.tensor([[a in l for a in range(A)] for l in g["legal"]])
    uniform = legal / legal.sum(1, keepdim=True)
    start = array.array("d", open(folder + "/start.f64", "rb").read())
    w, at = [], 0
    for _, shape in task["weights"]:
        n = math.prod(shape)
        w.append(torch.tensor(start[at:at + n]).reshape(shape).requires_grad_())
        at += n

    def net(x, mask):
        h = F.gelu(x @ w[0] + w[1])
        h = F.gelu(h @ w[2] + w[3])
        o = h @ w[4] + w[5]
        return F.log_softmax(o[:, :A].masked_fill(~mask, -1e30), 1), o[:, A]

    adam = torch.optim.Adam(w, lr=task["rate"], betas=(0.9, 0.999), eps=1e-8)
    rows = array.array("i", open(folder + "/games.i32", "rb").read())
    P, n = task["passes"], task["games"]
    copy = uniform
    after, log, clipped = array.array("d"), {k: [] for k in ("loss", "gain", "pull", "value", "norm", "spread")}, 0
    for p in range(P):
        for group in adam.param_groups:
            group["lr"] = task["rate"] * (1 - (1 - task["end"]) * p / max(P - 1, 1))
        with torch.no_grad():
            lp0, V0 = net(X, legal)
        V = V0.tolist()
        mixed = (1 - task["share"]) * copy + task["share"] * uniform
        spread = None
        for r in range(2):
            batch = [[] for _ in range(16)]
            for i in range(n):
                e, odd, m = rows[3 * ((p * 2 + r) * n + i):3 * ((p * 2 + r) * n + i) + 3]
                for who in (0, 1):
                    if odd == who + 1:
                        continue
                    way = g["own"][e][who]
                    later, nxt = 0.0, None
                    for s in reversed(way):
                        i_ = s // A
                        if nxt is None:
                            delta = (g["value"][e] if who == 0 else -g["value"][e]) - V[i_]
                        else:
                            delta = V[nxt] - V[i_]
                        later = delta + 0.95 * later
                        batch[m].append((i_, s % A, later, later + V[i_]))
                        nxt = i_
            if spread is None:
                spread = statistics.pstdev([d[2] for b in batch for d in b])
                log["spread"].append(spread)
                spread += 1e-8
            for b in batch:
                place = torch.tensor([d[0] for d in b])
                act = torch.tensor([d[1] for d in b])
                adv = torch.tensor([d[2] for d in b])
                goal = torch.tensor([d[3] for d in b])
                lp, v = net(X[place], legal[place])
                ratio = (lp - lp0[place]).gather(1, act[:, None])[:, 0].exp()
                clipped += int(((ratio < 0.8) | (ratio > 1.2)).sum())
                gain = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean() / spread
                q = mixed[place]
                kl = torch.where(legal[place], lp.exp() * (lp - torch.where(legal[place], q, 1.0).log()), 0.0).sum(1)
                pull = task["alpha"] * kl.mean() / spread
                value = 0.5 * ((v - goal) ** 2).mean()
                loss = gain + pull + value
                adam.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(w, 1.0)
                adam.step()
                for key, x in zip(("loss", "gain", "pull", "value", "norm"), (loss, gain, pull, value, norm)):
                    log[key].append(float(x))
        for x in w:
            after.extend(x.detach().reshape(-1).tolist())
        if (p + 1) % task["every"] == 0:
            with torch.no_grad():
                copy = net(X, legal)[0].exp() * legal
    new = array.array("d", open(folder + "/new-weights.f64", "rb").read())
    new_log = json.load(open(folder + "/new-steps.json"))
    assert len(new) == len(after)
    size = len(start)
    moved = max(abs(a - b) for a, b in zip(after[-size:], start))
    print(folder, f"decisions beyond the clip: {clipped}; norms {min(log['norm']):.3f} to {max(log['norm']):.3f}; "
          f"furthest a weight has moved {moved:.3f}")
    print("  largest difference in the weights after each pass:",
          " ".join(f"{max(abs(a - b) for a, b in zip(after[i:i + size], new[i:i + size])):.1e}"
                   for i in range(0, len(after), size)))
    print("  largest difference in", {k: f"{max(abs(a - b) for a, b in zip(log[k], new_log[k])):.1e}" for k in log},
          "lengths equal:", all(len(log[k]) == len(new_log[k]) for k in log))


for folder in sys.argv[1:]:
    one(folder)
