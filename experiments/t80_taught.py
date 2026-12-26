"""Topic 80, a look, only if width 256 doesn't reach 0.35: the same network of 64 units is taught the solution's play directly, not by self-play. Can it hold this game at all?

    python t80_taught.py solve [SECONDS] [FOLDER]        (cfr-lab)       draws of its own, solved for SECONDS core-seconds (180) -> t80/taught/aims.f32, solve.json
    python t80_taught.py teach [SECONDS] [FOLDER]        (t29-torch)     as many steps as fit, so that both together take SECONDS (300) -> net.pt, plays.f32, teach.json
    then `t80_read.py taught`

Fixed before any result (the plan, "After the first two runs", and the coordinator's words; what they leave open is marked *). AIM: the exact play at pull 0.010 after eight copies, t80_core.rest, without a share of
even play. DRAWS: a stream of their own, 256 at a time. LOSS: KL(aim || network), all 106 places of a draw alike. MINIBATCHES of 16 draws*, 1,696 rows, about as many as the trainer's 1,500; a new random order in
every round through the draws. The network, its start (seed 1*), Adam and the limit on the gradient's norm are the trainer's*, rate 0.001 falling to 0.0001 in a straight line. The number of steps is set before the first
one, from the time 300 steps on a copy take. READ are the last weights*, on the 256 test draws and on the first 256 it was taught on: if the second error is low and the first isn't, there were too few draws, and the look says
nothing about the network.
"""

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import t80_machine
from t80_machine import BIN, C, HOME

sys.path.insert(0, str(BIN))                                               # the pinned core, as the trainer's
import t80_core as G

PULL, CHUNK, BATCH, TRY, SPARE = 0.01, 256, 16, 300, 12                    # SPARE: seconds kept for reading, writing and the last answers


def solve(most, folder):
    import numpy as np
    turn, begun, n = C.Turn(), time.process_time(), 0
    folder.mkdir(parents=True, exist_ok=True)
    each = 6.0
    with open(folder / "aims.f32", "wb") as f:
        while time.process_time() - begun + 1.1 * each <= most:
            turn.piece(each)
            a = time.process_time()
            M = np.array(G.draws(CHUNK, "taught", n // CHUNK))
            f.write(G.rest(M, PULL)[-1].astype(np.float32).tobytes())
            n, each = n + CHUNK, time.process_time() - a
    turn.end()
    C.write(folder / "solve.json", json.dumps(dict(draws=n, seconds=time.process_time() - begun)))
    print(f"{n} draws solved in {time.process_time() - begun:.0f} core-seconds")


def teach(most, folder):
    import t80_run
    R, begun = t80_run.learner(), time.process_time()
    torch, L = R.torch, R.L
    solved = json.loads((folder / "solve.json").read_text())
    n, turn = solved["draws"], C.Turn()
    turn.piece(50)
    M = torch.tensor([m for k in range(n // CHUNK) for m in G.draws(CHUNK, "taught", k)], dtype=torch.float64)
    aim = torch.frombuffer(bytearray((folder / "aims.f32").read_bytes()), dtype=torch.float32).view(n, 2 * G.STATES, 4)
    x, legal = R.inputs(M).float().view(n, 2 * G.STATES, 24), R.THERE.reshape(1, -1, 4)
    net, order = R.T.Net(24, 4, 64, torch.float32), R.T.stream("t80", "taught", "order")

    def loss(w, k):
        z, _ = net(w, x[k].view(-1, 24))
        logp = torch.log_softmax(torch.where(legal, z.view(len(k), -1, 4), L.MASKED), 2)
        a = aim[k]
        return (a * (a.clamp_min(1e-30).log() - logp)).sum(2).mean()

    def steps(w, many, rate, draw, pause=False):
        m, v, left, course = torch.zeros_like(w), torch.zeros_like(w), [], []
        for t in range(1, many + 1):
            if not left:
                left = list(torch.randperm(n, generator=draw)[:n - n % BATCH].view(-1, BATCH))
            w.requires_grad_(True)
            e = loss(w, left.pop())
            g, = torch.autograd.grad(e, w)
            w.requires_grad_(False)
            g = g * (L.NORM / (g.norm() + 1e-6)).clamp_max(1.0)
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            w.sub_(rate(t) * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8))
            course.append(e.item())
            if pause and t % 500 == 0 and time.time() - turn.begun > 55:
                turn.end()
                turn.piece(30)
        return course
    steps(net.start(1), 20, lambda t: 1e-3, R.T.stream("t80", "taught", "warm up"))
    a = time.process_time()
    steps(net.start(1), TRY, lambda t: 1e-3, R.T.stream("t80", "taught", "try"))
    each = (time.process_time() - a) / TRY
    many = int((most - solved["seconds"] - (time.process_time() - begun) - SPARE) / each)
    print(f"{n} draws, {1e3 * each:.2f} ms a step: {many} steps, {many * BATCH / n:.0f} rounds through the draws", flush=True)
    w = net.start(1)
    course = steps(w, many, lambda t: 1e-3 * (1 - 0.9 * (t - 1) / max(1, many - 1)), order, pause=True)
    plays = []
    for D in (torch.tensor(G.draws(G.TEST, "test"), dtype=torch.float64), M[:CHUNK]):
        with torch.no_grad():
            z, _ = net(w, R.inputs(D).float().view(-1, 24))
        plays.append(torch.softmax(torch.where(R.THERE, z.double().view(-1, 2, G.STATES, 4), -torch.inf), 3).float())
    turn.end()
    (folder / "plays.f32").write_bytes(R.ctypes.string_at(torch.stack(plays).contiguous().data_ptr(), 4 * sum(p.numel() for p in plays)))
    R.save(str(folder / "net.pt"), dict(last=w))
    tenth = max(1, many // 10)
    C.write(folder / "teach.json", json.dumps(dict(draws=n, steps=many, batch=BATCH, ms=1e3 * each, seconds=time.process_time() - begun, solving=solved["seconds"], loss=[sum(course[k:k + tenth]) / tenth for k in range(0, tenth * 10, tenth)])))
    print(f"taught in {time.process_time() - begun:.0f} core-seconds, {time.process_time() - begun + solved['seconds']:.0f} with solving")


if __name__ == "__main__":
    what, *rest = sys.argv[1:] or [""]
    if what not in ("solve", "teach"):
        sys.exit(__doc__)
    folder = Path(rest[1]) if len(rest) > 1 else HOME / "taught"
    t80_machine.begin(f"taught {what}", tests=len(rest) > 1)
    dict(solve=solve, teach=teach)[what](float(rest[0]) if rest else dict(solve=180, teach=300)[what], folder)
