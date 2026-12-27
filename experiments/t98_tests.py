"""Topic 98: tests of t98_run.py, on two of topic 72's games, some passes each            (C:/Users/Sam/.venvs/t29-torch; about 10 core-seconds, counted in t98/cpu.jsonl, on 20 under lock20)

    python t98_tests.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import t98_run as R

C, SAID = R.C, []


def say(what, ok):
    SAID.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)


def units(L):
    """The pull that reaches the loss, and the unit it is in: the loss times the spread is pull * KL - gain, and the gain is made of the file's payoffs as they are"""
    import torch
    N = L.T.N
    real, seen = N.L.loss_of, []

    def loss_of(*x):
        seen.append(x)
        return real(*x)

    for kind, seed in R.AGAIN:
        game = next(g for k, s, g in R.games() if (k, s) == (kind, seed))
        for arm, (player, pull, seeds, setting) in R.ARMS.items():
            seen.clear()
            N.L.loss_of = loss_of
            try:
                g, o, *_ = L.T.run(str(R.file(game)), list(seeds), R.PASSES, f"{arm}={setting}", 2)
            finally:
                N.L.loss_of = real
            _, model, old, toward, spread, alpha, up, down, visits, returns = seen[-1]
            pay = torch.equal(g.final, torch.cat([g.value, -g.value]).float()) and abs(float(g.value.max() - g.value.min()) - 2) < 1e-9
            other = torch.log_softmax(torch.where(g.legal, torch.randn(toward.shape, generator=torch.Generator().manual_seed(1)), N.L.MASKED), 2)      # a reference far enough away to be seen in single precision
            with torch.no_grad():
                a, b = (real(g, model, old, other, spread, x, up, down, visits, returns) for x in (alpha, 0 * alpha))
                logp = torch.log_softmax(torch.where(g.legal, model()[0], N.L.MASKED), 2).double()
                kl = (visits * (logp.exp() * (logp - other)).masked_fill(~g.legal, 0).sum(2)).sum(1) / visits.sum(1)
            found = ((a - b) * spread / kl).tolist()
            say(f"units {kind} {arm}: 2 passes of {len(seen)} steps, pull in the loss {', '.join(f'{x:.5f}' for x in found)} for {pull:g}, payoffs as in the file, range 2", pay and len(seen) == 64 and all(abs(x / pull - 1) < 1e-4 for x in found)
                and all(bool((x[5] == torch.tensor(pull, dtype=torch.float32)).all()) for x in seen))


def stopping(L):
    """STOP in the middle of a part: the program would end with 3, and nothing of the part is there; a part that is there isn't made again"""
    game = next(g for k, s, g in R.games() if (k, s) == R.AGAIN[0])
    home, between = C.HOME, L.between
    with tempfile.TemporaryDirectory(dir=home) as d:
        def later(o, t):
            if t == 5:
                (Path(d) / "STOP").touch()
            passes.append(t)
            return between(o, t)
        passes, C.HOME, L.between = [], Path(d), later
        out = Path(d) / "parts" / "x"
        try:
            R.train(L, game, out, f"S={R.ARMS['S'][3]}", (3, 4), 5, 55, stop=20)
            code = None
        except SystemExit as e:
            code = e.code
        finally:
            C.HOME, L.between = home, between
        say(f"STOP made in pass 5: ended in pass {passes[-1]} with code {code}, files of the part: {sorted(x.name for x in out.parent.iterdir()) or 'none'}", code == 3 and passes[-1] == 5 and not list(out.parent.iterdir()))
        R.with_end(out, ".csv").touch()
        n = len(passes)
        R.train(L, game, out, f"S={R.ARMS['S'][3]}", (3, 4), 5, 55, stop=20)
        say("a part that is there isn't trained again", len(passes) == n and R.with_end(out, ".csv").stat().st_size == 0)


def count():
    """Two programs that write 150 lines each into one count at the same time: none is lost"""
    with tempfile.TemporaryDirectory(dir=C.HOME) as d:
        code = ("import sys, json; sys.dont_write_bytecode = True; import t98_run as R; from pathlib import Path; R.C.HOME = Path(sys.argv[1])\n"
                "class J: noted = 0\nJ.seconds = lambda s: s.noted + 1\nR.C.JOB = J()\nfor _ in range(150): R.C.note('x')\nR.C.spent()")
        p = [subprocess.Popen([sys.executable, "-c", code, d], cwd=Path(__file__).parent, creationflags=C.IDLE, env=os.environ) for _ in range(2)]
        codes = [x.wait() for x in p]
        C.HOME, home = Path(d), C.HOME
        try:
            n = C.spent()
        finally:
            C.HOME = home
        say(f"two programs count at once: {n:.0f} of 300 lines there", codes == [0, 0] and n == 300)


def refusals():
    def ends(f, *x):
        try:
            f(*x)
        except SystemExit as e:
            return str(e.code)
    home = C.HOME
    with tempfile.TemporaryDirectory(dir=home) as d:
        C.HOME = Path(d)
        try:
            a = ends(R.run, "tables", 20)
            (Path(d) / "again").mkdir()
            (Path(d) / "again/holds").touch()
            b = ends(R.run, "nets", 20)
        finally:
            C.HOME = home
    say("no table before `again` holds, no network without GO", a == "first `again`" and b is not None and "GO" in b)
    most, C.MOST = C.MOST, C.spent() + 100
    held, C._held = C._held, False
    try:
        with C.lock(130):
            pass
        c = None
    except SystemExit as e:
        c = str(e.code)
    finally:
        C.MOST, C._held = most, held
    say("what wouldn't fit in the budget is refused", c is not None and "cross" in c)
    a, b = ({(s, k) for k, s, _ in R.games(core)} for core in R.CORES)
    say("the two halves share no game and are all 16", len(a) == len(b) == 8 and not a & b and len({x[0] for x in a | b}) == 16)


if __name__ == "__main__":
    R.on(20)
    C.begin("tests")
    L = R.trainer()
    with C.lock(20):
        refusals()
        count()
        units(L)
        stopping(L)
    print("all hold" if all(SAID) else "FAIL")
    sys.exit(not all(SAID))
