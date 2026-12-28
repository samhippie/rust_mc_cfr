"""Follow-up F31 of batch 15: tests (C:/Users/Sam/.venvs/t29-torch). Started by b15_f31_run.py under its lock, one section at a time. WHAT is f31s (the seven) or f31t (thin poker). Prints no error or level of a player

    python b15_f31_tests.py rivals WHAT       the jobs beside the stored rivals' files; with a rival's settings our way repeats it bit for bit up to pass 200, a hundred passes after the reference was renewed
    python b15_f31_tests.py reference WHAT    what the pull goes to, against a mix written out by hand, before, at and after a renewal; start and first games; the arms against their rivals before the first renewal; STOP
    python b15_f31_tests.py short WHAT STEM JOB      a short part made the whole way
    python b15_f31_tests.py check WHAT        what finished parts hold, beside their rivals
"""

import json
import math
import os
import pathlib
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"
SECTION, WHAT = (sys.argv + ["", ""])[1:3]
if SECTION in ("rivals", "reference"):
    sys.path.insert(0, f"{ROOT}b15-f31/bin/{dict(f31s='98', f31t='thin')[WHAT]}/bin")      # the pinned copies come first, from here on
import b15_f31_core as Q
import torch

FAILED = []
HUNDREDS = list(range(100, 1001, 100))
KEPT = dict(f31s=HUNDREDS, f31t=sorted(HUNDREDS + [460, 480, 960, 980]))
WANT = dict(A=dict(alpha=0.1, alpha_end=0.1, share=0.0, share_end=0.0), B=dict(alpha=0.045, alpha_end=0.045, share=0.2, share_end=0.2))      # from the plan, by hand


def say(name, ok, text):
    FAILED.append(name) if not ok else None
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)


def meta(stem):
    return json.load(open(f"{stem}.json"))


def policies(stem, m=None):
    """{(who, seed, pass): policy}"""
    m = m or meta(stem)
    x = torch.frombuffer(bytearray(open(f"{stem}.f64", "rb").read()), dtype=torch.float64).view(len(m["index"]), m["infosets"], m["actions"])
    return {(w, s, t): p for (w, s, t), p in zip(m["index"], x)}


def visits(stem, m):
    kept = [t for w, s, t in m["index"] if w == "net" and s == m["index"][0][1]]
    return dict(zip(kept, torch.frombuffer(bytearray(open(f"{stem}-seen.i64", "rb").read()), dtype=torch.int64).view(len(kept), -1, m["infosets"])))


# ---------------------------------------------------------------- with the pinned trainer


class Ended(Exception):
    pass


def until(job, variant, last, keep_at=None):
    """Our `train` with this variant, on the schedule of 1,000 passes, ended after pass `last` -> what the trainer had kept"""
    got, real, eased = {}, B.N.learn, B.N.eased

    def learn(*a, **k):
        got.update(net=a[6], avg=a[7], seen=k.get("kept_seen"))
        return real(*a, **k | (dict(keep_at=keep_at) if keep_at else {}))

    def end(o, t):
        if t > last:
            raise Ended
        return eased(o, t)
    B.N.learn, B.N.eased = learn, end
    try:
        with tempfile.TemporaryDirectory(dir=Q.HOME / "tests") as d:
            B.train(Q.text(pathlib.Path(d) / "x"), json.dumps(job | dict(variant=variant)))
    except Ended:
        return got
    finally:
        B.N.learn, B.N.eased = real, eased
    raise AssertionError("it went on to the end")


def rivals():
    bad = []
    for p in Q.parts(WHAT):
        j, no = p["job"], []
        m, o = meta(j["rival"]), B.N.options(j["variant"])[1]
        old = m["settings"] | (dict(turned=0.0, brake=0.0) if WHAT == "f31t" and "turned" not in m["settings"] else {})
        no += ["settings"] if o != old | WANT[j["arm"]] else []
        no += ["the rival's pull or share"] if (old["alpha"], old["share"], old["share_end"], old["fall"]) != (WANT[j["arm"]]["alpha"], 0.05, 0.05, 0) else []
        no += ["passes or seeds"] if m["passes"] != j["passes"] or [x[1] for x in m["index"][:2]] != j["seeds"] else []
        no += ["kept passes"] if m["index"] != [[w, s, t] for w in ("net", "avg") for t in KEPT[WHAT] if w == "net" or t >= 200 for s in j["seeds"]] else []
        no += ["game"] if (json.load(open(j["file"]))["game"] if WHAT == "f31s" else os.path.basename(j["file"])[:-5]) != m["game"] else []
        bad += [f"{p['stem'].name}: {', '.join(no)}"] if no else []
    say("the jobs", not bad, f"{len(Q.parts(WHAT))} parts have their stored rivals' game, seeds, passes, kept passes and settings but for the share: A pull 0.1 and share 0 (rival 0.05), B pull 0.045 and share 0.2 (rival 0.05), both to the end" + (f" NOT: {bad}" if bad else ""))
    for game, arm in dict(f31s=((("K3", 67190), "S"), (("D3", 71988), "P")), f31t=(("1-1", "P"), ("3-3", "S")))[WHAT]:
        job, stem = Q.job(WHAT, game, "A" if arm == "S" else "B"), Q.text(Q.rival(WHAT, game, arm))
        assert job["rival"] == stem
        m = meta(stem)
        got, old = until(job, m["variant"], 200), policies(stem, m)
        same = {f"{w} {t}": all(torch.equal(got[w][t][r], old[w, s, t]) for r, s in enumerate(job["seeds"])) for w, t in (("net", 100), ("net", 200), ("avg", 200))}
        if WHAT == "f31t":
            same |= {f"visits {t}": torch.equal(got["seen"][t], visits(stem, m)[t]) for t in (100, 200)}
        say("bit for bit", all(same.values()) and set(got["net"]) == {100, 200}, f"{os.path.relpath(stem, ROOT)} through our way, both seeds: " + (f"play at passes 100 and 200 of 1,000 and of the averaged weights at 200{', and the visits,' if WHAT == 'f31t' else ''} are the stored ones" if all(same.values()) else f"NOT the stored ones: {same}"))


def watched(job, variant, last):
    """The first loss of every pass: weights, places, play now, reference, pull and the counts"""
    seen, inner, dealt, at, t = {}, B.L.loss_of, getattr(B.N, "touched", None), [None], [0]
    eased = B.N.eased

    def loss(game, model, old, toward, spread, alpha, *batch):
        if t[0] not in seen:
            seen[t[0]] = dict(old=old.clone(), toward=toward.clone(), alpha=alpha.tolist(), batch=[x.clone() for x in batch], at=at[0], weights=None if t[0] > 1 else [x.clone() for x in model()])
        return inner(game, model, old, toward, spread, alpha, *batch)

    def touched(*a):
        for x in dealt(*a):
            at[0] = x[0]
            yield x

    def count(o, n):
        t[0] = n
        return eased(o, n)
    B.L.loss_of, B.N.eased = loss, count
    if dealt:
        B.N.touched = touched
    try:
        return seen, until(job, variant, last, list(range(1, last + 1)))["net"]
    finally:
        B.L.loss_of, B.N.eased = inner, eased
        if dealt:
            B.N.touched = dealt


def reference():
    game = dict(f31s=("K3", 67190), f31t="1-1")[WHAT]
    of = {"A": Q.job(WHAT, game, "A"), "B": Q.job(WHAT, game, "B")}
    of |= {"S": of["A"] | dict(variant=meta(of["A"]["rival"])["variant"]), "P": of["B"] | dict(variant=meta(of["B"]["rival"])["variant"])}
    share = dict(A=0.0, B=0.2, S=0.05, P=0.05)
    runs = {a: watched(j, j["variant"] + ",every:3", 5) for a, j in of.items()}
    one = runs["S"][0][1]
    same = all(all(torch.equal(x, y) for k in ("weights", "batch", "old") for x, y in zip(r[0][1][k], one[k])) for r in runs.values())
    pulls = {a: r[0][1]["alpha"] for a, r in runs.items()} == {a: torch.tensor([p] * 2).tolist() for a, p in dict(A=0.1, S=0.1, B=0.045, P=0.045).items()} and all(x["alpha"] == r[0][1]["alpha"] for r in runs.values() for x in r[0].values())
    say("the start", same and pulls, "arms and rivals begin with the same outputs and the same counts of pass 1's games, bit for bit; the loss gets pull 0.1 in A and S and 0.045 in B and P in every pass")
    legal = B.NOW["game"].legal
    even, off, off_later, exact, moved = legal.double() / legal.sum(1, keepdim=True), {}, {}, True, True

    def pick(x, at):
        return x if at is None else torch.stack([x[r][at[r]] for r in (0, 1)])
    for a, (seen, keep) in runs.items():
        for t, x in seen.items():
            at = x["at"]
            here, l = pick(even.expand(2, -1, -1), at), pick(legal.expand(2, -1, -1), at)
            copy = here if t <= 3 else pick(keep[3], at)
            mix = copy if share[a] == 0 or t <= 3 else torch.stack([(1 - share[a]) * copy[r] + share[a] * here[r] for r in (0, 1)])
            gap = (torch.where(l, x["toward"].double().exp(), 0.0) - mix).abs().max().item()
            (off if t <= 3 else off_later)[a] = max((off if t <= 3 else off_later).get(a, 0), gap)
            if t == 4 and a == "A":
                exact &= torch.equal(torch.where(l, x["toward"], 0.0), torch.where(l, x["old"], 0.0))
            if t == 5:
                moved &= (torch.where(l, x["old"].double().exp(), 0.0) - copy).abs().max().item() > 1e-4
    low = {a: min(torch.where(pick(legal.expand(2, -1, -1), x["at"]), x["toward"].double().exp(), 1.0).min().item() for t, x in r[0].items() if t > 3) for a, r in runs.items()}
    floor = 0.2 / legal.sum(1).max().item()
    say("the reference", max(off.values()) < 1e-6 and max(off_later.values()) < 1e-6 and exact and moved and low["B"] >= floor - 1e-6,
        f"renewed after pass 3 instead of 100, first minibatch of passes 1 to 5: up to pass 3 even play in all four (off by at most {max(off.values()):.0e}); then the play kept after pass 3, for A as it is (in pass 4 bit for bit the play the ratio is taken to), for B with 20% and for S and P with 5% even play, mixed by hand (off by at most {max(off_later.values()):.0e}); in "
        f"pass 5 it is still that copy, the play has moved on. No move's part in B's reference is under {floor:.3f}")
    gaps = {}
    for a, r in (("A", "S"), ("B", "P")):
        x, y = (watched(of[k], of[k]["variant"] + ",double:1", 3)[1] for k in (a, r))
        gaps[a] = max((x[t] - y[t]).abs().max().item() for t in (1, 2, 3))
    say("before the first renewal", max(gaps.values()) < 1e-9, f"in double precision three passes of A are S's and three of B are P's but for rounding (chances off by at most {max(gaps.values()):.0e}): up to pass 100 the share makes no difference")
    home, eased = B.HOME, B.N.eased
    with tempfile.TemporaryDirectory(dir=Q.HOME / "tests") as d:
        passes, code = [], None

        def later(o, t):
            passes.append(t)
            (pathlib.Path(d) / "STOP").touch() if t == 3 else None
            return eased(o, t)
        real = home.resolve() == Q.HOME.resolve()
        B.HOME, B.N.eased = pathlib.Path(d), later
        try:
            B.train(Q.text(pathlib.Path(d) / "x"), json.dumps(of["A"] | dict(passes=20)))
        except SystemExit as e:
            code = e.code
        finally:
            B.HOME, B.N.eased = home, eased
        left = sorted(x.name for x in pathlib.Path(d).iterdir())
    say("STOP, and no error", real and code == 3 and passes == [1, 2, 3] and left == ["STOP"] and math.isnan(B.NOW["game"].nash_conv(None)), f"STOP made at the beginning of pass 3: ended there with code {code} and no file; the trainer's look at a player's error gives nan")


# ---------------------------------------------------------------- made parts


def played(weights, x, legal):
    """The play of these weights: two layers of GELU, then the moves' logits"""
    w, b = weights[:3], weights[3:]
    for k in range(3):
        x = torch.matmul(x, w[k]) + b[k]
        x = torch.nn.functional.gelu(x) if k < 2 else x
    return torch.where(legal, x[..., :-1], torch.tensor(-1e9)).softmax(2).double()


def faults(stem, j):
    """-> what is wrong with a part, its largest gap to the rival's chances at pass 100"""
    ends, stem = Q.ends(Q.K.FAMILY[WHAT]), Q.text(stem)
    if missing := [e for e in ends if not os.path.exists(stem + e)]:
        return [f"missing {', '.join(missing)}"], None
    m, g, out = meta(stem), json.load(open(j["file"])), []
    out += [k for k in ("arm", "rival", "differs", "file", "variant", "passes") if m[k] != j[k]]
    o, begun = m["settings"], 200 if j["passes"] == 1000 else 50
    out += ["settings"] if {k: o[k] for k in WANT[j["arm"]]} != WANT[j["arm"]] or {k: v for k, v in (meta(j["rival"])["settings"] | WANT[j["arm"]] | dict(avg_from=begun)).items() if o.get(k) != v} else []
    want = [[w, s, t] for w in ("net", "avg") for t in KEPT[WHAT] if t <= j["passes"] and (w == "net" or t >= begun) for s in j["seeds"]]
    if m["index"] != want or os.path.getsize(stem + ".f64") != 8 * len(want) * m["infosets"] * m["actions"]:
        return [*out, "kept passes or size"], None
    legal = torch.zeros(m["infosets"], m["actions"], dtype=torch.bool)
    for i, moves in enumerate(g["legal"]):
        legal[i, moves] = True
    new = policies(stem, m)
    x = torch.stack(list(new.values()))
    out += ["not finite, or not chances that add up to 1"] if not x.isfinite().all() or (x < 0).any() or (x[:, ~legal] != 0).any() or (x.sum(2) - 1).abs().max() > 1e-5 else []
    end = torch.load(stem + ".pt")
    inputs = torch.tensor(g["inputs"], dtype=torch.float32)
    for who, k in (("net", "weights"), ("avg", "avg")):
        y = played(end[k], inputs, legal)
        out += [f".pt, {k}"] if not all(z.isfinite().all() for z in end[k]) or max((y[r] - new[who, s, j["passes"]]).abs().max().item() for r, s in enumerate(j["seeds"])) > 1e-6 else []
    if WHAT == "f31t":
        first = torch.tensor([b < 0 for b in g["before"]])
        out += ["games a pass"] if not all((n[:, first].sum(1) == 2 * 2000 * t).all() for t, n in visits(stem, m).items()) else []
    with open(stem + ".csv") as f:
        head = f.readline().strip().split(",")
        rows = [dict(zip(head, r.strip().split(","))) for r in f]
    out += [".csv"] if len(rows) != 2 * len({t for t in range(1, j["passes"] + 1) if t % 7 == 0 or t % 100 == 0}) or any(r[k] not in ("nan", "") for r in rows for k in ("level", "average", "exact_at_mixed", "exact_at_others") if k in r) else []
    old = policies(j["rival"])
    if j["passes"] == 1000:
        out += ["the rival's play at the end"] if any(torch.equal(new["net", s, 1000], old["net", s, 1000]) for s in j["seeds"]) else []
    return out, max((new["net", s, 100] - old["net", s, 100]).abs().max().item() for s in j["seeds"])


HOLDS = "whole and finite, with the plan's settings, kept passes and game, chances that add up to 1, weights that give the play kept after the last pass (latest and averaged), and no error written"


def short():
    out, _ = faults(Q.HOME / "tests" / sys.argv[3], json.loads(sys.argv[4]))
    say("the whole way", not out, f"{sys.argv[3]}, 100 passes: {HOLDS}" + (f" NOT: {out}" if out else ""))


def check():
    bad, near = {}, []
    for p in Q.parts(WHAT):
        out, gap = faults(p["stem"], p["job"])
        near += [gap] if gap is not None else []
        bad |= {p["stem"].name: out} if out else {}
    n = len(Q.parts(WHAT))
    say(f"{WHAT}", not bad, f"{n - len(bad)} of {n} parts are {HOLDS}" + ("; 2,000 games a pass" if WHAT == "f31t" else "") + (f"; at the end none plays as its rival. At pass 100, before the share counts, their chances lie within {max(near):.0e} of the rival's (half of them within {sorted(near)[len(near) // 2]:.0e})" if near else "") + "".join(f"\n     {k}: {', '.join(x)}" for k, x in bad.items()))


if __name__ == "__main__":
    if SECTION in ("rivals", "reference"):
        import b15_f31_learn as B
        assert all(m.__file__.replace("\\", "/").startswith(f"{ROOT}b15-f31/bin/") for m in (B, B.T, B.N, B.L))
    dict(rivals=rivals, reference=reference, short=short, check=check)[SECTION]()
    sys.exit(bool(FAILED))
