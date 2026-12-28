"""Topic 106, "Which attacker names the safer player?": the coordinator's own count of all twelve deciding games with b16_lib.py (another way of working out the worths than the draft's c1_matrix.py) and own pooling, by the plan and amendment 1, written before a deciding game was opened.
    python t106_recount.py count k/n [old]     every run's last averaged play with its own learned values attacks every run: as it is, softened (temperature 1.685), at the middle pass; lead over 0.08. Kept in t106/, nothing printed
    python t106_recount.py [old]               the four lines. `old`: the draft's fourteen games (T 8, thin 6), where known numbers have to come out: own less foreign 0.14 and -0.12, kinship 0.07 and 0.36 of what foreign ones win, lean -0.12 and -0.19, thin's total less added 0.32
Beside the lines: the same by exact worths (last passes, line 3's own attack), and line 4 by the attackers' pull.
Points: payoffs of range 2, mean of both seats. Every number a mean inside its game first, then over games; 90% t-bands over games. foreign = every run that is neither of the two targets. A tie counts half."""
import collections, glob, itertools, json, os, pickle, sys
import numpy as np
import b12_lib as L, b16_lib as B
H = "F:/claude-hdd-scratch/rust_mc_cfr-lab/"; OLD = sys.argv[-1] == "old"; HOME = H + "t106/" + ("old" if OLD else "new")
if OLD:
    G = {("T", b): (f"t94/games/T_{b}.json", {**{a: [f"t94/parts/T-{b}-{a}"] for a in ("L75", "L0", "L60", "L95", "V")}, **{n: [f"b14/parts-T/T-{b}-{a}"] for n, a in (("L75V", "L75-V"), ("L75H", "L75-H"), ("L0H", "L0-H"), ("E", "L75-E"))}}, 500, 1000) for b in "1_1_3 1_2_3 1_3_2 2_1_1 2_1_3 2_2_1 1_1_4 1_3_4".split()}
    G |= {("thin", b): (f"b12-f18/games/thin_{b}.json", {"P": [f"t88/parts/thin-{b}-P-l0", f"t97/parts/thin-{b}-P-s34"], "S": [f"b12-f18/parts/thin-{b}-S-l0", f"t97/parts/thin-{b}-S-s34"]}, 500, 1000) for b in "1_1 1_2 1_4 2_2 2_4 3_3".split()}
else:
    G = {("T", b): (f"t100/games/T_{b}.json", {a: [f"t100/parts/T-{b}-{a}"] for a in ("L75", "V75", "X", "XV", "V1", "R75")}, 200, 300) for b in "2_3_2 3_1_1 3_1_2 3_2_2".split()}
    G |= {("thin", b): (f"t103/games/thin_{b}.json", {"S": [f"t103/parts/thin-{b}-S-l60"], "P": [f"t108/parts/thin-{b}-P-l60"], "R60": [f"b15-f29/parts/thin-{b}-R60"], "K60": [f"b15-f29/parts/thin-{b}-K60"]}, 500, 1000) for b in "1_3 2_1 2_3 2_5 3_1 3_2 3_4 4_1".split()}


def matrix(f, arms, mid, last):
    """-> {(run, how): loss, own, by every run, its plain play}"""
    g, x, Q, V, half = L.Game(H + f), B.inputs(H + f), {}, {}, {}
    for a, stems in arms.items():
        for s in stems:
            _, kept = L.plays(H + s, g); seeds = sorted({k[1] for k in kept if k[0] == "avg"}); two = B.mind(g, x, H + s, last)
            for r, z in enumerate(seeds): assert abs(two[r][0] - kept["avg", z, last]).max() < 1e-4, s; Q[a, z], V[a, z], half[a, z] = kept["avg", z, last], two[r][1], kept["avg", z, mid]
    out = {}
    for i in Q:
        for how, t in (("as is", Q[i]), ("soft", B.raised(Q[i], g.ok, 1 / 1.685)), ("mid", half[i])):
            out[i, how] = dict(loss=g.loss(t)[0], own=None if how == "mid" else B.attack(g, t, V[i], t), by={k: B.attack(g, Q[k], V[k], t) for k in Q}, plain={k: B.wins(g, Q[k], t) for k in Q}, own_e=None if how == "mid" else B.attack(g, t, None, t), by_e={k: B.attack(g, Q[k], None, t) for k in Q} if how == "as is" else None)
    return out


if sys.argv[1:2] == ["count"]:
    k, n = map(int, sys.argv[2].split("/")); os.makedirs(HOME, exist_ok=True)
    for key in list(G)[k::n]: pickle.dump(matrix(*G[key]), open(f"{HOME}/{key[0]}-{key[1]}.pkl", "wb"))
    sys.exit()
D = {key: pickle.load(open(f"{HOME}/{key[0]}-{key[1]}.pkl", "rb")) for key in G}; wrong = lambda true, seen: .5 if abs(seen) < 1e-12 else float((true > 0) != (seen > 0)); near = lambda x, y: min(x["loss"], y["loss"]) / max(x["loss"], y["loss"])
def band(v): v = np.array(v, float); h = (L.T95[len(v)] if len(v) in L.T95 else 1.761) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
def sides(m, i, j, k, how, added): x, y = m[i, how], m[j, how]; return x["by"][k] - y["by"][k] - (x["plain"][k] - y["plain"][k] if added else 0)
rows = collections.defaultdict(dict)                                       # (line, kind) -> game -> number
for (kind, b), m in D.items():
    runs = sorted({k[0] for k in m}); loss = np.mean([m[i, "as is"]["loss"] for i in runs]); put = lambda name, v: rows[name].update({(kind, b): np.mean(v)}) if len(v) else None
    pairs = [(i, j, m[i, "as is"]["loss"] - m[j, "as is"]["loss"]) for i, j in itertools.combinations(runs, 2) if .61 <= near(m[i, "as is"], m[j, "as is"]) < .9]; other = lambda i, j: [k for k in runs if k not in (i, j)]
    put("own wrong", [wrong(e, m[i, "as is"]["own"] - m[j, "as is"]["own"]) for i, j, e in pairs]); put("foreign wrong", [np.mean([wrong(e, sides(m, i, j, k, "as is", 0)) for k in other(i, j)]) for i, j, e in pairs]); put("crossed wrong", [wrong(e, sides(m, i, j, i, "as is", 0) + sides(m, i, j, j, "as is", 0)) for i, j, e in pairs]); rows["pairs"][kind, b] = len(pairs)
    if "own_e" in m[runs[0], "as is"]:
        put("own wrong, exact", [wrong(e, m[i, "as is"]["own_e"] - m[j, "as is"]["own_e"]) for i, j, e in pairs]); put("foreign wrong, exact", [np.mean([wrong(e, m[i, "as is"]["by_e"][k] - m[j, "as is"]["by_e"][k]) for k in other(i, j)]) for i, j, e in pairs]); put("lean own, exact", [(m[i, "soft"]["own_e"] - m[i, "as is"]["own_e"] - m[i, "soft"]["loss"] + m[i, "as is"]["loss"]) / loss for i in runs])
    kin = [(sides(m, i, j, i, "mid", 0) - np.mean([sides(m, i, j, k, "mid", 0) for k in other(i, j)]), np.mean([m[t, "mid"]["by"][k] for t in (i, j) for k in other(i, j)]), (m[i, "mid"]["loss"] + m[j, "mid"]["loss"]) / 2) for i, j in itertools.permutations(runs, 2) if i[0] != j[0]]; put("kin", [a / c for a, _, c in kin]); put("level", [a / c for _, a, c in kin])
    put("lean own", [(m[i, "soft"]["own"] - m[i, "as is"]["own"] - m[i, "soft"]["loss"] + m[i, "as is"]["loss"]) / loss for i in runs]); put("lean foreign", [(np.mean([m[i, "soft"]["by"][k] - m[i, "as is"]["by"][k] for k in runs if k != i]) - m[i, "soft"]["loss"] + m[i, "as is"]["loss"]) / loss for i in runs])
    for lo in (.61, .78):
        ps = [(i, j, m[i, "mid"]["loss"] - m[j, "mid"]["loss"]) for i, j in itertools.combinations(runs, 2) if {i[0], j[0]} == {"P", "S"} and lo <= near(m[i, "mid"], m[j, "mid"]) < .9]
        for a, n in ((0, "total"), (1, "added")): put(f"{n} wrong, P and S, from {lo}", [np.mean([wrong(e, sides(m, i, j, k, "mid", a)) for k in other(i, j)]) for i, j, e in ps])
        rows[f"P and S pairs from {lo}"][kind, b] = len(ps)
        for pull, mine in (("P", lambda k: k[0] == "P"), ("strong", lambda k: k[0] != "P")): put(f"total less added, {pull} attackers, from {lo}", [np.mean([wrong(e, sides(m, i, j, k, "mid", 0)) - wrong(e, sides(m, i, j, k, "mid", 1)) for k in other(i, j) if mine(k)]) for i, j, e in ps])
pick = lambda name, kinds: {k: v for k, v in rows[name].items() if k[0] in kinds}; less = lambda a, b, kinds: [v - pick(b, kinds)[k] for k, v in pick(a, kinds).items()]; say = lambda v, f="%+.3f": "too few" if len(v) < 2 else (f + " (" + f + " to " + f + ")") % band(v); both = ("T", "thin")
word = lambda m, yes, no, down=False: "YES" if (m[0] <= yes and m[2] < 0 if down else m[0] >= yes and m[1] > 0) else "NO" if (m[0] >= no if down else m[0] <= no) else "SIZE ONLY"
one = {k: less("own wrong", "foreign wrong", k if k == both else (k,)) for k in (both, "T", "thin")}; T, S, A = (band(one[k]) for k in ("T", "thin", both)); split = T[0] * S[0] < 0 and (T[1] > 0 or T[2] < 0) and (S[1] > 0 or S[2] < 0)
print(f"LINE 1: {'DEPENDS ON THE GAME' if split else word(A, .05, .02)} own less foreign {say(one[both])} = {A[0]:.4f} over {len(one[both])} games, {sum(rows['pairs'].values())} pairs | T {say(one['T'])}, thin {say(one['thin'])}"); print("   by game", {f"{k[0]} {k[1]}": round(rows["own wrong"][k] - rows["foreign wrong"][k], 2) for k in rows["own wrong"]})
for k in both: print(f"   wrong in {k}: own {say(list(pick('own wrong', (k,)).values()), '%.2f')}, foreign {say(list(pick('foreign wrong', (k,)).values()), '%.2f')}, crossed {say(list(pick('crossed wrong', (k,)).values()), '%.2f')}")
size = lambda kinds: np.mean(list(pick("kin", kinds).values())) / np.mean(list(pick("level", kinds).values())); k = band(list(pick("kin", both).values())); r = size(both); print(f"LINE 2: {'YES' if r >= .03 and k[1] > 0 else 'NO' if r <= .01 else 'SIZE ONLY'} kin win {say(list(pick('kin', both).values()))} of the loss more, {r:.3f} of what foreign ones win | T {size(('T',)):.3f}, {say(list(pick('kin', ('T',)).values()))}, thin {size(('thin',)):.3f}, {say(list(pick('kin', ('thin',)).values()))}")
v = [list(pick("lean own", k if k == both else (k,)).values()) for k in (both, "T", "thin")]; print(f"LINE 3: {word(band(v[0]), -.05, -.02, True)} own leans {say(v[0])} = {band(v[0])[0]:.4f} | T {say(v[1])}, thin {say(v[2])} | foreign: T {say(list(pick('lean foreign', ('T',)).values()))}, thin {say(list(pick('lean foreign', ('thin',)).values()))}")
for lo in (.61, .78):
    t, a = (pick(f"{n} wrong, P and S, from {lo}", ("thin",)) for n in ("total", "added")); v = [t[k] - a[k] for k in t]; print((f"LINE 4: {word(band(v), .10, 0) if len(v) > 1 else 'NO WORD'}" if lo == .61 else "   beside it, from 0.78:") + f" total less added {say(v)}" + (f" = {np.mean(v):.4f}" if v else "") + f", {len(v)} games, {sum(rows[f'P and S pairs from {lo}'].values())} pairs | wrong: total {say(list(t.values()), '%.2f')}, added {say(list(a.values()), '%.2f')}")
    print("      by the attackers' pull: " + ", ".join(f"{q} {say(list(pick(f'total less added, {q} attackers, from {lo}', ('thin',)).values()))}" for q in ("P", "strong")))
if rows["own wrong, exact"]:
    for q in (both, "T", "thin"): z = q if q == both else (q,); print(f"by exact worths, {'both' if q == both else q}: own wrong {say(list(pick('own wrong, exact', z).values()), '%.2f')}, foreign {say(list(pick('foreign wrong, exact', z).values()), '%.2f')}, own less foreign {say(less('own wrong, exact', 'foreign wrong, exact', z))}; the own attack's lean {say(list(pick('lean own, exact', z).values()))}")
