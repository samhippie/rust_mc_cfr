"""Topic 98, looked at after the reading, no line: saves results/t98.csv, then the pull's cost for a table, which rule would have picked the pull, and how often P loses moves in four runs.   python t98_after.py (in experiments)"""
import contextlib, io, sys, csv; sys.path.insert(0, "."); sys.argv = ["x"]; d = {"__name__": "x"}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(open("t98_recount.py", encoding="utf-8").read(), "t98_recount.py", "exec"), d)
np, F, E, N = d["np"], d["F"], d["E"], d["NAMES"]
with open("../results/t98.csv", "w", newline="\n") as f:
    f.write("game,kind,side,arm,weights,seed,error,hidden\n")
    for (n, a, who), z in E.items():
        for s in (0, 1): f.write(f"{n},{d['kind'](n)},{d['cls'](n)},{a},{who},{s + 3},{z[s, 0]:.9g},{z[s, 1]:.9g}\n")
gm = lambda x: float(np.exp(np.mean(np.log(x)))); kd, side = d["kd"], d["side"]
r = d["col"]("table_1") / d["col"]("table_045"); print("a table's number, 0.1 over 0.045: poker %.2f (%.2f to %.2f), dice %.2f (%.2f to %.2f); the pulls %.2f" % (gm(r[kd == "poker"]), r[kd == "poker"].min(), r[kd == "poker"].max(), gm(r[kd == "dice"]), r[kd == "dice"].min(), r[kd == "dice"].max(), .1 / .045))
P, S = np.exp(d["ln"]("P")), np.exp(d["ln"]("S")); st = d["st"]
for nm, q in (("stored P (seeds 1, 2) over 1.10 x table at 0.1", st / (1.1 * d["col"]("rival"))), ("new P over the same", P / (1.1 * d["col"]("rival")))): print(nm, "| says S better in", int((q > 1).sum()), "| right in", int(((q > 1) == (S < P)).sum()), "of 16 | wrong:", [d["short"](n) for n, a, b in zip(N, q > 1, S < P) if a != b])
allP = {n: [F[n]["share_1"], F[n]["share_2"], *(E[n, "P", "avg"][:, 1] / E[n, "P", "avg"][:, 0])] for n in N}; print("P's hidden share in four seeds:", {d["short"](n): [round(float(x), 2) for x in v] for n, v in allP.items()})
k = [sum(x >= .3 for x in v) for v in allP.values()]; print("of four runs of P with a high share:", {j: k.count(j) for j in range(5)}, "| S, two runs:", sum(x >= .3 for n in N for x in E[n, "S", "avg"][:, 1] / E[n, "S", "avg"][:, 0]), "of 32")
print("chosen by the lower forecast (forecast against stored P):", round(gm(np.where(d["col"]("forecast") < st, S, P)), 5), "| always P", round(gm(P), 5), "| always S", round(gm(S), 5), "| by the share alone (high to S)", round(gm(np.where(side == "high", S, P)), 5), "| best of the two seen afterwards", round(gm(np.minimum(S, P)), 5))
