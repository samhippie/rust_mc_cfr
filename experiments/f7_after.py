"""F7, seen after the lines were read: sums over trees, the slowest trees, families left out, checks before pass 100.   python f7_after.py > ../results/f7-after.out"""
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import f7_free as F, numpy as np
for kind in("fresh","other"):
    R=F.C.stored(f"runs-{kind}-*.jsonl",F.HOME); on={(x["name"],x["arm"]):x["events"] for x in F.C.stored(f"more-{kind}.jsonl",F.HOME)}
    ok=[r["price"] for r in R if r["price"]["score"] is not None]; med={k:float(np.median([p[k] for p in ok])) for k in("score","solve","read","point")}
    for r in R:
        if r["price"]["score"] is None: r["price"]|=med
        for a,x in r["arms"].items(): x["longer"]=on.get((r["name"],a),x["events"])
    K=F.table(R,True); G=F.table(R,False)
    print("##",kind)
    for name,T in(("know",K),("free looks",G)):
        for m in(1e-3,1e-6,1e-10):
            all3=~(T["uc",m][2]|T["quiet",m][2]|T["free",m][2])
            print(name,f"{m:.0e}",int(all3.sum()),"trees where all arrive, sums of seconds in passes:",{a:round(float(T[a,m][1][all3].sum())) for a in("uc","quiet","free")}, "in real seconds:",{a:round(float(sum(T[a,m][1][i]*R[i]["price"]["us"]*1e-6 for i in np.where(all3)[0])),2) for a in("uc","quiet","free")})
    v=F.ratio(K,"free","uc",1e-6)
    for i in np.argsort(-v)[:6]: print("  slowest free/uc 1e-6:",round(float(v[i]),2),R[i]["name"][:70],{a:(int(K[a,1e-6][0][i]),round(float(K[a,1e-6][1][i]))) for a in("uc","quiet","free")})
    if kind=="fresh":
        fam=np.array([r["kind"] for r in R])
        for f in dict.fromkeys(fam): print("  without",f,F.C.show(v[fam!=f]),"free/quiet 1e-3",F.C.show(F.ratio(K,"free","quiet",1e-3)[fam!=f]))
        solved=np.array([r["price"]["score"]==med["score"] for r in R]); print("  without the trees that had no price",F.C.show(v[~solved]),(~solved).sum())
        n=[len([e for e in r["arms"]["free"]["events"] if e[0]<100]) for r in R]; q=[sum(F.C.price(e,i==0) for i,e in enumerate(r["arms"]["uc"]["events"]) if e[0]<100) for r in R]; print("  readings before pass 100: median",np.median(n),"; UC's scorings before pass 100:",np.median(q))
