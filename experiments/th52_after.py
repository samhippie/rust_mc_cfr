"""T52, seen afterwards: looks at the stored counts that no line of the plan asked for"""
import json,glob,sys
import numpy as np
sys.path.insert(0, __file__.rsplit("th52", 1)[0])
sys.argv=["x"]+sorted(glob.glob("F:/claude-hdd-scratch/theory/T52/counts-*.jsonl"))
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import th52_read as T
rows=T.rows; band=T.band
print("1. smallest spread at 128 over that at 16, by arm, 40 trees")
for a in T.ARMS:
    q=[(rows[a,b,128,k]["spread"] or 1)/(rows[a,b,16,k]["spread"] or 1) for b in (2,3) for k in range(20) if rows[a,b,16,k]["ok"] and rows[a,b,128,k]["ok"]]
    m,l,h,_=band(q); print(f"   {a:22} {m:.2f} [{l:.2f}, {h:.2f}]")
print("2. shared cards and the count at 128, one deck: count less shared cards")
for a in ("one deck","small bet one deck"):
    d=[rows[a,b,128,k]["rotations"]-rows[a,b,128,k]["own"] for b in (2,3) for k in range(20)]
    print("  ",a,"least, median, largest",min(d),np.median(d),max(d))
x=[(rows["small bet one deck",b,R,k]["own"],rows["small bet one deck",b,R,k]["rotations"]) for b in (2,3) for R in (64,128) for k in range(20)]
print("   correlation at 64 and 128:",np.corrcoef(np.array(x).T)[0,1].round(3))
print("3. small first bet, two bets: the seven trees that don't grow, and the others (first bet, bet after a check, raise of the first bet, raise after a check)")
for k in sorted(range(20),key=lambda k:rows["small bet one deck",2,128,k]["rotations"]):
    r=rows["small bet one deck",2,128,k]; print("  ",r["rotations"],"shared",r["own"],{p:round(v,2) for p,v in r["size"].items()})
print("4. mixes at 128 (median, both players) beside the count")
for a in T.ARMS: print(f"   {a:22}",[np.median([rows[a,b,128,k]["mixes"][p] for k in range(20) if rows[a,b,128,k]["ok"]]) for b in (2,3) for p in (0,1)],"loose per game median",np.median([min(rows[a,b,128,k]["mixes"])-rows[a,b,128,k]["rotations"] for b in (2,3) for k in range(20)]))
print("5. growth of cards with the deck: slope of log median count over log hands, 16 to 128:",[round(np.polyfit(np.log([16,32,64,128]),np.log([np.median(T.pool(T.CARDS,b,R)) for R in (16,32,64,128)]),1)[0],2) for b in (2,3)], "small bet one deck", [round(np.polyfit(np.log([16,32,64,128]),np.log([np.median(T.cell('small bet one deck',b,R)) for R in (16,32,64,128)]),1)[0],2) for b in (2,3)])
print("6. least margins over all counted games: share",min(r["least_share"] for r in rows.values() if r["ok"]),"loss",min(r["least_loss"] for r in rows.values() if r["ok"]),"rank kept",min(r["kept"] for r in rows.values() if r["ok"]),"dropped",max(r["dropped"] for r in rows.values() if r["ok"]),"sides counted",sum("sides" in r for r in rows.values()))
print("   seconds",sum(r.get("seconds",0) for r in rows.values()))
