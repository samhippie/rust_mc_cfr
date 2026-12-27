import sys, numpy as np, pandas as pd
sys.path.insert(0,"C:/Users/Sam/repos/rust_mc_cfr-lab/experiments"); import b12_lib as L
B="F:/claude-hdd-scratch/rust_mc_cfr-lab/"; rows=[]
for b in ("1_1","1_2","2_4","1_4","3_3","2_2"):
    g=L.Game(f"{B}b12-f18/games/thin_{b}.json")
    for a in ("arm0","arm1-s1","arm1-s2","arm2-s1","arm2-s2","arm4-s1","arm4-s2"):
        o,x=L.plays(f"{B}t90/parts/thin-{b}-{a}",g)
        for (w,s,t),q in x.items():
            e,c,A,C=g.loss(q); rows.append(dict(bets=b,arm=a[:4],seed=s,t=t,error=e,A0=A[c<1e-3].sum(),A5=A[c<5e-3].sum(),B5=C[c<5e-3].sum(),mid=A[(c>=5e-3)&(c<.1)].sum(),much=A[c>=.1].sum()))
    for lam in (0,95):
        o,x=L.plays(f"{B}b12-f18/parts/thin-{b}-S-l{lam}",g)
        for (w,s,t),q in x.items():
            if w=="net" and t in (960,980,1000): e,c,A,C=g.loss(q); rows.append(dict(bets=b,arm=f"S-l{lam}",seed=s,t=9999,error=e,A0=A[c<1e-3].sum(),A5=A[c<5e-3].sum(),B5=C[c<5e-3].sum(),mid=A[(c>=5e-3)&(c<.1)].sum(),much=A[c>=.1].sum()))
d=pd.DataFrame(rows); d.to_csv("results/t90.csv",index=False,float_format="%.10g")
print(d[d.t.isin([100,200,300,500,1000,1500,2000,9999])].groupby(["arm","t"]).error.mean().unstack("t").round(4).to_string())
print(d[d.t.isin([1600,1700,1800,1900,2000,9999])].groupby("arm")[["error","A0","A5","mid","much","B5"]].mean().round(4).to_string())
