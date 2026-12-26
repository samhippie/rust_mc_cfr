"""Topic 74, seen after the verdicts, no line reads it: what lies behind the numbers (tails, mixing, worth of the decisions before and after the card). Prints only."""
import numpy as np, pandas as pd
R="C:/Users/Sam/repos/rust_mc_cfr-lab/results/t74-"
g,r,u,p=(pd.read_csv(R+x+".csv") for x in ("games","readings","uc","play"))
g["x"]=g.cfr_last/g.range
z=np.sort(g.x.values); print("cfr_last/range: settled max",g[g.settled==1].x.max(),"unsettled min five",np.sort(g[g.settled==0].x.values)[:6])
print("counts by decade of unsettled:",np.histogram(np.log10(np.maximum(g[g.settled==0].x,1e-30)),bins=[-12,-10,-8,-6,-5,-4,-3,-2,-1,0]))
s=g.pivot(index="draw",columns="version",values="settled").astype(bool); c=~s.any(axis=1)
print("draws unsettled in nothing",(~s.nothing).sum(),"counted",c.sum(), "stakes-open settled same as nothing:",(s.nothing==s["stakes-open"]).all())
r=r.merge(g[["draw","version","mean_size"]]); r["y"]=np.log(r.nash_conv/r.mean_size)
for b in ("n1e7","work30"):
    t=r[r.budget==b].groupby(["draw","version"]).y.mean().unstack(); d=t.sub(t.nothing,axis=0).drop(columns="nothing")
    grp={"counted":c,"unsettled in nothing":~s.nothing,"settled in both":None,"leave":None}
    for v in d.columns:
        both=s.nothing&s[v]; leave=s.nothing&~s[v]; come=~s.nothing&s[v]; f=lambda m: f"{np.exp(d[v][m].mean()):.2f}({m.sum()})" if m.sum() else "-"
        q=d[v][c]; print(b,v,"counted mean",f(c),"median",round(np.exp(q.median()),2),"above 1:",(q>0).sum(),"trim10",round(np.exp(q.sort_values().iloc[10:-10].mean()),2),"| unsettled in both",f(~s.nothing&~s[v]),"settled in both",f(both),"leave",f(leave),"come",f(come))
    print(b,"error of nothing/mean size: settled",np.exp(t.nothing[s.nothing].mean()),"unsettled",np.exp(t.nothing[~s.nothing].mean()), {v:(round(np.exp(t[v][s[v]].mean())*1e4,2),round(np.exp(t[v][~s[v]].mean())*1e4,2)) for v in t.columns})
p=p.merge(g[["draw","version","settled"]]); print("play errors over 1e-9:",(p.error>1e-9).sum(),p[p.error>1e-9].groupby("version").size().to_dict())
print(p.groupby("version")[["mixed_before","mixed_after","worth_before","worth_after"]].mean().round(3))
print(p.groupby(["version","settled"])[["mixed_before","mixed_after","differs_after"]].mean().round(3))
p["mixed"]=(p.mixed_before+p.mixed_after)>1e-9; print(p.groupby(["version","settled"]).mixed.agg(["mean","sum","size"]).round(2))
w=p.pivot(index="draw",columns="version",values="worth_before"); a=p.pivot(index="draw",columns="version",values="worth_after")
print("worth before over nothing's (ratio of means), all",(w.mean()/w.nothing.mean()).round(3).to_dict(),"counted",(w[c].mean()/w[c].nothing.mean()).round(3).to_dict()); print("after",(a.mean()/a.nothing.mean()).round(3).to_dict(),(a[c].mean()/a[c].nothing.mean()).round(3).to_dict())
U=u.assign(z=np.log(u.passes.fillna(10000))).pivot(index="draw",columns="version",values="z"); d=U.sub(U.nothing,axis=0)[c]; print("UC median ratio",np.exp(d.median()).round(2).to_dict(),"scatter",d.std().round(2).to_dict(),"above 1",(d>0).sum().to_dict())
m=u[u.passes.isna()].merge(g[["draw","version","range"]]); print("not reached: end/range",(m.nash_conv_end/m.range).describe()[["min","50%","max"]].to_dict()); print("not reached among counted",u[u.passes.isna()&u.draw.map(c)].groupby("version").size().to_dict()); print("draws",u[u.passes.isna()].groupby("version").draw.apply(list).to_dict())
