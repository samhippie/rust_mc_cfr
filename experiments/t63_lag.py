"""Topic 63: the 276 stored games of E4 (older rule), looked at for the lag: how many times more nodes one path needs to bring the averaged error to 5, 2 and 1% of the range,
the slope of the last decade and a half, and the ratio at 10^8 nodes, for games that settle (plain CFR ends under 10^-12 of the range) and the others. Stored runs only

    python experiments/t63_lag.py          -> results/t63-lag.csv (logs: ratio, lag; a gap where a run starts under the level or never gets there)
"""
import pandas as pd, numpy as np
k=pd.read_csv("../results/e4-corpus.csv").set_index("game"); rng=k.payoff_max-k.payoff_min
f=pd.read_csv("../results/e4-full.csv.gz"); f=f[f.rule=="cfr"].sort_values("steps").groupby("game").last(); settled=(f.nash_conv_last/rng)<1e-12
d=pd.read_csv("../results/e4-sampled.csv.gz"); d=d[d.rule=="dcfr:2:0.5:1"].copy()
d["l"]=np.log(d.nash_conv/d.game.map(rng)); d["c"]=d.groupby(["game","estimator","seed"]).cumcount(); d["t"]=np.log(d.touches)
m=d.groupby(["game","estimator","c"])[["l","t"]].mean()
def cross(g,e,level):
    x=m.loc[(g,e)]; l=np.minimum.accumulate(x.l.values); t=x.t.values; L=np.log(level)
    if l[0]<=L: return -np.inf
    if l[-1]>L: return np.nan
    i=np.argmax(l<=L); return t[i-1]+(t[i]-t[i-1])*(l[i-1]-L)/(l[i-1]-l[i])
rows=[]
for g in k.index:
    a,b="os:0.6/predict","es/predict"; r=dict(game=g,base=k.base_family[g],settled=bool(settled[g]),nodes=k.nodes[g],ratio=m.loc[(g,a)].l.iloc[-1]-m.loc[(g,b)].l.iloc[-1])
    for e,n in ((a,"o"),(b,"e")):
        x=m.loc[(g,e)]; r["slope_"+n]=(x.l.iloc[-1]-x.l.iloc[-7])/(x.t.iloc[-1]-x.t.iloc[-7])
    for lv in (.05,.02,.01): r[f"lag{lv}"]=cross(g,a,lv)-cross(g,b,lv)
    rows.append(r)
o=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan); o.to_csv("../results/t63-lag.csv", index=False, float_format="%.4g")
print(o.groupby("settled")[["slope_o","slope_e"]].describe(percentiles=[.1,.5,.9]).T.round(2).to_string())
for s in (True,False):
    for lv in (.05,.02,.01):
        x=o[(o.settled==s)&o[f"lag{lv}"].notna()]; q=np.polyfit(x[f"lag{lv}"],x.ratio,1); print("settled" if s else "mixed",lv,len(x),"corr",round(np.corrcoef(x[f"lag{lv}"],x.ratio)[0,1],3),"spearman",round(x[f"lag{lv}"].corr(x.ratio,"spearman"),3),"slope",q.round(2), "rms resid of ratio=2*lag:", round(np.sqrt(np.mean((x.ratio-2*x[f'lag{lv}'])**2)),2))
x=o[o.ratio>np.log(3)].copy()
for c in ["ratio","lag0.05","lag0.02","lag0.01"]: x[c]=np.exp(x[c])
print(x.sort_values("ratio").round(2).to_string())
big=o[(o.base=="duel")&o["lag0.01"].notna()].assign(st=k.depth); 
print(o.assign(depth=o.game.map(k.depth),acts=o.game.map(k.max_actions)).query("base=='duel'").groupby(["depth","acts","settled"])[["lag0.01","lag0.02","ratio"]].agg(["median","count"]).round(2).to_string())
print(o.groupby(["base","settled"])[["lag0.01","ratio"]].agg(["median","max","count"]).round(2).to_string())
