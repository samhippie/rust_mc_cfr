"""Topic 63: two looks at the instrumented runs (HOME/places-runs)

    python experiments/t63_first.py        the plain duels: how many visits a first decision (and a later one on the way of the solution) gets until the last wrong play
                                           the games with a revealed copy: which share of the falls sits in it, and until when its first decisions are wrong
Run it in experiments/. Output kept in results/t63-first.log
"""
import pandas as pd, numpy as np
R="F:/claude-hdd-scratch/rust_mc_cfr-lab/t63/places-runs/"
gm=lambda x: np.exp(np.log(x).mean())
for g in ("duel_seed_39","duel_seed_73"):
    out={}
    for w in ("one","every"):
        a=[]
        for s in (1,2,3,4):
            x=pd.read_csv(f"{R}{g}-{w}-{s}.places.csv"); x=x[x.budget==10**8]; c=pd.read_csv(f"{R}{g}-{w}-{s}.curve.csv"); tr=c.traversals.iloc[-1]
            x["until"]=x.last_wrong/tr*x.n; x["until_learn"]=x.last_wrong/tr*x.learn_n; x["lw_nodes"]=x.last_wrong/tr*1e8; x["top"]=x["max"]/x["sum"]; x["even"]=x["sum"]**2/x.square/x.n; x["seed"]=s; a.append(x)
        a=pd.concat(a); out[w]=a
        f=a[a.stage==0]; p=a[(a.stage>0)&(a.their_odd==0)&(a.my_odd==0)&(a.last_wrong>0)]
        print(g,w,"first decisions: visits",round(f.n.mean()),"learning visits",round(f.learn_n.mean()),"learning visits until the last wrong play",round(gm(f.until_learn)),"nodes",f"{gm(f.lw_nodes):.3g}","largest visit's share of the weight",f"{f.top.max():.2g}","effective/visits",round(f.even.mean(),2),"max ratio",f.max_ratio.max(),
              "| later on-path: learning visits",round(p.learn_n.median()),"until",round(gm(p.until_learn)),"nodes",f"{gm(p.lw_nodes):.3g}","largest share",f"{p.top.median():.2g}","max ratio",p.max_ratio.median())
import subprocess, sys, numpy as np, pandas as pd
sys.path.insert(0,"../analysis"); sys.path.insert(0,".")
import equilibria, t63_lib as T
from t63_places import RUNS, slug
T.settle()
for g in ("duel:seed=776+reveal:0.1+mistake:30:1:668","duel:seed=976+reveal:0.1","signal:seed=600+depth:4+reveal:0.1","duel:seed=776+reveal:0.1"):
    f=f"{T.HOME}/x.tree"; subprocess.run([str(T.LAB),"export",g,f],check=True,capture_output=True,creationflags=0x40)
    nodes,ch,p,pl=equilibria.load(f); k,first,e,_,_=nodes[0]; kids=ch[first:first+e]; pr=p[first:first+e]
    rc=0 if abs(pr[0]-.1)<1e-9 else 1; lo=kids[rc]; hi=kids[rc+1] if rc+1<e else len(nodes)
    rev={n[3] for i,n in enumerate(nodes) if n[0]>=2 and lo<=i<hi}; norm={n[3] for i,n in enumerate(nodes) if n[0]>=2 and not lo<=i<hi}; assert not rev&norm
    out=[g,"copy prob",pr,"infosets",len(rev),len(norm)]
    for w in ("one","every"):
        sh=[];lw=[[],[]]
        for s in (1,2):
            x=pd.read_csv(RUNS/f"{slug(g)}-{w}-{s}.places.csv"); x=x[x.budget==10**8]; q=x.infoset.isin(rev); z=x.fall.clip(lower=0); sh.append(z[q].sum()/z.sum())
            c=pd.read_csv(RUNS/f"{slug(g)}-{w}-{s}.curve.csv").traversals.iloc[-1]
            on=(x.their_odd==0)&(x.my_odd==0)&(x.stage==0)
            for j,m in enumerate((q,~q)): lw[j].append((x[m&on].last_wrong/c*1e8).max())
        out+= [w,"share of falls in revealed copy",np.round(np.mean(sh),3),"last wrong first decision, nodes: revealed",f"{np.mean(lw[0]):.3g}","rest",f"{np.mean(lw[1]):.3g}"]
    print(*out)
