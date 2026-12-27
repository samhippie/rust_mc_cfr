import numpy as np, pandas as pd
d=pd.read_csv("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/t92-own.csv"); d=d[d.seed==1]; O=["own","on","held","apart","odd","facts","wide","both"]
z=d[(d.weights=="averaged")|(d.build=="own")]
for a in ("S","KS"):
    y=z[z.arm==a]; h=y[y.build=="on"].set_index("bets").hole; print(a,"hole by bet (error's share of the range)",h.round(5).to_dict(),"largest share",round(h.max()/h.sum(),2))
    den=y.pivot_table(index="bets",columns="build",values="denied")[O]; w=h
    print("  pooled      ",(den.sum()/w.sum()).round(2).to_dict()); print("  mean of bets",den.div(w,axis=0).mean().round(2).to_dict())
    for b in w.index: print("  without",b,((den.drop(b).sum())/w.drop(b).sum()).round(2).to_dict(),"both/on %.2f"%(den.drop(b).both.sum()/den.drop(b).on.sum()))
