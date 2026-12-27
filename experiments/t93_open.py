import sys, glob, numpy as np
sys.path.insert(0,"C:/Users/Sam/repos/rust_mc_cfr-lab/experiments"); import b12_lib as L
H="F:/claude-hdd-scratch/rust_mc_cfr-lab/t93/"; r={}
for f in sorted(glob.glob(H+"games/*.json")):
    g=L.Game(f); n=f.replace("\\","/").split("/")[-1][:-5]; op=(g.seat==0)&(g.step==0); an=(g.seat==1)&(g.step==0)
    for a in ("S","RS","KS"):
        o,x=L.plays(f"{H}parts/{n}-{a}",g)
        for s in (1,2):
            for who,T in (("avg",(800,900,1000)),("net",(1000,))):
                for t in T:
                    q=x[who,s,t]; e,c,A,C=g.loss(q); W,vis=g.worths(q); r.setdefault((who,a),[]).append((e,A[op].sum(),C[op].sum(),C[an].sum(),A[op&(c<.005)].sum(),vis[op].min()*2000,op.sum(),an.sum(),(g.free&(g.step>0)).sum()))
for k,v in r.items(): v=np.array(v); m=v.mean(0); print(k,"error %.4f | opening bids: way A %.0f%%, way B %.0f%% | seat 2's first answers way B %.0f%% | opening bids with best move under 0.5%% (A) %.0f%% | rarest opening hand %.0f visits a pass; places: opening %d, first answers %d, later %d"%(m[0],100*m[1]/m[0],100*m[2]/m[0],100*m[3]/m[0],100*m[4]/m[0],v[:,5].min(),m[6],m[7],m[8]))
