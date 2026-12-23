"""Topic 36, after P10: which small shares does player 2 still need once player 1's play at the other end is fixed?

    python experiments/t36_needed.py      -> results/t36-needed.csv

On the losing-action game, for the actions at (f)'s infosets: the smallest and the largest share over player 2's equilibrium strategies. Its own linear
programs (the value first, then the share with the value held to 1e-12), apart from t36_check's; on the unchanged game they agree with t36-free.csv.
"""
import csv
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import t36_fix as F, t36_games as G
def setup(r):
    nd=r.nd; iset=[c for c in nd.dtype.names if c not in ("k","v","e")][0]; pmin=int(r.who.min()); seq=[{():0},{():0}]; par=[{},{}]; pay={}; st=[(0,(0,0),1.0)]
    while st:
        x,(a,b),c=st.pop(); k=nd["k"][x]; lo,hi=r.at[x],r.at[x+1]
        if k==0: pay[(a,b)]=pay.get((a,b),0)+c*nd["v"][x]; continue
        if k==1: st+=[(int(r.ch[e]),(a,b),c*r.pr[e]) for e in range(lo,hi)]; continue
        i=int(nd[iset][x]); p=int(r.who[i])-pmin; cur=(a,b)[p]; par[p].setdefault(i,(cur,hi-lo))
        for j,e in enumerate(range(lo,hi)):
            q=seq[p].setdefault((i,j),len(seq[p])); st.append((int(r.ch[e]),(q,b) if p==0 else (a,q),c))
    n,m=len(seq[0]),len(seq[1]); A=sp.csr_matrix((list(pay.values()),tuple(zip(*pay))),(n,m))
    def flow(p,size):
        E=sp.lil_matrix((1+len(par[p]),size)); E[0,0]=1
        for t,(i,(c0,w)) in enumerate(par[p].items(),1):
            E[t,c0]=-1
            for j in range(w): E[t,seq[p][(i,j)]]=1
        return E.tocsr()
    return r,seq,par,A,flow(0,n),flow(1,m)
def solve(g,obj=None,cap=None,pin=None):
    r,seq,par,A,E,Fl=g; n,m=A.shape; e0=np.zeros(E.shape[0]); e0[0]=1; f0=np.zeros(Fl.shape[0]); f0[0]=1
    c=np.r_[np.zeros(m),e0] if obj is None else np.r_[obj,0*e0]; A1=sp.hstack([A,-E.T]).tocsr(); b1=np.zeros(n)
    if cap is not None: A1=sp.vstack([A1,sp.csr_matrix(np.r_[np.zeros(m),e0])]).tocsr(); b1=np.r_[b1,cap]
    Aeq=sp.hstack([Fl,sp.csr_matrix((Fl.shape[0],E.shape[0]))]).tocsr(); beq=f0
    if pin is not None: Aeq=sp.vstack([Aeq,sp.csr_matrix(np.r_[pin,0*e0])]).tocsr(); beq=np.r_[beq,1.0]
    o=linprog(c,A_ub=A1,b_ub=b1,A_eq=Aeq,b_eq=beq,bounds=[(0,None)]*m+[(None,None)]*E.shape[0],method="highs",options=dict(primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10)); assert o.status==0,o.message
    return o
from t17_runs import RESULTS
ROWS=[]
SETS=(("unchanged",()),("2 6 82 104",(2,6,82,104)),("2 6 82 104 110",(2,6,82,104,110))); TREES={n:F.built(F.LOSING,f,()) for n,f in SETS}
for name,fix in SETS:
    r=TREES[name]; g=setup(r); v=solve(g).fun; print(name,"value %.12f"%v)
    for num,act in ((3,"r"),(5,"c"),(7,"r"),(28,"c"),(54,"c")):
        k=[k for k in range(len(r.ids)) if int(r.ids[k])==num][0]; j=list(r.acts[k]).index(act); m=g[3].shape[1]; q=g[1][1][(k,j)]; up=g[2][1][k][0]
        out=[]
        for sign in (1,-1):
            obj=np.zeros(m); obj[q]=sign; y=solve(g,obj,v+1e-12).x; out.append((y[q]/max(y[up],1e-300),y[up]))
        ROWS.append([name,num,act,*out[0],*out[1]])
        print("   ",num,act,"smallest %.6f (own reach %.4g)   largest %.6f (own reach %.4g)"%(*out[0],*out[1]))
with open(RESULTS/"t36-needed.csv","w",newline="") as f: csv.writer(f,lineterminator="\n").writerows([["fixed","infoset","action","smallest","reach_smallest","largest","reach_largest"],*ROWS])
