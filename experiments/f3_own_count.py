import sys,json,glob,os,ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40); sys.dont_write_bytecode=True
sys.path.insert(0,'C:/Users/Sam/repos/rust_mc_cfr-lab/experiments')
import numpy as np, dropped_moves as D
B='F:/claude-hdd-scratch/rust_mc_cfr-lab/'; ARMS=['copy','copy+odd','fresh','fresh+odd','early']; out={}; T0={}; low={}; mv={}
def win(g,f,q):
    a,b=[np.append(np.asarray(z,float).ravel(),1.) for z in (f,q)]; v=g.chance*g.value; return ((v*a[g.way[0]].prod(1)*b[g.way[1]].prod(1)).sum()-(v*b[g.way[0]].prod(1)*a[g.way[1]].prod(1)).sum())/g.range
def only(g,q,allow):  # best answer to q with moves in `allow`
    _,r=g.plans(q); tot=0.
    for p in (0,1):
        v=[0.]*g.none; root=0.
        for e,x in zip(g.last[p],(1-2*p)*g.value*g.chance*r[1-p]):
            if e<0: root+=x
            else: v[e]+=x
        for i in g.order:
            if g.player[i]==p:
                b=max(v[i*g.A+a] for a in g.legal[i] if allow[i,a])
                if g.before[i]<0: root+=b
                else: v[g.before[i]]+=b
        tot+=root
    return tot/g.range
seeds=sorted({os.path.basename(f).split('-')[0] for f in glob.glob(B+'f3/parts/*.json')})
for s in seeds:
    g=D.Game(glob.glob(B+f't61/games/signal_seed_{s}_ranks_*.json')[0]); j=json.load(open(B+f't61/parts/{s}-a.json')); P=np.fromfile(B+f't61/parts/{s}-a.f64').reshape(-1,g.n,g.A); tgt={i[1]:q for i,q in zip(j['index'],P) if i[0]=='net' and i[2]==1000}
    for a in ARMS:
        j=json.load(open(B+f'f3/parts/{s}-{a}.json')); P=np.fromfile(B+f'f3/parts/{s}-{a}.f64').reshape(-1,g.n,g.A)
        for i,f in zip(j['index'],P):
            k,t=i[-2],i[-1]; q=tgt[k]; e=g.error(q); out[a,t,s,k]=win(g,f,q)/e
            if t==200: low[a,s,k]=only(g,q,(f>=1e-3)&g.mask)/e; d=D.dropped(g,q,49880); mv[a,s,k]=f[np.flatnonzero(d[0]),d[2][d[0]]].mean() if d[0].any() else np.nan
rng=np.random.default_rng(3); ix=rng.integers(0,len(seeds),(10000,len(seeds)))
G=lambda a,t:np.array([np.mean([out[a,t,s,k] for k in (1,2)]) for s in seeds]); band=lambda x:'%.3f (%.3f to %.3f)'%(x.mean(),*np.quantile(x[ix].mean(1),[.05,.95]))
for a in ARMS: print(a,[round(float(G(a,t).mean()),2) for t in (10,25,50,100,200)],band(G(a,200)),'best with own moves %.2f'%np.mean([v for k,v in low.items() if k[0]==a]),'plays the dropped move %.3f'%np.nanmean([v for k,v in mv.items() if k[0]==a]),'by target',sorted(round(float(out[a,200,s,k]),2) for s in seeds for k in (1,2)))
print('R2',band(G('copy+odd',200)-G('copy',200)),'R3',band(G('fresh',200)-G('fresh+odd',200)*0-G('copy',200)))
x=np.array([out['fresh',200,s,k] for s in seeds for k in (1,2)]).reshape(-1,2); y=np.array([out['fresh+odd',200,s,k] for s in seeds for k in (1,2)]).reshape(-1,2)
print('fresh by game (seed 1, 2):',[(s,*np.round(v,2)) for s,v in zip(seeds,x)]); print('fresh and fresh+odd on the same target, difference',np.round((y-x).ravel(),2)); r=rng.choice(x.ravel(),(20000,3)); print('mean of the best of three if all the spread were luck: %.2f; corr of the two targets of a game %.2f'%(r.max(1).mean(),np.corrcoef(x.T)[0,1]))
