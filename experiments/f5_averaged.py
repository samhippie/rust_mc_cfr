"""Both pulls with averaged weights, topic 61 and 64 (follow-up F5): stage error of pull 0.1 over 0.045 and dropped moves, for networks"""
import sys,json,glob,os,ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40); sys.dont_write_bytecode=True
sys.path.insert(0,'C:/Users/Sam/repos/rust_mc_cfr-lab/experiments')
import numpy as np, dropped_moves as D
B='F:/claude-hdd-scratch/rust_mc_cfr-lab/'; rng=np.random.default_rng(1)
def read(stem,g): j=json.load(open(stem+'.json')); P=np.fromfile(stem+'.f64').reshape(-1,g.n,g.A); return {tuple(i):x for i,x in zip(j['index'],P)}
def sets():
    for f in sorted(glob.glob(B+'t61/exact/*.json')): s=os.path.basename(f)[:-5]; yield 'signal, topic 61',s,glob.glob(B+f't61/games/signal_seed_{s}_ranks_*.json')[0],B+f't61/parts/{s}-a',B+f't61/parts/{s}-b',49880
    for k in ('thin','thick'):
        for b in ('1_1','1_2','2_4'): yield 'poker, '+k,b,B+f't64/games/{k}_{b}.json',B+f't64/parts/{k}-{b}-net-0p045',B+f't64/parts/{k}-{b}-net-0p1',{'thin':2000,'thick':50000}[k]
R={}
for name,s,gf,a,b,n in sets():
    g=D.Game(gf); A,Bq=read(a,g),read(b,g)
    for w in ('net','avg'):
        e=lambda q:np.mean([np.log(np.mean([g.error(q[w,k,t]) for t in (960,980,1000)])) for k in (1,2)]); R.setdefault((name,w),[]).append((e(A),e(Bq),np.mean([D.dropped(g,A[w,k,1000],n)[0].sum() for k in (1,2)]),np.mean([D.dropped(g,Bq[w,k,1000],n)[0].sum() for k in (1,2)])))
for k,x in R.items():
    x=np.array(x); d=x[:,1]-x[:,0]; b=np.exp(np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.05,.95])); print(k,'a %.4f b %.4f, b/a %.2f (%.2f to %.2f)'%(*np.exp(x[:,:2].mean(0)),np.exp(d.mean()),*b),'dropped a %.1f b %.1f'%tuple(x[:,2:].mean(0)))
