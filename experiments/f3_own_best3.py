import os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'f3_own_count.py')).read(); exec(src.split("seeds=sorted")[0])
from scipy.stats import spearmanr
seeds=sorted({os.path.basename(f).split('-')[0] for f in glob.glob(B+'f3/parts/*.json')}); X=np.zeros((10,2,3)); N=np.zeros((10,2)); lb=np.zeros((10,2,3)); be=np.zeros((10,2,3))
for a,s in enumerate(seeds):
    g=D.Game(glob.glob(B+f't61/games/signal_seed_{s}_ranks_*.json')[0]); j=json.load(open(B+f't61/parts/{s}-a.json')); P=np.fromfile(B+f't61/parts/{s}-a.f64').reshape(-1,g.n,g.A); tgt={i[1]:q for i,q in zip(j['index'],P) if i[0]=='net' and i[2]==1000}
    for c,f in enumerate((B+f'f3/parts/{s}-fresh',B+f'f3/starts/{s}-3,4',B+f'f3/starts/{s}-5,6')):
        j=json.load(open(f+'.json')); P=np.fromfile(f+'.f64').reshape(-1,g.n,g.A)
        for i,p in zip(j['index'],P):
            if i[-1]==200: k=(i[-2]-1)%2; X[a,k,c]=win(g,p,tgt[k+1])/g.error(tgt[k+1]); lb[a,k,c]=only(g,tgt[k+1],(p>=1e-3)&g.mask)/g.error(tgt[k+1])
    N[a]=[g.error(tgt[1]),g.error(tgt[2])]
rng=np.random.default_rng(3); ix=rng.integers(0,10,(10000,10)); band=lambda x:'%.3f (%.3f to %.3f)'%(x.mean(),*np.quantile(x[ix].mean(1),[.05,.95]))
print('best of three',band(X.max(2).mean(1)),'mean of three',band(X.mean(2).mean(1)),'lead',band((X.max(2)-X.mean(2)).mean(1)),'each',X.mean((0,1)).round(3),'best with own moves',lb.mean((0,1)).round(2))
within=X.var(2,ddof=1).mean(); tot=X.mean(2).var(ddof=1)-within/3; print('start %.0f%%, target %.0f%%'%(100*within/(within+tot),100*tot/(within+tot)))
print('under one third in all three:',[(seeds[a],k+1,X[a,k].round(2).tolist(),'NashConv %.3f'%N[a,k]) for a in range(10) for k in range(2) if X[a,k].max()<1/3],'reach 2/3:',int((X.max(2)>=2/3).sum()),'with start 1:',int((X[:,:,0]>=2/3).sum()))
print('rank corr share with NashConv %.2f; missed over range, hard three and others'%spearmanr(X.mean(2).ravel(),N.ravel())[0]); m=(1-X.mean(2))*N; h=X.max(2)<1/3; print(m[h].round(4),'%.4f'%m[~h].mean(),'NashConv hard %.3f others %.3f'%(N[h].mean(),N[~h].mean()))
