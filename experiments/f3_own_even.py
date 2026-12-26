import os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'f3_own_count.py')).read(); exec(src.split("rng=np.random")[0])
T=(10,25,50,100,200); be=[]
for s in seeds:
    for k in (1,2):
        y=[out['fresh',t,s,k] for t in T]; b=next((T[i] if i==0 else T[i-1]+(T[i]-T[i-1])*(0-y[i-1])/(y[i]-y[i-1]) for i in range(5) if y[i]>=0),None); be.append(b)
print('break even (pass, between readings a straight line):',sorted([round(b) if b else 999 for b in be]),'never:',sum(b is None for b in be)); v=[b for b in be if b]; print('median',np.median([b if b else 999 for b in be]),'games %.0f'%(np.median(v)*12470),'share of the target\'s games %.4f'%(np.median(v)*12470/49.88e6))
w={}
for s in seeds:
    g=D.Game(glob.glob(B+f't61/games/signal_seed_{s}_ranks_*.json')[0]); j=json.load(open(B+f't61/parts/{s}-a.json')); P=np.fromfile(B+f't61/parts/{s}-a.f64').reshape(-1,g.n,g.A); q={(i[1],i[2]):x for i,x in zip(j['index'],P) if i[0]=='net'}
    for k in (1,2):
        for t in sorted({t for _,t in q}): w.setdefault(t,[]).append(win(g,q[k,t],q[k,1000])/g.error(q[k,1000]))
print('the target itself at earlier passes against its last policy:',{t:round(float(np.mean(x)),3) for t,x in w.items()})
print('fresh in payoffs over the range, by pass',{t:round(float(np.mean([out['fresh',t,s,k] for s in seeds for k in (1,2)])),2) for t in T},'targets under a loss of 10% at pass 25:',sum(out['fresh',25,s,k]<-.1 for s in seeds for k in (1,2)))
