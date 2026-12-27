"""Follow-up F18 of batch 12, before any run: the weight of the real result in a choice's credit in thin poker, plain and with an empty move (a place with one legal move) for each seat at the showdown. Stored S and KS, latest play of pass 1,000, choices weighed by visits.    python experiments/b12_f18_credit.py"""
import sys,json,numpy as np,collections
sys.path.insert(0,'C:/Users/Sam/repos/rust_mc_cfr-lab/experiments'); sys.dont_write_bytecode=True; import b12_lib as L
H='F:/claude-hdd-scratch/rust_mc_cfr-lab/'
j=json.load(open(H+'t86/games/thin_1_3.json')); print('legal moves by place',collections.Counter(map(tuple,j['legal']))); print('inputs of places 0, 100, 4000',[j['inputs'][k] for k in(0,100,4000)],'largest input',max(max(x) for x in j['inputs']))
BETS=(('1_1','t64'),('1_2','t64'),('2_4','t64'),('1_4','b11-f14'),('3_3','b11-f14'),('2_2','b11-f14')); acc=collections.defaultdict(list)
for b,d in BETS:
    g=L.Game(f'{H}{d}/games/thin_{b}.json'); none=g.n*g.A; fold=np.zeros(none+1,bool)
    for at in range(g.n):
        if g.ok[at,0] and g.ok[at,1] and not g.ok[at,2]: fold[at*3]=True                       # facing a bet: move 0 is the fold
    ends=np.zeros(g.N,bool)
    for p in(0,1): ends|=fold[g.way[p]].any(1)
    for a in('S','KS'):
        for s0 in(f'{H}b11-f14/parts/thin-{b}-{a}',f'{H}t64/parts/thin-{b}-net-0p1'):
            try: _,x=L.plays(s0,g); break
            except FileNotFoundError: pass
        for s in(1,2):
            q=x['net',s,1000]; c=g.chances(q); w=g.luck*c[0].prod(1)*c[1].prod(1); acc['fold ends',a].append(w[ends].sum()/w.sum())
            for lam in(.95,.6,.5,.45,.4,.35,.3,0):
                t=o=o2=0
                for p in(0,1):
                    on=g.way[p]<none; n=on.sum(1)
                    for k in range(on.shape[1]):
                        m=on[:,k]; left=(n-1-k)[m]; r=np.where(left>0,float(lam)**left,1.); t+=w[m].sum(); o+=(w[m]*r).sum(); o2+=(w[m]*r*np.where(ends[m],1.,lam)).sum()
                acc[lam,'plain',a].append(o/t); acc[lam,'with an empty move at the showdown',a].append(o2/t)
for k,v in acc.items(): print(k,round(float(np.mean(v)),3),'from',round(float(min(v)),3),'to',round(float(max(v)),3))
