import json,sys,numpy as np
b={}
for x in open('D:/claud-ssd-scratch/randbats9/learn/runs/diag-switch/log.jsonl'):
    if x.strip():
        x=json.loads(x)
        if 'lr' in x: b[x['iter']]=x['kl_magnet']
K=(1,3,5,10,13,25,50,75)
for lo,hi in((201,300),(301,400),(401,700),(701,1800),(1801,7000)):
    P=[]
    for s in range(lo,hi,100):
        o=b[s]; e=np.mean([b[s+j] for j in(96,97,98,99)])-o; P.append([(np.mean([b[s+k+j] for j in((0,) if k<5 else(-1,0,1))])-o)/e for k in K])
    print('bot, rounds',lo,hi,'movement beyond the even share, share of the hold\'s, after',dict(zip(K,np.mean(P,0).round(2).tolist())),'| even share alone',round(np.mean([b[s] for s in range(lo,hi,100)]),3),'end',round(np.mean([b[s+99] for s in range(lo,hi,100)]),3))
S='C:/Users/Sam/repos/rust_mc_cfr-lab/experiments/'; sys.argv=['x']; src=open(S+'b13_look.py').read().split("for n,(v,passes,keep) in JOBS.items():\n    j=")[0]; exec(src)
for n,(v,passes,keep) in JOBS.items():
    j=json.load(open(S+n+'.json')); x=np.memmap(S+n+'.f64','<f8','r').reshape(len(j['index']),j['infosets'],-1); ix={tuple(k):i for i,k in enumerate(j['index'])}; hold=j['settings']['every']; q=lambda s,t:np.where(ok,x[ix['net',s,t]],0)
    for name,H_ in (('early',range(1,4 if hold==100 else 7)),('late',range(7,18) if hold==13 else ())):
        if not len(H_): continue
        ks=[k for k in OFF if k<=hold]; M=[]
        for h in H_:
            for s in(1,2):
                ref=q(s,h*hold); o=kl(ref,ref,.05); m=np.array([kl(q(s,h*hold+k),ref,.05)-o for k in ks]); M.append(m/m[-1])
        print(n,name,'holds',H_[0]+1,'to',H_[-1]+1,'the same, by passes',dict(zip(ks,np.mean(M,0).round(2).tolist())),'| by share of the hold',{round(k/hold,2):float(y) for k,y in zip(ks,np.mean(M,0).round(2))})
