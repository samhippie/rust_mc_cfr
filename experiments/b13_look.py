"""A look before batch 13 (coordinator, 27 December): how play moves away from its reference inside a hold, in F18's game, bet 1-4 (used). Reads no error: the trainer's rows go to a file nobody opens.
P with holds of 100, rate 0.001 standing, passes 1 to 400; P and KS with holds of 13, 234 passes; lambda 0.95."""
import json,msvcrt,os,subprocess,sys,time
import numpy as np
S='F:/claude-hdd-scratch/rust_mc_cfr-lab/b13-look/'; os.makedirs(S,exist_ok=True); H='F:/claude-hdd-scratch/rust_mc_cfr-lab/'
sys.path.insert(0,'C:/Users/Sam/repos/rust_mc_cfr-lab/experiments'); sys.dont_write_bytecode=True; import b12_lib as L
OFF=(1,2,3,5,7,10,13,18,25,35,50,75,100)
JOBS={'P100':('net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,end:1',400,sorted({0}|{h+k for h in(0,100,200,300) for k in OFF})),
 'P13':('net=alpha:0.045,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,end:1,every:13',234,sorted({0}|{h*13+k for h in range(18) for k in(1,2,3,5,7,10,13)})),
 'KS13':('net=alpha:0.1,share:0.05,games:2000,avg:0.99,avg_from:200,touch:1,rate:0.003,clip:0,brake:4,end:1,every:13',234,sorted({0}|{h*13+k for h in range(18) for k in(1,2,3,5,7,10,13)}))}
if sys.argv[1:]==['run']:
    with open(H+'lock20','r+b') as f:
        f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        for n,(v,passes,keep) in JOBS.items():
            job=dict(game=H+'b12-f18/games/thin_1_4.json',exact=H+'b11-f14/exact/thin_1_4.pt',variant=v,seeds=[1,2],passes=passes,keep=keep,save=[passes]); job['lambda']=.95; t=time.time()
            r=subprocess.run(['C:/Users/Sam/.venvs/t29-torch/Scripts/python.exe','-B','-W','ignore',H+'b12-f18/bin/b12_f18_learn.py','train',S+n,json.dumps(job)],env=dict(os.environ,T51_CORE='20',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),creationflags=0x40,capture_output=True,text=True)
            print(n,r.returncode,r.stdout.strip()[-60:],r.stderr[-400:],round(time.time()-t),'s',flush=True)
        f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
g=L.Game(H+'b12-f18/games/thin_1_4.json'); ok=g.ok; many=ok.sum(1)>1
def visits(q):
    ch=g.chances(q); z=g.luck*ch[0].prod(1)*ch[1].prod(1); none=g.n*g.A; w=np.zeros(g.n)
    for s in(0,1): on=g.way[s]; m=on<none; np.add.at(w,on[m]//g.A,np.broadcast_to(z[:,None],on.shape)[m])
    return w*many
def kl(q,ref,share):
    r=(1-share)*ref+share*ok/ok.sum(1,keepdims=True); w=visits(q)
    with np.errstate(divide='ignore',invalid='ignore'): k=np.where(ok&(q>0),q*np.log(np.maximum(q,1e-300)/np.maximum(r,1e-300)),0).sum(1)
    return (w*k).sum()/w.sum()
for n,(v,passes,keep) in JOBS.items():
    j=json.load(open(S+n+'.json')); x=np.memmap(S+n+'.f64','<f8','r').reshape(len(j['index']),j['infosets'],-1); ix={tuple(k):i for i,k in enumerate(j['index'])}; hold=j['settings']['every']; q=lambda s,t:np.where(ok,x[ix['net',s,t]],0)
    print(n,'hold',hold)
    for h in range(0,passes//hold):
        if hold==13 and h not in(0,1,2,4,8,12,17): continue
        A=[];B=[]
        for s in(1,2):
            ref=q(s,h*hold); ks=[k for k in OFF if k<=hold and ('net',s,h*hold+k) in ix]; m=[kl(q(s,h*hold+k),ref,.05) for k in ks]; A.append([y/m[-1] for y in m]); B.append((m[-1],kl(q(s,h*hold+hold),q(s,h*hold+hold),.05),kl(q(s,h*hold+hold),ref,0)))
        print('  hold',h+1,dict(zip(ks,np.mean(A,0).round(2).tolist())),'end, against the mixed reference %.4f (even share alone %.4f), against the old play %.4f'%tuple(np.mean(B,0)))
