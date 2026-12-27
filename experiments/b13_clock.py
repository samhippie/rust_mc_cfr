import json,os
R='D:/claud-ssd-scratch/randbats9/learn/runs/'
def load(n):
    by={}
    for x in open(R+n+'/log.jsonl'):
        if x.strip():
            x=json.loads(x)
            if 'lr' in x: by[x['iter']]=x
    return by
import math
for n in('first','diag-pass1','diag-switch','diag-pass1-fresh'):
    b=load(n); a=json.load(open(R+n+'/args.json')); i=min(b); print(n,i,max(b),{k:a[k] for k in('lr','lr_final','epochs')},'lr',b[i]['lr'],b[max(b)]['lr'],{k:a[k] for k in a if 'from' in k or 'load' in k or 'net' in k or 'start' in k})
f,p,s=load('first'),load('diag-pass1'),load('diag-switch')
st=lambda x:math.ceil(x['rows_used']/16384)
trunk=sum(f[i]['lr']*4*st(f[i]) for i in range(1,101)); print('steps a round, one pass',{i:st(s[i]) for i in(201,700,1800,7000)},st(f[1]),st(f[100]))
tw=sum(x['lr']*st(x)*json.load(open(R+'diag-pass1/args.json'))['epochs'] for i,x in p.items() if 101<=i<=200)+sum(s[i]['lr']*st(s[i]) for i in range(201,1801)); rest=sum(s[i]['lr']*st(s[i]) for i in range(1801,7001))
print('rate x steps: rounds 1-100 %.3f | 101-1800 %.3f | 1801-7000 %.3f | whole %.3f'%(trunk,tw,rest,trunk+tw+rest)); print('trunk over twin %.2f, step 3 (3 x twin) over whole %.2f; as if rounds 1-100 had been 1e-4 and one pass: trunk %.3f, step 3 over whole %.2f'%(trunk/tw,3*tw/(trunk+tw+rest),.0099*11,3*tw/(.0099*11+tw+rest)))
print('small: usual 1,000 passes 0.55 x 32 =',.55045*32,'; step 3 absolute in passes at 0.003:',round(3*tw/(.003*32),1),'relative to the whole run:',round(3*tw/(trunk+tw+rest)*.55045/.003,1)); print('trunk at 0.001: absolute',round(trunk/.032,1),'relative',round(trunk/(trunk+tw+rest)*550.45,1),'to keep trunk : twin with a branch of 221:',round(trunk/tw*221,1))
print('games: rounds 1-100',sum(f[i]['games'] for i in range(1,101)),'101-1800',sum(x['games'] for i,x in p.items() if i<=200)+sum(s[i]['games'] for i in range(201,1801)))
for nm,b,r in(('first',f,(1,25,50,99,100)),('pass1',p,(101,110,125,150,199,200)),('switch',s,(201,225,250,300,301,325,350,400,700,701,1000,1500,1800))): print(nm,'kl to the reference',{i:round(b[i]['kl_magnet'],4) for i in r if i in b},'adv_std',{i:round(b[i]['adv_std'],2) for i in r[::3] if i in b})
