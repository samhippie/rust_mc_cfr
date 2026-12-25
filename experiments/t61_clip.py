# What the clip does to a seldom, BAD move when the mixture is the old probability. One place, three moves, true advantages known, noise on each result. 4 rounds x 16 steps a pass, Adam 0.0003*30 on logits.
import numpy as np
def run(rule,seed,passes=200,n=400,true=(0.,-.5,-.5),sd=1.,rate=.003):
    r=np.random.default_rng(seed); th=np.log(np.array([.96,.02,.02])); m=v=np.zeros(3); T=0
    for _ in range(passes):
        old=np.exp(th)/np.exp(th).sum(); mu=.8*old+.2/3; a=r.choice(3,n,p=mu); A=np.array(true)[a]+sd*r.standard_normal(n); A-= A.mean() if rule!='weighted' else (A*old[a]/mu[a]).mean()
        base=mu if rule=='mixture' else old; w=old[a]/mu[a] if rule=='weighted' else np.ones(n)
        for k in range(64):
            i=slice((k%16)*n//16,(k%16+1)*n//16); p=np.exp(th)/np.exp(th).sum(); ra=p[a[i]]/base[a[i]]; AA=A[i]; act=np.where(AA>0,ra<1.2,ra>.8)
            g=np.zeros(3); c=(w[i]*AA*ra*act)/len(AA); np.add.at(g,a[i],c); g-=c.sum()*p; T+=1; m=.9*m+.1*g; v=.999*v+.001*g*g; th=th+rate*(m/(1-.9**T))/(np.sqrt(v/(1-.999**T))+1e-8)
    return np.exp(th)/np.exp(th).sum()
for rule in ('mixture','weighted'):
    q=np.array([run(rule,s) for s in range(20)]); print(rule,'the two bad moves, 2%% each at first, after 200 passes: mean %.3f, runs from %.3f to %.3f'%(q[:,1:].sum(1).mean(),q[:,1:].sum(1).min(),q[:,1:].sum(1).max()))
