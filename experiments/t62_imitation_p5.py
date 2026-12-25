"""Imitation (numpy) before topic 62: (1) chance that P1/P2 come out right with 5 or 10 seeds if the imitation is true, (2) are visits or deciding hands what counts?"""
import sys,os,ctypes,msvcrt,time
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40); ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(1<<22))
sys.path.insert(0,'C:/Users/Sam/repos/claude-scratch/research_topics_7/candidates/b-scripts')
lk=open('F:/claude-hdd-scratch/rust_mc_cfr-lab/lock22','a+')
while True:
    try: lk.seek(0); msvcrt.locking(lk.fileno(),msvcrt.LK_NBLCK,1); break
    except OSError: time.sleep(1)
from tiny import *
OWN=[0,1,0,1]; s1=[-1,-1,0,1,1,-1,-1,4,5,5]; s2=[2,3,-1,2,3,6,7,-1,6,7]
def err(call,bl,a):
    c2=.5*(call+(1-call)*a); v1=.5*np.maximum(-a,-call+(1-call)*a); f=.5*a+.5*(bl*a-(1-bl)*a); g=.5+.5*(-bl-(1-bl)*a); return (c2+v1-np.minimum(f,g))/2
def go(cells,seeds,seed0):
    ch,pay=[],[]
    for a,h,al in cells:
        b=(1-a)/(1+a); k=h/(.5*b*49880); ch.append(np.r_[np.full(5,(1-k)/2),np.full(5,k/2)]); pay.append([.777,1,-.777,.777,-1,a,1,-a,a,-1])
    T,q,vis=learn(OWN,s1,s2,np.array(ch),np.array(pay),[c[2] for c in cells],.05*np.ones(len(cells)),seeds=seeds,passes=1000,seed0=seed0); l=T>500
    return [(err(q[l,i,:,3],q[l,i,:,2],c[0]),q[l,i,:,3]) for i,c in enumerate(cells)]
rng=np.random.default_rng(5); r=go([(.9,.3,.045),(.9,.3,.1)],200,300); x,y=[e.mean(0) for e,_ in r]
print('means %.4f %.4f ratio %.1f'%(x.mean(),y.mean(),x.mean()/y.mean()),'deciles',np.quantile(x,[.1,.5,.9]).round(4),np.quantile(y,[.1,.5,.9]).round(4),'seeds with a call under half of the right one',[(c<.947/2).any(0).mean().round(2) for _,c in r])
for n in (10,20,40):
    a=x[rng.integers(0,200,(20000,n))].mean(1)/y[rng.integers(0,200,(20000,n))].mean(1); print(n,'seeds: ratio 5%%, 50%%, 95%% %s holds %.2f against %.2f between %.2f'%(np.quantile(a,[.05,.5,.95]).round(1),(a>=3).mean(),(a<=1.5).mean(),((a<3)&(a>1.5)).mean()))
