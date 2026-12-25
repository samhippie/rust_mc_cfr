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
t=time.time(); rng=np.random.default_rng(3)
C=[(.777,h,al) for h in (10,1,.3) for al in (.045,.1)]
for c,(e,call) in zip(C,go(C,60,50)):
    s=e.mean(0); m5=s[rng.integers(0,60,(20000,5))].mean(1); m10=s[rng.integers(0,60,(20000,10))].mean(1)
    print(c,'mean %.4f'%s.mean(),'by seed, deciles',np.quantile(s,[.1,.5,.9]).round(4),'| five seeds: >=.05 %.2f <=.02 %.2f | ten: >=.05 %.2f <=.02 %.2f'%((m5>=.05).mean(),(m5<=.02).mean(),(m10>=.05).mean(),(m10<=.02).mean()),flush=True)
print('visits or deciding hands: a, bluffs a pass, visits a pass, share of bluffs | error, error over never calling, seeds with a call under half of the right one, readings')
C=[(a,h,al) for a in (1/3,.777,.96) for h in (.1,.3,1,3,10) for al in (.045,.1)]
for c,(e,call) in zip(C,go(C,20,80)):
    a,h,al=c; p,b=2*a/(1+a),(1-a)/(1+a); low=call<p/2
    print(f'a {a:.3f} bluffs {h:<4} visits {h*(1+b)/b:7.1f} share {b/(1+b):.2f} right call {p:.2f} pull {al:<5} | {e.mean():.4f} {e.mean()/err(0.,b,a):.3f} seeds {low.any(0).sum():2d} readings {100*low.mean():.0f}% call mean {call.mean():.2f}',flush=True)
print('%.0f s'%(time.time()-t))
