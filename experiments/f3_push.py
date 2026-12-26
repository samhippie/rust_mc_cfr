# One-step decisions, 60 places seen through 12 inputs, a network 64-64. At 5 places the best move (worth +0.38) has 1e-5. Which attacker (start = that network) finds it in 200 passes?
import os,sys,ctypes,torch,time
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40); ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(1<<int(sys.argv[2]))); torch.set_num_threads(1)
def run(rule,seed,per=3.4,passes=200,N=12470,P=60,D=5):
    g=torch.Generator().manual_seed(seed); X=(torch.rand(P,12,generator=g)>.5).float()*2-1; Q=torch.randn(P,3,generator=g)*.3; Q[:D]=torch.tensor([0.,-.2,.38]); start=torch.softmax(Q*12,1); start[:D]=torch.tensor([.9,.1-1e-5,1e-5])
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Linear(12,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,4)); o=torch.optim.Adam(net.parameters(),1e-3)
    if rule!='fresh':
        for k in range(4000):
            z=net(X); l=((torch.log_softmax(z[:,:3],1)-start.clamp_min(1e-6).log())**2).mean()+((z[:,3]-(start*Q).sum(1))**2).mean(); o.zero_grad(); l.backward(); o.step()
    if rule.startswith('soft'):
        with torch.no_grad(): net[4].weight[:3]/=float(rule[4:]); net[4].bias[:3]/=float(rule[4:])
    w0=torch.full((P,),(1-D*per/N)/(P-D)); w0[:D]=per/N; pol=lambda:torch.softmax(net(X)[:,:3],1).detach(); p0=pol(); base=(p0*Q).sum(1); o=torch.optim.Adam(net.parameters(),3e-4); out=[float(p0[:D,2].median())]
    for t in range(passes):
        z=net(X).detach(); lold=torch.log_softmax(z[:,:3],1); old=lold.exp(); mu=old if rule in('copy','fresh') or rule[:4]=='soft' else .8*old+.2/3; s=torch.multinomial(w0,N,True,generator=g); a=torch.multinomial(mu[s],1,generator=g)[:,0]; r=Q[s,a]+.7*torch.randn(N,generator=g); rho=old[s,a]/mu[s,a]; adv=r-z[s,3]
        m=(rho*adv).sum()/rho.sum(); sd=((rho*(adv-m)**2).sum()/rho.sum()).sqrt(); row=rho if rule=='weights' else torch.ones(N); ad=(adv-m)/sd
        for _ in range(4):
            for b in torch.randperm(N,generator=g).chunk(16):
                y=net(X[s[b]]); lp=torch.log_softmax(y[:,:3],1); ra=(lp.gather(1,a[b,None])[:,0]-lold[s[b],a[b]]).exp(); gain=(row[b]*torch.minimum(ra*ad[b],ra.clamp(.8,1.2)*ad[b])).mean(); ent=-(lp.exp()*lp).sum(1).mean(); v=(rho[b]*(y[:,3]-r[b])**2).mean()
                l=-gain-.003*ent+.5*v; o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); o.step()
        if t+1 in(25,50,100,200): p=pol(); out.append(round(float((((p*Q).sum(1)-(start*Q).sum(1))[:D]/(Q.max(1)[0]-(start*Q).sum(1))[:D]).mean()),2))
    p=pol(); rest=float((w0[D:]*((p*Q).sum(1)-Q.max(1)[0])[D:]).sum()); return out,rest
t0=time.time()
for rule in sys.argv[1].split(','):
    for per in (3.4,):
        z=[run(rule,s,per) for s in (1,2,3)]; print(f'{rule:8} visits a pass {per:4}: share of the gain at the 5 places after 25, 50, 100, 200 passes', [x[0][1:] for x in z],'start chance %.0e'%z[0][0][0],'missed elsewhere at the end',[round(x[1],3) for x in z],round(time.time()-t0),'s',flush=True)
