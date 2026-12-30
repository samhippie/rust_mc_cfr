"""F7: does a reading ever decide otherwise than an exact scoring?   python f7_decide.py > ../results/f7-decide.out
Uses a prototype of /freecheck that also scores what it reads (F:/claude-hdd-scratch/theory/F7/proto, not in the repository; its runs are the option's own). `size` is the payoff range."""
import subprocess,os,csv,numpy as np
L="F:/claude-hdd-scratch/theory/F7/proto-target/release/lab.exe"
B="pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse/freecheck:"
games=["kuhn","leduc:cap=1","liars-dice:sides=3:dice=1-1","goofspiel:4:info=winners","duel:seed=1050928"]+[r["name"] for r in csv.DictReader(open("C:/Users/Sam/repos/pokemon-cfr-theory/code/rust_mc_cfr-lab/results/f4-quiet-games.csv",encoding="utf-8")) if r["set"]=="fresh" and int(r["nodes"])<1500][::3]
D=[]
for g in games:
  i=subprocess.run([L,"info",g],capture_output=True,text=True).stdout.splitlines()[1].split(", "); size=float(i[10])-float(i[9])
  for b,n in (("0","4000"),("1","600")):
    log="F:/claude-hdd-scratch/theory/F7/dec.csv"
    if os.path.exists(log): os.remove(log)
    p=subprocess.run([L,"run","--games",g,"--algos",B+b,"--est","full","--steps",n,"--points","1","--jobs","1","--nc","plain","--events",log],capture_output=True,text=True,env=dict(os.environ,F7_CHECK="1"))
    ev={int(x["step"]):float(x["anchor"]) for x in csv.DictReader(open(log))}
    for l in p.stderr.splitlines():
        v=l.split(",")
        if v[0]=="CHK" and int(v[1]) in ev:
            a=ev[int(v[1])]; r,x,pl=float(v[3]),float(v[4]),float(v[5]); D.append((a/size,r<=a/2,x<=a/2,pl<=a/2,r/size,x/size))
D=np.array(D,float); print(len(games),"games",len(D),"decisions on the average")
for lo,hi in((1e-9,9),(1e-12,1e-9),(1e-13,1e-12),(1e-14,1e-13),(0,1e-14)):
    k=(D[:,0]>lo)&(D[:,0]<=hi); d=D[k]
    print(f"yardstick {lo:.0e}..{hi:.0e}: {k.sum()} decisions, reading decides otherwise than the precise scoring {int((d[:,1]!=d[:,2]).sum())}, a normal f64 scoring {int((d[:,3]!=d[:,2]).sum())}")
