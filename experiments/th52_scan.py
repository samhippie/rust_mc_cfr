"""T52, seen afterwards: one deck, two bets, 24 and 96 cards. The first bet s, the bet after a check s2, raises 0.75 of the pot"""
import sys
import numpy as np, th52_games as P
for s2 in (.25,.5,.75,1.5):
    out=[]
    for s in (.03,.06,.1,.15,.2,.25,.33,.5,1):
        S={"b":s,"xb":s2,"bb":.75,"xbb":.75}; row=[]
        for R in (24,96):
            t=P.betting(2,S.__getitem__); g=P.poker(t,P.by_rank(range(R)),P.deck(R)); c=P.count(g,sides=False); row.append((c["rotations"],P.own_card(g,c["solution"],t)))
        out.append(f"{s}: {row[0][0]}>{row[1][0]} ({row[1][1]})")
    print("bet after a check",s2,"| first bet: count at 24 > 96 cards (shared cards at 96):"," ".join(out),flush=True)
