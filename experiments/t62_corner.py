"""How hard do the loss's three parts push a move's logit when its chance p is tiny? Two moves, reference 2.5% (copy at p, 5% share), the move is better by d."""
import numpy as np
d,al=.223,.045
for p in (1e-1,1e-2,1e-3,1e-4,1e-5,1e-6):
    r=.95*p+.025; pi=np.array([1-p,p]); ref=np.array([1-r,r]); l=np.log(pi/ref); K=(pi*l).sum()
    print(f"p {p:.0e}: gain pushes up {p*(1-p)*d:.1e}, pull KL(policy, reference) {-al*p*(l[1]-K):.1e}, the other way round, KL(reference, policy) {al*(r-p):.1e}")
