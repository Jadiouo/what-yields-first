"""Post hoc, indicative: the share of a demanded violation that the original distance of a new-data neighbour bears,
in a one-dimensional case with the nested constraints of the split form (Section 2.3 / 7.4 of the RAS manuscript).
Same QP structure as SafetyFilterE6 (one slack per row; original rows weight rho, enlarged rows rho*w; rho = 1e4).
Expected: equal relaxation 1/2; split form w/(1+2w) while the demand is within the silent neighbour's added distance."""
# 1D nested model with the real QP structure of SafetyFilterE6 (rows G u <= b, own slack each, weight rho or rho*w)
import numpy as np
from qpsolvers import solve_qp
rho=1e4
def solve(rows):  # rows: list of (g, b, weight)
    m=len(rows); P=np.diag([2.0]+[2*rho*wt for _,_,wt in rows]); q=np.zeros(1+m)
    A=np.zeros((m,1+m)); bb=np.zeros(m)
    for k,(g,b,wt) in enumerate(rows): A[k,0]=g; A[k,1+k]=-1; bb[k]=b
    lb=np.r_[-1e3,np.zeros(m)]; ub=np.r_[1e3,np.full(m,np.inf)]
    return solve_qp(P,q,A,bb,lb=lb,ub=ub,solver="osqp" if False else "quadprog")[0]
# stale j on the left demands u >= aj (enlarged) ; original u >= aj - Dj. fresh k demands u <= ak (enlarged), original u <= ak + Dk
def run(D, Dj, Dk, w, form):
    aj, ak = D/2, -D/2
    if form=="equal":   rows=[(-1,-aj,1),(1,ak,1)]                       # one row per neighbour (enlarged), weight rho
    else:               rows=[(-1,-(aj-Dj),1),(1,ak+Dk,1),(-1,-aj,w),(1,ak,w)]  # original rows rho, enlarged rows rho*w
    u=solve(rows)
    viol_k=max(0,u-(ak+Dk)); viol_j=max(0,(aj-Dj)-u)
    return u, viol_k, viol_j
for D,Dj,Dk in [(1.0,2.0,0.0),(1.0,2.0,0.05),(3.0,1.0,0.0)]:
    print(f"D={D} Dj={Dj} Dk={Dk}")
    u,vk,vj=run(D,Dj,Dk,1,"equal"); print(f"  equal      : fresh-k original violation {vk:.4f} share {vk/D:.3f} | stale-j original {vj:.4f}")
    for w in [1,0.3,0.1,0.03,0.01]:
        u,vk,vj=run(D,Dj,Dk,w,"split"); print(f"  split w={w:<5}: fresh-k {vk:.4f} share {vk/D:.4f}  pred w/(1+2w)={w/(1+2*w):.4f} | stale-j {vj:.4f}")
