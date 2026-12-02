"""Closed-loop counterfactual on the L2 RECORDED schedule (no ROS): tick times and which message (j, seq, stamp) each robot
used come from the log of the M5-on run; positions, reports and commands are recomputed in closed loop by the variant."""
# Note for readers of this repository: this script made the closed-loop replay counts of the replay-variants table
# (docs/supplement/evidence/replay-variants.md). Its input, the ROS 2 run logs, was lost, so it cannot be rerun here; the
# paths below are those of the working copy it was written in. The directory name redteam_e7 is the original one:
# the script was written for the AI review of the first ROS 2 batch.
import sys,json,time; from pathlib import Path; import numpy as np, pandas as pd
H=Path.home()/'mrdc-e7b'
for p in ('src','ros2_ws/src/mrdc_ros','experiments'): sys.path.insert(0,str(H/p))
from mrdc.messages import NeighborMsg
from mrdc.controllers.cbf import M5,M0,Prepared,SafetyFilter
from mrdc.controllers.cbf_e6 import SafetyFilterE6
from mrdc_ros.common import Config,build_scenario,build_controller
from qpsolvers import solve_qp
NS=1e9; RUNS=Path.home()/'mrdc-e7/results/e7/runs'; COL=1.08
class Cap:
    def __init__(s,inner,cap): s.inner,s.cap=inner,cap; s.needs_report=inner.needs_report; s.name='cap'
    def prepare(s,x,m,t,d):
        p=s.inner.prepare(x,m,t,d); return Prepared(p.positions,np.minimum(p.d_safe,d+s.cap),p.one_sided,p.n_rep_missing,p.n_never_heard)
class NoDbl(M5):
    def prepare(s,x,msgs,t,d):
        b=super().prepare(x,msgs,t,d); r=b.d_safe.copy()
        for k,m in enumerate(msgs):
            a=m.age(t); rp=s.a_cap if (m.t_rep is not None and m.a_ji_rep is None) else m.a_ji_rep
            r[k]=d+s.v_max*(a+(a if m.t_rep is None else rp))
        return Prepared(b.positions,r)
class Sym(M5):
    def prepare(s,x,msgs,t,d):
        pos=np.array([m.state[:2] for m in msgs],float).reshape(-1,2); return Prepared(pos,np.array([d+2*s.v_max*m.age(t) for m in msgs]))
class OneA(M5):
    def prepare(s,x,msgs,t,d):
        pos=np.array([m.state[:2] for m in msgs],float).reshape(-1,2); return Prepared(pos,np.array([d+s.v_max*m.age(t) for m in msgs]))
class NormSlack(SafetyFilter):
    def _slack(s,un,G,b,box):
        n=np.linalg.norm(G,axis=1,keepdims=True)
        return super()._slack(un,G/n*2.0*1.3,b/n[:,0]*2.0*1.3,box)   # rows in rate-of-distance units, same scale as a row at d=d_safe
def variant(name,ctrl):
    v,am,ac=ctrl.mitigation.v_max,ctrl.mitigation.a_max,ctrl.mitigation.a_cap
    if name=='M5': return ctrl
    if name.startswith('cap'): ctrl.mitigation=Cap(M5(v,am,ac),float(name[3:])); return ctrl
    if name=='nodbl': ctrl.mitigation=NoDbl(v,am,ac); return ctrl
    if name=='sym': ctrl.mitigation=Sym(v,am,ac); return ctrl
    if name=='oneA': ctrl.mitigation=OneA(v,am,ac); return ctrl
    if name.startswith('rho'): ctrl.rho=float(name[3:]); return ctrl
    if name=='norm': return NormSlack(ctrl.nominal,ctrl.d_safe,ctrl.v_max,gamma=ctrl.gamma,mitigation=ctrl.mitigation)
    if name in('layered','weighted','stop'): return SafetyFilterE6.from_filter(ctrl,fallback=name)
    raise ValueError(name)
def load(seed):
    d=RUNS/f's{seed}_M5'; rb={}
    for f in sorted(d.glob('robots_p*.npz')):
        z=np.load(f)
        for k in z.files:
            if k.split('_')[0] in('tick','use','state'):
                n,i=k.rsplit('_',1); rb.setdefault(int(i),{})[n]=z[k]
    return d,rb
def run(seed,name):
    d,rb=load(seed); cfg=Config.load(d/'config.json'); sc=build_scenario(cfg); t0=float(cfg.t0_ns)
    ids=sorted(rb); C={i:variant(name,build_controller(cfg,sc,i)) for i in ids}
    used={}
    for i in ids:
        U=rb[i]['use']; dd={}
        for k,j,seq,st in zip(U[:,0].astype(int),U[:,1].astype(int),U[:,2].astype(int),U[:,3]): dd.setdefault(k,[]).append((j,seq,st))
        used[i]=dd
    ev=sorted((rb[i]['tick'][k,2],i,k) for i in ids for k in range(len(rb[i]['tick'])))
    bp={i:([t0],[rb[i]['state'][0,1:3].copy()],[np.zeros(2)]) for i in ids}   # t, p, u
    rep={i:{} for i in ids}  # j -> {k: (t_rep, ages)}
    def posat(j,t):
        T,P,U=bp[j]; k=np.searchsorted(T,t,side='right')-1
        if k<0: return P[0]
        return P[k]+U[k]*((t-T[k])/NS)
    x0={i:rb[i]['state'][0,1:3].copy() for i in ids}
    err=0.0
    for act,i,k in ev:
        pos=posat(i,act); t=(act-t0)/NS; msgs=[]
        for j,seq,st in used[i].get(k,[]):
            pj=posat(j,st) if st>=t0 else x0[j]
            kw={}
            if seq>=1 and (seq-1) in rep[j]:
                tr,ag=rep[j][seq-1]; kw=dict(t_rep=tr,a_ji_rep=ag.get(i))
            msgs.append(NeighborMsg(j,np.array(pj,float),np.zeros(2),(st-t0)/NS,**kw))
        u=np.asarray(C[i].compute(i,pos,msgs,t),float)
        n=np.linalg.norm(u)
        if n>cfg.v_max: u=u*cfg.v_max/n
        rp=C[i].report()
        if rp is not None: rep[i][k]=rp
        T,P,U=bp[i]; T.append(act); P.append(pos); U.append(u)
        if name=='M5': err=max(err,float(np.abs(u-rb[i]['tick'][k,7:9]).max()))
    ts=t0+np.arange(int(cfg.duration/0.001)+1)*1e6
    Q=[]
    for i in ids:
        T=np.array(bp[i][0]);Pp=np.array(bp[i][1]);Uu=np.array(bp[i][2]); k=np.clip(np.searchsorted(T,ts,side='right')-1,0,None)
        Q.append(Pp[k]+Uu[k]*((ts-T[k])/NS)[:,None])
    Q=np.stack(Q,1); iu,ju=np.triu_indices(10,1); md=np.linalg.norm(Q[:,iu]-Q[:,ju],axis=-1).min()
    st=[C[i].stats for i in ids]
    return dict(seed=seed,variant=name,collided=bool(md<COL-1e-9),min_dist=float(md),n_inf=sum(s.n_infeasible for s in st),err=err)
if __name__=='__main__':
    names=sys.argv[1].split(','); out=H/'redteam/cl_runs.csv'
    done=set()
    if out.exists():
        z=pd.read_csv(out); done=set(zip(z.seed,z.variant))
    for nm in names:
        for s in range(95000,95030):
            if (s,nm) in done: continue
            t=time.time(); r=run(s,nm); r['wall']=time.time()-t
            pd.DataFrame([r]).to_csv(out,mode='a',header=not out.exists(),index=False)
        z=pd.read_csv(out); g=z[z.variant==nm]
        print(nm,'collided',int(g.collided.sum()),'/',len(g),'md med %.3f min %.3f'%(g.min_dist.median(),g.min_dist.min()),'inf %.0f'%g.n_inf.mean(),'err %.1e'%g.err.max(),'wall %.1f'%g.wall.mean(),flush=True)
