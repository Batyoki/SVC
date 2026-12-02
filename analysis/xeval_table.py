import re, glob, json, numpy as np
def succ(path):
    l=[x for x in open(path) if 'All task succ' in x][-1]
    return np.array([float(v) for v in re.findall(r'\d\.\d\d', l)])
def latest(pat):
    fs=sorted(glob.glob(pat)); fs=[f for f in fs if any('All task succ' in x for x in open(f))]
    return succ(max(fs, key=lambda f:int(re.findall(r'_(\d+)\.log$',f)[0]))) if fs else None
# (sweep, index) per trained condition and seed
cells={'oracle':[('libero_svc',21),('libero_svc',22),('libero_svc',23),('libero_svc_more',14),('libero_svc_more',15)],
       'svc_point':[('libero_svc',15),('libero_svc',16),('libero_svc',17),('libero_svc_more',10),('libero_svc_more',11)]}
R={}
for tr,lst in cells.items():
    for s,(sw,i) in enumerate(lst):
        R[(tr,tr,s)]=latest(f'outputs/slurm/train_{sw}_{i}_*.log')
        for te in ('oracle','svc_point','plain'):
            if te==tr: continue
            v=latest(f'outputs/slurm/xeval_{sw}_{i}_{te}_36408.log')
            if v is not None: R[(tr,te,s)]=v
plain=[latest(f'outputs/slurm/train_libero_main_{i}_*.log') for i in (0,1,2)]+[latest(f'outputs/slurm/train_libero_svc_more_{i}_*.log') for i in (0,1)]
rng=np.random.default_rng(0)
def boot(d, n=10000):   # hierarchical bootstrap over seeds then tasks; d: seeds x tasks
    d=np.asarray(d); m=[]
    for _ in range(n):
        ss=d[rng.integers(0,len(d),len(d))]; m.append(np.mean([x[rng.integers(0,10,10)].mean() for x in ss]))
    return np.percentile(m,[2.5,97.5])
out={}
print(f"{'trained on':10s} {'tested with':12s} per-seed success                     mean   ")
for tr in ('oracle','svc_point'):
    for te in (tr, 'svc_point' if tr=='oracle' else 'oracle', 'plain'):
        ks=sorted(k for k in R if k[0]==tr and k[1]==te)
        v=np.array([R[k] for k in ks]); ps=v.mean(1)
        out[f'{tr}->{te}']=dict(per_seed=ps.round(3).tolist(), mean=float(ps.mean()))
        print(f"{tr:10s} {te:12s} {' '.join(f'{x:.3f}' for x in ps):38s} {ps.mean():.3f}")
print(f"{'plain':10s} {'plain':12s} {' '.join(f'{x.mean():.3f}' for x in plain):38s} {np.mean([x.mean() for x in plain]):.3f}")
print()
for tr,te in (('oracle','svc_point'),('svc_point','oracle'),('oracle','plain'),('svc_point','plain')):
    seeds=sorted(k[2] for k in R if k[0]==tr and k[1]==te)
    d=np.array([R[(tr,te,s)]-R[(tr,tr,s)] for s in seeds])
    lo,hi=boot(d); out[f'delta {tr}->{te} vs matched']=dict(mean=float(d.mean()),ci95=[float(lo),float(hi)],n_seeds=len(seeds))
    print(f'swap {tr:9s} -> {te:9s}: change vs matched {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  ({len(seeds)} seeds, paired)')
# oracle-trained tested with current vs svc-trained tested with current (the deploy-on-current comparison)
a=np.array([R[('oracle','svc_point',s)] for s in range(5)]); b=np.array([R[('svc_point','svc_point',s)] for s in range(5)])
d=a-b; lo,hi=boot(d); print(f'deploy on current: trained-on-perfect minus trained-on-current {d.mean():+.3f} 95% CI [{lo:+.3f},{hi:+.3f}]')
a2=np.array([R[('svc_point','oracle',s)] for s in range(5)]); c=np.array([R[('oracle','oracle',s)] for s in range(5)])
d=a2-c; lo,hi=boot(d); print(f'deploy on perfect touch: trained-on-current minus trained-on-perfect {d.mean():+.3f} 95% CI [{lo:+.3f},{hi:+.3f}]')
pl=np.array(plain); out['plain']=[float(x.mean()) for x in plain]; d=a-pl; lo,hi=boot(d); print(f'trained-on-perfect deployed on current minus plain policy {d.mean():+.3f} 95% CI [{lo:+.3f},{hi:+.3f}]')
json.dump(out, open('data/xeval_stage/xeval_results.json','w'), indent=1)
