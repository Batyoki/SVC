"""Noise-matched perfect-contact test (novelty roadmap D1, section 7.2): policies trained on `oracle_nm`
(true contact drawn through the current estimator's fitted error model) vs the earlier cross-sensor cells.

    python analysis/nm_table.py          # uses whichever seeds have finished; writes data/xeval_stage/nm_results.json
"""
import glob, json, re
import numpy as np

def succ(path):
    l = [x for x in open(path) if 'All task succ' in x][-1]
    return np.array([float(v) for v in re.findall(r'\d\.\d\d', l.split(']', 1)[1])])

def latest(pat):
    fs = [f for f in glob.glob(pat) if any('All task succ' in x for x in open(f))]
    return succ(max(fs, key=lambda f: int(re.findall(r'_(\d+)\.log$', f)[0]))) if fs else None

cells = {'oracle': [('libero_svc', 21), ('libero_svc', 22), ('libero_svc', 23), ('libero_svc_more', 14), ('libero_svc_more', 15)],
         'svc_point': [('libero_svc', 15), ('libero_svc', 16), ('libero_svc', 17), ('libero_svc_more', 10), ('libero_svc_more', 11)]}
R = {}
for tr, lst in cells.items():
    for s, (sw, i) in enumerate(lst):
        R[(tr, tr, s)] = latest(f'outputs/slurm/train_{sw}_{i}_*.log')
        other = 'svc_point' if tr == 'oracle' else 'oracle'
        R[(tr, other, s)] = latest(f'outputs/slurm/xeval_{sw}_{i}_{other}_36408.log')
for s in range(5):
    R[('oracle_nm', 'svc_point', s)] = latest(f'outputs/slurm/xtrain_libero_nm_{s}_svc_point_*.log')
    R[('oracle_nm', 'oracle', s)] = latest(f'outputs/slurm/xeval_libero_nm_{s}_oracle_*.log')
R = {k: v for k, v in R.items() if v is not None}

rng = np.random.default_rng(0)
def boot(d, n=10000):   # hierarchical bootstrap: seeds, then tasks (paired by seed)
    d = np.asarray(d); m = []
    for _ in range(n):
        ss = d[rng.integers(0, len(d), len(d))]
        m.append(np.mean([x[rng.integers(0, 10, 10)].mean() for x in ss]))
    return np.percentile(m, [2.5, 97.5])

rows = [('oracle_nm', 'svc_point'), ('oracle', 'svc_point'), ('svc_point', 'svc_point'),
        ('oracle_nm', 'oracle'), ('oracle', 'oracle'), ('svc_point', 'oracle')]
out = {}
print(f"{'trained on':10s} {'tested with':11s} " + ' '.join(f's{s}   ' for s in range(5)) + ' mean(all)')
for tr, te in rows:
    v = [R.get((tr, te, s)) for s in range(5)]
    ps = [None if x is None else float(x.mean()) for x in v]
    done = [x for x in ps if x is not None]
    out[f'{tr}->{te}'] = dict(per_seed=ps, mean=float(np.mean(done)) if done else None)
    print(f"{tr:10s} {te:11s} " + ' '.join('  -  ' if x is None else f'{x:.3f}' for x in ps) + f"  {np.mean(done):.3f}")
print()
nm = sorted(s for s in range(5) if ('oracle_nm', 'svc_point', s) in R)
for (a, b, label) in [(('oracle_nm', 'svc_point'), ('oracle', 'svc_point'), 'on current: noise-matched minus plain-perfect training'),
                      (('oracle_nm', 'svc_point'), ('svc_point', 'svc_point'), 'on current: noise-matched minus trained-on-current'),
                      (('oracle_nm', 'oracle'), ('oracle', 'oracle'), 'on perfect: noise-matched minus plain-perfect training'),
                      (('oracle_nm', 'svc_point'), ('oracle_nm', 'oracle'), 'noise-matched policy: current minus perfect')]:
    seeds = [s for s in range(5) if (*a, s) in R and (*b, s) in R]
    if not seeds: continue
    d = np.array([R[(*a, s)] - R[(*b, s)] for s in seeds]); lo, hi = boot(d)
    out[label] = dict(mean=float(d.mean()), ci95=[float(lo), float(hi)], seeds=seeds)
    print(f"{label:58s} {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  seeds {seeds}")
print()
print('per task (seeds with noise-matched results):')
for s in nm:
    for tr, te in rows:
        if (tr, te, s) in R: print(f"  s{s} {tr:10s}->{te:10s} " + ' '.join(f'{x:.2f}' for x in R[(tr, te, s)]))
json.dump(out, open('data/xeval_stage/nm_results.json', 'w'), indent=1)
