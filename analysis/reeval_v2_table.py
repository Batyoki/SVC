"""Compare each RL run's original evaluation (eval.json, chunked reset) with the deterministic-reset re-evaluation
(eval_v2.json) and the from-scratch evaluation (eval_v2_scratch.json, no scripted prefix / tare), grouped by
task / robot / observation set (audit 2026-11-16, F4 and shortcoming 6).
    python analysis/reeval_v2_table.py   -> prints the table, writes report/review/reeval_v2_table.json
"""
import glob, json, re, statistics as st
from pathlib import Path
from svc.rl import tasks

ROOT = Path(__file__).resolve().parents[1]
rows = {}
for p in sorted(glob.glob(str(ROOT / "data/rl/*/*/eval_v2.json")) + glob.glob(str(ROOT / "data/rl_tasks/weight_sort/*/*/eval_v2.json"))):
    r = Path(p).parent
    t = json.load(open(r / "args.json")).get("task", "grasp"); s = tasks.success(t)
    e0, e1 = json.load(open(r / "eval.json")), json.load(open(p))
    e2 = json.load(open(r / "eval_v2_scratch.json")) if (r / "eval_v2_scratch.json").exists() else {}
    obs = re.sub(r"_s\d+$", "", r.name).replace("-residualgripperTrue", "")
    k = f"{t}/{r.parent.name}/{obs}"
    rows.setdefault(k, []).append(dict(seed=r.name, orig=e0.get(s, 0), v2=e1.get(s, 0), scratch=e2.get(s),
                                       tray_v2=e1.get("tray_acc"), tray_scratch=e2.get("tray_acc")))
out = {}
print(f"{'task/robot/obs':38} n  orig   det.   scratch   tray det / scratch")
for k, v in rows.items():
    m = lambda f: st.mean(x[f] for x in v if x[f] is not None) if any(x[f] is not None for x in v) else None
    out[k] = dict(n=len(v), orig=m("orig"), v2=m("v2"), scratch=m("scratch"), tray_v2=m("tray_v2"), tray_scratch=m("tray_scratch"), runs=v)
    f = lambda x: "  -  " if x is None else f"{x:.3f}"
    print(f"{k:38} {len(v)}  {f(out[k]['orig'])} {f(out[k]['v2'])} {f(out[k]['scratch'])}    {f(out[k]['tray_v2'])} / {f(out[k]['tray_scratch'])}")
(ROOT / "report/review/reeval_v2_table.json").write_text(json.dumps(out, indent=1))
