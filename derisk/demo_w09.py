"""Running example for the paper (Sections 3-5): one SHOTSTOP-A6 run on development workload W09, simulation (SIM
truth, dev usage model), no drift, seed tag DEMO/0. Illustration only; no hypothesis.

    .venv/Scripts/python.exe -X utf8 derisk/demo_w09.py   -> results/DEMO_W09.json
"""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
from shotstop import amend_a5 as A5, engine as E, m1_config as M, m1_sources as S, ueb as U
from shotstop import m1_conf_r as R
R.setup()
L = E.load("W09", cand_dir=S.write_source("SIM", "W09", S.sim_dist))
with A5.streams(L, lambda c: M.rng_for("DEMO", "W09", "SIM", f"stream/{c}", 0)), U.family():
    out = U.run_versioned(L, lambda: A5.run_a5(L, None, **M.SHOTSTOP, rule="log", term=None, cap_mult=R.CAP))
res, vers = out
print("time", res["time"], "rounds", res["rounds"], "shots", res["shots"])
r0 = res["reports"]
print("---")
for q, v in vers.items():
    print(f"{q:18s} {v['type']:5s} cert={v['certified']} prefix={v['prefix']}")
json.dump({"time": res["time"], "rounds": res["rounds"], "shots": res["shots"],
           "versions": {q: {"type": v["type"], "certified": v["certified"], "prefix": v["prefix"]} for q, v in vers.items()}},
          open(ROOT / "results" / "DEMO_W09.json", "w"), indent=1)
