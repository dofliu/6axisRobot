"""F003：T305a 班次在 F003 預設開啟下是否與 T305a 報告逐位元相同（無反向舊接觸點時修正不動作）。

用法：PYTHONPATH=. python3 scripts/f003_shift_check.py [cond] [seed]（預設 saturated 1；牆鐘 ≈ 10–15 分鐘）
結果寫 data/f003_runs/t305a_<cond>_s<seed>.json（含鬆爪檢查/清除次數與比對欄位）。
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

KEYS = ("finished", "sorted", "n_arrived", "n_sched", "backlog_end", "n_blocked", "wip_end", "t_end",
        "pallet_err_xy_max", "pallet_tilt_max", "t_interlock", "n_cycles", "torque_util", "pretouch_stops",
        "fin_times", "cycle_done", "alarms", "operator")
CONDS = {"balanced": {"T_a": 24.0}, "saturated": {"T_a": 15.0}}


def main():
    cond = sys.argv[1] if len(sys.argv) > 1 else "saturated"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    from sixaxis.shift import ShiftCell, ShiftConfig

    w = time.time()
    c = ShiftCell(scfg=ShiftConfig(seed=seed, T_shift=1800.0, **CONDS[cond], ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False))
    try:
        m = c.run()
        rf = c.s.g.release_fix
        purges, checks = list(rf.log), rf.n_checks
    finally:
        c.close()
    ref = next(r for r in json.loads(Path("data/2026-12-08_T305a.json").read_text())["runs"]
               if r["cond"] == cond and r["seed"] == seed)
    same = {k: m.get(k) == ref.get(k) for k in KEYS}
    out = {"cond": cond, "seed": seed, "numpy": np.__version__, "wall": time.time() - w, "release_checks": checks,
           "release_purges": purges, "identical": all(same.values()), "same": same,
           "new": {k: m.get(k) for k in KEYS if k not in ("fin_times", "cycle_done")},
           "ref": {k: ref.get(k) for k in KEYS if k not in ("fin_times", "cycle_done")}}
    p = Path(f"data/f003_runs/t305a_{cond}_s{seed}.json")
    p.write_text(json.dumps(out, default=float, indent=1))
    print(json.dumps({k: out[k] for k in ("cond", "seed", "wall", "release_checks", "identical")}, default=float),
          len(purges), "purges")


if __name__ == "__main__":
    main()
