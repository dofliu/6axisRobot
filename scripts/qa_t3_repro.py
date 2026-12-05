"""QA 抽查重現：T301（故障注入平台）與 T208c（恢復策略）的子集，逐回合比對報告 JSON。

* T301：經 `scripts/t301_report._job`（同一 FaultInjector／run_place_episode 路徑）重跑
  2 策略（腳本 FSM、SAC＋示範 s1）× 9 情境 × 種子 1000–1019（＝360 回合），
  比對 success / drop / collision / tipped / 故障統計，以及 e_xy_final、tau_ratio。
* T208c：經 `scripts/t208c_report._job` 重跑 4 方法 × 10 情境 × 種子 1000–1019（＝800 回合），
  比對 success / escalated / reason / fallback / 事件種類序列，以及 e_xy_final、t_done、trk_max。

* 保留種子 2000–2049（報告未用）：4 方法 × 8 個可恢復情境＝1600 回合，檢查恢復率能否外推到調參種子以外。

報告的種子以 50 個一組在同一個 env 內依序執行；本腳本取每組前 20 個，執行順序是原順序的前綴。

PYTHONPATH=.:scripts python3 scripts/qa_t3_repro.py [procs]
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t208c_report as RC  # noqa: E402
import t301_report as RF  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
REF_F = DATA / "2026-12-05_T301.json"
REF_C = DATA / "2026-12-05_T208c.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-05_T3_repro.json"
SEEDS = list(range(1000, 1020))
# 保留種子（報告未使用、門檻 e_col 與修正都在 1000–1199 上決定）：檢查恢復率是否外推
HOLD = list(range(2000, 2050))
HOLD_SCEN = ["none", "move", "slip_tr", "no_close", "no_open", "drop_tr", "bump", "obstacle"]
RAW = Path(os.environ.get("QA_RAW", "/nonexistent/qa_t3_raw.json"))  # 可選：原始結果快取


def _job(j):
    kind, args = j
    return kind, (RF._job(args) if kind == "F" else RC._job(args))  # "C" 與 "H" 皆走 T208c


def _js(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _rel(a, b):
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-9)


def _ev(r):
    return [(e["kind"], e["phase"], round(float(e["t"]), 6)) for e in r["events"]]


def main(procs: int = 4):
    reff = json.loads(REF_F.read_text(encoding="utf-8"))
    refc = json.loads(REF_C.read_text(encoding="utf-8"))
    jobs = [("C", (m, sc, SEEDS)) for sc in RC.SCEN for m in RC.METHODS]
    jobs += [("F", (n, sc, SEEDS)) for sc in RF.SCEN for n in RF.POLICIES]
    jobs += [("H", (m, sc, HOLD)) for sc in HOLD_SCEN for m in ("scripted", "scripted_rec", "rl", "rl_fb")]
    t0 = time.time()
    if RAW.exists():
        res = json.loads(RAW.read_text())
    else:
        with Pool(procs) as pool:
            res = _js(pool.map(_job, jobs, chunksize=1))
        if RAW.parent.exists():
            RAW.write_text(json.dumps(res))
    wall = time.time() - t0
    hold = [r for kind, payload in res if kind == "H" for r in payload]
    res = [x for x in res if x[0] != "H"]

    rf = {(r["policy"], r["scen"], r["seed"]): r for r in reff["episodes"]}
    rc = {(r["method"], r["scen"], r["seed"]): r for r in refc["episodes"]}
    rows_f, rows_c = [], []
    for kind, payload in res:
        for r in _js(payload):
            if kind == "F":
                ref = rf[(r["policy"], r["scen"], r["seed"])]
                same = all(r[k] == ref[k] for k in ("success", "drop", "collision", "tipped")) \
                    and r["faults"] == ref["faults"]
                rows_f.append({"policy": r["policy"], "scen": r["scen"], "seed": r["seed"], "same_discrete": same,
                               "rel_e_xy": _rel(r["e_xy_final"], ref["e_xy_final"]),
                               "rel_tau": _rel(r["tau_ratio"], ref["tau_ratio"])})
            else:
                ref = rc[(r["method"], r["scen"], r["seed"])]
                same = all(r[k] == ref[k] for k in ("success", "escalated", "reason", "fallback", "trigger")) \
                    and _ev(r) == _ev(ref)
                rows_c.append({"method": r["method"], "scen": r["scen"], "seed": r["seed"], "same_discrete": same,
                               "rel_e_xy": _rel(r["e_xy_final"], ref["e_xy_final"]),
                               "rel_t_done": _rel(r["t_done"], ref["t_done"]),
                               "rel_trk": _rel(r["trk_max"], ref["trk_max"])})

    def summ(rows, keys):
        return {"n": len(rows), "same_discrete": sum(r["same_discrete"] for r in rows),
                **{f"max_{k}": max(r[k] for r in rows) for k in keys},
                "mismatch": [r for r in rows if not r["same_discrete"]]}

    hs = {}
    for r in hold:
        d = hs.setdefault(r["method"], {}).setdefault(r["scen"], {"n": 0, "success": 0, "escalated": 0, "silent": 0})
        d["n"] += 1
        d["success"] += bool(r["success"])
        d["escalated"] += bool(r["escalated"])
        d["silent"] += bool(not r["success"] and not r["escalated"])
    out = {"wall_s": wall, "holdout_seeds": [HOLD[0], HOLD[-1]], "holdout": hs, "seeds": [SEEDS[0], SEEDS[-1]],
           "T301": summ(rows_f, ("rel_e_xy", "rel_tau")),
           "T208c": summ(rows_c, ("rel_e_xy", "rel_t_done", "rel_trk"))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k in ("T301", "T208c"):
        s = out[k]
        print(k, {a: b for a, b in s.items() if a != "mismatch"}, "mismatch", len(s["mismatch"]))
    for m, d in hs.items():
        print(m, {k: (v["success"], v["escalated"], v["silent"]) for k, v in d.items()})
    print(f"wall {wall:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
