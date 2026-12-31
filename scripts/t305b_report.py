"""T305b 隨機故障班次評估（30 分鐘班次、飽和條件 T_a = 15 s、T_m = 30 s × 故障率 × 種子）。

條件：
* nominal：無故障（F003 後的預設行為；T305a 報告固定 F003 前行為，故重跑以配對）
* r10 / r20：Poisson 故障 λ_f = 10 / 20 次/小時（種類 `FAULT_MIX`，共同亂數：同種子的 r20 為 r10 序列在時間上壓縮）
每回合結果快取於 data/t305b_runs/<cond>_s<seed>.json（可續跑），彙總寫 data/<TAG>.json。

用法：PYTHONPATH=. python3 scripts/t305b_report.py [--procs 3] [--seeds 1 2 3] [--conds nominal r10 r20]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = "2026-12-09_T305b"
DATA = Path("data")
CACHE = DATA / "t305b_runs"
T_A = 15.0
T_SHIFT = 1800.0
RATES = {"nominal": 0.0, "r10": 10.0, "r20": 20.0}
ATTR_WIN = 300.0  # 故障 → 警報/人員呼叫的歸因窗 [s]（且不跨過下一個故障的發作）


def _logs(cell, m: dict) -> dict:
    m["m_events"] = [dict(e) for e in cell.m.events]
    m["skill_log"] = [{k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))}
                      for r in cell.skill_log]
    m["t0"] = cell.t0
    return m


def job(args):
    cond, seed = args
    out = CACHE / f"{cond}_s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    from sixaxis.shift import ShiftCell, ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    w = time.time()
    sc = ShiftConfig(seed=seed, T_a=T_A, T_shift=T_SHIFT, ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False)  # F004 前（重現報告）
    if cond == "nominal":  # 標稱：T305a ShiftCell（F003 預設）；ShiftFaultCell(λ = 0) 與其逐位元相同（測試）
        c = ShiftCell(scfg=sc)
        try:
            m = _logs(c, c.run())
        finally:
            c.close()
    else:
        c = ShiftFaultCell(scfg=sc, fcfg=FaultConfig(rate_h=RATES[cond]))
        try:
            m = c.run()
        finally:
            c.close()
    m.update(cond=cond, rate=RATES[cond], wall=time.time() - w, numpy=np.__version__)
    out.write_text(json.dumps(m, default=float))
    return m


# ---------------------------------------------------------------------- 分析
def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a),
            "min": float(a.min()), "max": float(a.max())}


def attribute(r: dict) -> list[dict]:
    """每個發作的故障：歸因窗 [t_fire, min(t_fire + ATTR_WIN, 下一個發作)) 內的警報、恢復、人員呼叫。
    結果：auto（有偵測、無人員呼叫）／operator（有人員呼叫）／absorbed（無偵測、無呼叫）。"""
    t0 = r["t0"]
    fired = sorted([f for f in r["faults"] if f["fired"]], key=lambda f: f["t_fire"])
    out = []
    for k, f in enumerate(fired):
        a = f["t_fire"]
        b = min(a + ATTR_WIN, fired[k + 1]["t_fire"] if k + 1 < len(fired) else np.inf)
        # 警報可能在發作的同一步或前一個檢查週期（觸發與偵測同一子步，紀錄時刻差 < 0.2 s）
        al = [x for x in r["alarms"] if a - 0.2 <= x["t"] < b]
        rc = [x for x in r["recoveries"] if a - 0.2 <= x["t"] < b]
        op = [x for x in r["operator"] if a - 0.2 <= x["t"] < b]
        res = "operator" if op else ("auto" if (al or rc) else "absorbed")
        # 受影響技能：發作時刻所在的技能紀錄
        k_sk = next((i for i, s in enumerate(r["skill_log"]) if s["t0"] <= a <= s["t1"]
                     and s["action"] != "intervene"), None)
        sk = r["skill_log"][k_sk] if k_sk is not None else None
        out.append({"label": f["label"], "t_fire": a - t0, "t_on": f["t_on"], "skill": f.get("skill"),
                    "result": res, "alarms": [x["kind"] for x in al], "recoveries": [x["kind"] for x in rc],
                    "operator": [x["why"] for x in op], "duration": f.get("duration"), "level": f.get("level"),
                    "skill_rec": sk, "skill_idx": k_sk})
    return out


def episode_extra(log: list[dict], k: int, t_arm: dict) -> float | None:
    """受影響技能起、同一動作直到第一次成功的各次嘗試耗時總和 − 標稱同動作平均（中間穿插的其他技能不計）：
    故障造成的手臂時間代價（中止/失敗的嘗試＋成功那次比平均多出的時間）。班末前沒有成功 → None。"""
    act = log[k]["action"]
    if not t_arm.get(act):
        return None
    tot = 0.0
    for s in log[k:]:
        if s["action"] != act:
            continue
        tot += s["t1"] - s["t0"]
        if s["ok"]:
            return tot - t_arm[act]
    return None


def unattributed_calls(r: dict) -> list[dict]:
    fired = sorted([f["t_fire"] for f in r["faults"] if f["fired"]])
    out = []
    for x in r["operator"]:
        prev = [t for t in fired if t - 0.2 <= x["t"]]
        if not prev or x["t"] - prev[-1] >= ATTR_WIN:
            out.append(x)
    return out


def machine_idle(r: dict, T: float) -> float:
    t0 = r["t0"]
    st = [e["t"] - t0 for e in r["m_events"] if e["event"] == "CYCLE_START" and 0 <= e["t"] - t0 <= T]
    busy = sum(min(s + r["T_m"], T) - s for s in st)
    return T - busy


def summarize(runs: list[dict]) -> dict:
    from sixaxis.shiftfault import loss_model
    from sixaxis.tending import door_time

    by = {(r["cond"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    nom = [by[("nominal", s)] for s in seeds if ("nominal", s) in by]
    # 標稱技能時間（成功者平均）→ 機台週期 T_c（T305a 元件模型）
    t_arm = {}
    for k in ("load", "unload", "sort", "refill"):
        v = [x["t1"] - x["t0"] for r in nom for x in r["skill_log"] if x["action"] == k and x["ok"]]
        t_arm[k] = float(np.mean(v)) if v else None
    T_c = nom[0]["T_m"] + door_time() + t_arm["unload"] + t_arm["load"] if nom else None
    out = {"t_arm_nominal": t_arm, "T_c": T_c, "door_time": door_time(), "conds": {}}
    for cond in RATES:
        rs = [by[(cond, s)] for s in seeds if (cond, s) in by]
        if not rs:
            continue
        per = []
        for r in rs:
            n = by.get(("nominal", r["seed"]))
            att = attribute(r) if cond != "nominal" else []
            ua = unattributed_calls(r) if cond != "nominal" else []
            ints = r.get("interventions", [])
            lm = loss_model(ints, T_c, T_SHIFT, r.get("t0", 0.0)) if T_c else None  # 班次窗 [t0, t0 + T]
            idle = machine_idle(r, T_SHIFT)
            row = {"seed": r["seed"], "finished": r["finished"], "sorted": r["sorted"],
                   "good": r["finished"] + r["sorted"], "scrapped": r.get("scrapped", 0),
                   "fin_interval": r["fin_interval"], "cycle_interval": r["cycle_interval"],
                   "machine_util": r["machine_util"], "machine_idle": idle, "arm_util": r["arm_util"],
                   "n_sched_faults": len(r.get("fault_sched", [])),
                   "n_fired": sum(1 for f in r.get("faults", []) if f["fired"]),
                   "n_interventions": r.get("n_interventions", 0), "downtime": r.get("downtime", 0.0),
                   "availability": r.get("availability", 1.0), "n_alarms": len(r["alarms"]),
                   "n_operator": len(r["operator"]), "n_auto": sum(1 for a in att if a["result"] == "auto"),
                   "n_op_faults": sum(1 for a in att if a["result"] == "operator"),
                   "n_absorbed": sum(1 for a in att if a["result"] == "absorbed"),
                   "unattributed_calls": [{"t": x["t"] - r["t0"], "why": x["why"]} for x in ua],
                   "audit_bad": len(r.get("audit_bad", [])),
                   "final_abnormal": len(r.get("final_audit", {}).get("abnormal", [])),
                   "errors": r["errors"], "skill_fail": r["skill_fail"], "move_skips": r.get("move_skips", 0),
                   "backlog_end": r["backlog_end"], "wall": r["wall"], "attrib": att,
                   "loss_model": lm, "tree_status": r["tree_status"]}
            if n is not None:
                row.update(d_finished=n["finished"] - r["finished"], d_sorted=n["sorted"] - r["sorted"],
                           d_good=n["finished"] + n["sorted"] - row["good"],
                           d_idle=idle - machine_idle(n, T_SHIFT))
            # 自動恢復耗時：受影響技能耗時 − 標稱同技能平均（只計自動恢復的故障）
            # 機台受限時只有上下料（關鍵路徑）的額外耗時會延後機台；分類/補料在加工空檔內做，通常被吸收
            extra, crit = [], 0.0
            for a in att:
                s = a["skill_rec"]
                a["extra"] = None
                if a["result"] == "auto" and s is not None:
                    x = episode_extra(r["skill_log"], a["skill_idx"], t_arm)
                    a["extra"] = x
                    if x is None:
                        continue
                    extra.append(x)
                    if s["action"] in ("load", "unload"):
                        crit += max(x, 0.0)
            row["auto_extra"] = extra
            row["crit_extra"] = crit
            if lm is not None:
                row["dN_pred_total"] = (lm["t_lost"] + crit) / T_c
            per.append(row)
        att_all = [a for p in per for a in p["attrib"]]
        kinds = sorted({a["label"] for a in att_all})
        by_kind = {k: {"n": sum(1 for a in att_all if a["label"] == k),
                       "auto": sum(1 for a in att_all if a["label"] == k and a["result"] == "auto"),
                       "operator": sum(1 for a in att_all if a["label"] == k and a["result"] == "operator"),
                       "absorbed": sum(1 for a in att_all if a["label"] == k and a["result"] == "absorbed")}
                   for k in kinds}
        n_f = len(att_all)
        n_auto = sum(1 for a in att_all if a["result"] == "auto")
        n_det = sum(1 for a in att_all if a["result"] != "absorbed")
        agg = {k: mean_sd([p[k] for p in per]) for k in
               ("finished", "sorted", "good", "scrapped", "fin_interval", "cycle_interval", "machine_util",
                "machine_idle", "arm_util", "n_fired", "n_interventions", "downtime", "availability",
                "n_alarms", "n_operator", "backlog_end")}
        for k in ("d_finished", "d_sorted", "d_good", "d_idle", "crit_extra", "dN_pred_total"):
            agg[k] = mean_sd([p.get(k) for p in per])
        agg["dN_pred"] = mean_sd([p["loss_model"]["dN_pred"] if p["loss_model"] else None for p in per])
        agg["t_lost_model"] = mean_sd([p["loss_model"]["t_lost"] if p["loss_model"] else None for p in per])
        ex = [x for p in per for x in p["auto_extra"]]
        extra_by_kind = {k: mean_sd([a["extra"] for a in att_all if a["label"] == k and a.get("extra") is not None])
                         for k in kinds}
        out["conds"][cond] = {
            "rate_h": RATES[cond], "seeds": [p["seed"] for p in per], "per_seed": per, "agg": agg,
            "faults_total": n_f, "auto_total": n_auto, "detected_total": n_det,
            "auto_rate": n_auto / n_f if n_f else None,
            "auto_rate_detected": n_auto / n_det if n_det else None,
            "by_kind": by_kind, "auto_extra": mean_sd(ex), "auto_extra_list": ex, "extra_by_kind": extra_by_kind,
            "unattributed_total": sum(len(p["unattributed_calls"]) for p in per),
            "audit_bad_total": sum(p["audit_bad"] for p in per),
            "final_abnormal_total": sum(p["final_abnormal"] for p in per),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--conds", nargs="+", default=list(RATES))
    ap.add_argument("--out", default=f"{TAG}.json")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for c in a.conds for s in a.seeds]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    w = time.time()
    runs = []
    with Pool(a.procs) as pool:
        for m in pool.imap_unordered(job, jobs):
            runs.append(m)
            print(f"[{time.time() - w:7.1f}s] {m['cond']} s{m['seed']}: finished {m['finished']} sorted {m['sorted']} "
                  f"int {m.get('n_interventions', 0)} A {m.get('availability', 1.0):.3f} wall {m['wall']:.0f}s",
                  flush=True)
    summ = summarize(runs)
    res = {"tag": TAG, "T_shift": T_SHIFT, "T_a": T_A, "rates": RATES, "attr_win": ATTR_WIN, "summary": summ,
           "runs": sorted(runs, key=lambda r: (r["cond"], r["seed"])), "numpy": np.__version__,
           "wall_total": time.time() - w}
    (DATA / a.out).write_text(json.dumps(res, default=float))
    print(json.dumps({c: {k: v for k, v in s.items() if k not in ("per_seed", "auto_extra_list")}
                      for c, s in summ["conds"].items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
