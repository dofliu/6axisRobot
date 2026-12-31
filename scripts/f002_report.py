"""F002 修正驗證：取料最後下降段「指尖預觸防護下降」＋「閉合前指間檢查」（`CellConfig.pretouch`，`f002=True/False`）。

配對比較（同一情境、同一故障亂數，只差 f002 旗標；兩臂皆含 F001 修正）：
  * T208d 取料前推移（move）× 整合版（guard=True）× seed 1–22（開發種子：門檻在看過這組後定案）＋ 23–44（保留種子）；
  * T304 move 故障：P1 nth 1 與 P7 nth 1–5，seed = nth（報告）、nth + 12（F001 保留）、nth + 24（本項保留）；
  * 不受影響檢查：T208d 標稱 seed 1–8、T208d 其他故障（no_close_tr / no_open_tr / drop）seed 1–2 兩臂逐位元相同；
    T304 標稱（P1/P7/P9 seed 1–2）新行為 vs data/2026-12-07_T304_exec.json（同 numpy 2.5.3）逐位元相同。
  * f002=False 臂：F001 已算過的回合（data/2026-12-08_F001.json 的 low_release=True 臂）與 HEAD 97f96a7 工作樹預先算好的
    回合（`--seed-base <jsonl>`）可匯入快取；另以新程式重跑 4 回合 f002=False 驗證與匯入結果逐位元相同（kind=verify）。

受控試驗（`--control`，`sixaxis.pretouch.push_trial`，單一物件）：
  (a) 停止距離：物件在指墊下緣離其頂面 h 時被推到指墊正下方（沿閉合軸 45 mm），h × 類別掃描；
      量測是否接觸、停止延遲、超越量 vs v/(e ω_n)、真值間隙；f002=False 對照。
  (b) 指間判據：h = 50 mm 時推移到指間偏心位置（沿指墊寬 x_g × 沿閉合軸 y_g），f002=False 的閉合結果作為真值，
      對照 f002=True 的接受/拒絕。

用法：PYTHONPATH=.:scripts python3 scripts/f002_report.py [--procs 4] [--seed-base data.jsonl]
      PYTHONPATH=.:scripts python3 scripts/f002_report.py --control [--procs 4]
      PYTHONPATH=.:scripts python3 scripts/f002_report.py --probe [--procs 4]   （推移落點重疊，寫回 JSON）
      PYTHONPATH=.:scripts python3 scripts/f002_report.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

OUT = Path("data/2026-12-08_F002.json")
OUT_CTRL = Path("data/2026-12-08_F002_control.json")
CACHE = Path("data/2026-12-08_F002.partial.jsonl")
F001_JSON = Path("data/2026-12-08_F001.json")
T304_EXEC = Path("data/2026-12-07_T304_exec.json")
DEV_SEEDS = list(range(1, 23))
HOLD_SEEDS = list(range(23, 45))
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts",
              "P9": "Machine 4 parts, then sort all objects"}
T304_CASES = [("P1", 1)] + [("P7", n) for n in range(1, 6)]
NOMINAL_SEEDS = list(range(1, 9))
OTHER = ["no_close_tr", "no_open_tr", "drop"]
VERIFY = [("t208d", "move", 2, None), ("t208d", "move", 23, None), ("t304", "P7", 25, 1), ("nominal", "nominal", 1, None)]


def _instrument():
    """F001 的重拍紀錄＋推移注入當下的穿透深度（只讀 getClosestPoints，不改模擬）：
    `_displace` 選不到與鄰物中心距 ≥ 75 mm 的落點時取分數最佳者，落點可能與鄰物重疊（瞬移後由接觸求解推開，
    物件可能自行傾倒）。紀錄 overlap_mm＝與其他物件/料盤零件的最大穿透深度（> 0 表示重疊）。"""
    from f001_report import _instrument as f

    f()
    import pybullet as pb

    from sixaxis import guard as G

    if getattr(G.CellFaultInjector, "_f002_wrapped", False):
        return
    orig = G.CellFaultInjector._displace

    def _displace(self, it, s):
        info = orig(self, it, s)
        c = self.cell
        cid = c.s.cid
        others = {o.body for o in c.items if o is not it and not o.done} | {p.body for p in c.parts}
        others.discard(it.body)  # 紅色胚料同時在 items 與 parts 中
        d = [x[8] for b in others for x in pb.getClosestPoints(it.body, b, 0.02, physicsClientId=cid)]
        info["overlap_mm"] = float(max(0.0, -min(d)) * 1e3) if d else 0.0
        return info

    G.CellFaultInjector._displace = _displace
    G.CellFaultInjector._f002_wrapped = True


def _slim(m: dict) -> dict:
    keep = ("seed", "scenario", "outcome", "success", "n_correct", "n_items", "makespan", "tree_status", "disturbed",
            "goal_ok", "pick_release", "final", "faults", "pretouch")
    s = {k: m[k] for k in keep if k in m}
    s["alarms"] = [a["kind"] for a in m.get("alarms", [])]
    s["operator"] = [o["why"] for o in m.get("operator", [])]
    s["recoveries"] = [r["kind"] for r in m.get("recoveries", [])]
    s["skills"] = [(r["action"], bool(r["ok"]), round(r["t0"], 3), round(r["t1"], 3)) for r in m.get("skills", [])]
    return s


def job(a):
    _instrument()
    kind, name, seed, nth, f2 = a
    w = time.time()
    from sixaxis.guard import CellFault, run_guard_cell
    from sixaxis.ordercell import run_order

    if kind in ("t304", "t304nom") or (kind == "verify" and name.startswith("P")):
        faults = [CellFault("move", nth=nth)] if nth else []
        m = run_order(T304_PROGS[name], seed=seed, n_tray=3, T_m=15.0, faults=faults, f002=f2, f003=False, f004=False,
                      f005=False, f006=False, f013=False)
    else:
        sc = name if kind in ("other", "verify") else ("nominal" if kind == "nominal" else "move")
        m = run_guard_cell(seed, sc, guard=True, f002=f2, f003=False, f004=False, f005=False, f006=False, f013=False)
    s = _slim(m)
    if kind == "t304nom":
        s["skills_full"] = [(r["action"], bool(r["ok"]), r["t0"], r["t1"]) for r in m.get("skills", [])]
    s.update(kind=kind, name=name, seed=seed, nth=nth, f002=f2, wall=time.time() - w)
    return s


def jobs() -> list:
    js = []
    for s in DEV_SEEDS + HOLD_SEEDS:
        js += [("t208d", "move", s, None, f) for f in (False, True)]
    for nm, n in T304_CASES:
        for seed in (n, n + 12, n + 24):
            js += [("t304", nm, seed, n, f) for f in (False, True)]
    js += [("nominal", "nominal", s, None, f) for s in NOMINAL_SEEDS for f in (False, True)]
    js += [("other", sc, s, None, f) for sc in OTHER for s in (1, 2) for f in (False, True)]
    js += [("t304nom", nm, s, None, True) for nm in ("P1", "P7", "P9") for s in (1, 2)]
    js += [("verify", sc, s, n, False) for _, sc, s, n in VERIFY]
    return js


def _key(j):
    return json.dumps(list(j), default=str)


def seed_cache(base_jsonl: str | None):
    """f002=False 臂匯入：F001 JSON（low_release=True）＋ HEAD 工作樹結果（同 _slim 欄位，無 pretouch 欄）。"""
    rows = []
    for r in json.loads(F001_JSON.read_text())["results"]:
        if r["low_release"] and r["kind"] in ("t208d", "t304"):
            rows.append({**r, "imported": "F001"})
    if base_jsonl:
        for ln in Path(base_jsonl).read_text().splitlines():
            r = json.loads(ln)
            if (r["kind"] == "t208d" and r["seed"] in HOLD_SEEDS) or (r["kind"] == "t304" and r["seed"] > 24):
                rows.append({**r, "imported": "HEAD-97f96a7"})
    have = set()
    if CACHE.exists():
        have = {json.loads(ln)["_key"] for ln in CACHE.read_text().splitlines()}
    n = 0
    with CACHE.open("a") as fh:
        for r in rows:
            j = (r["kind"], r["name"], r["seed"], r["nth"], False)
            k = _key(j)
            if k in have:
                continue
            r = {kk: v for kk, v in r.items() if kk != "low_release"}
            r.update(f002=False, pretouch=[])
            r["_key"] = k
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            have.add(k)
            n += 1
    print("imported", n)


def run(procs: int):
    js = jobs()
    done = {}
    if CACHE.exists():
        for ln in CACHE.read_text().splitlines():
            r = json.loads(ln)
            done[r["_key"]] = r
    todo = [j for j in js if _key(j) not in done]
    print(len(js), "jobs,", len(todo), "to run", flush=True)
    t0 = time.time()
    res = [done[_key(j)] for j in js if _key(j) in done]
    with Pool(procs) as p, CACHE.open("a") as fh:
        for i, (j, r) in enumerate(zip(todo, p.imap(job, todo, chunksize=1), strict=True)):
            r["_key"] = _key(j)
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            res.append(r)
            st = [(x.get("stage"), x["cls"]) for x in r.get("pretouch", []) if x.get("stopped")]
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r['kind']} {r['name']} s{r['seed']} "
                  f"f002={r['f002']} → {r['outcome']} T={r['makespan']:.2f} stops={st}", flush=True)
    for r in res:
        r.pop("_key", None)
    res.sort(key=lambda r: (r["kind"], r["name"], r["seed"], r["f002"]))
    OUT.write_text(json.dumps({"numpy": np.__version__, "wall_total_s": time.time() - t0, "procs": procs,
                               "results": res}, ensure_ascii=False, default=str))
    CACHE.unlink(missing_ok=True)
    print("wrote", OUT, f"{time.time() - t0:.0f}s")


# ====================================================================== 推移落點重疊探針
class _Stop(Exception):
    pass


def probe_job(a):
    """只模擬到推移注入當下（兩臂在推移前逐位元相同），回傳落點與其他物件的穿透深度。"""
    _instrument()
    kind, name, seed, nth = a
    from sixaxis import guard as G
    from sixaxis.guard import CellFault, GuardCell, GuardConfig, scenarios
    from sixaxis.taskcell import CellConfig

    if kind == "t304":
        from sixaxis.ordercell import OrderCell

        c = OrderCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, n_tray=3, t_limit=600.0, release_fix=False,
                                      ban_fix=False, seg_fix=False, contact_fix=False),
                      gcfg=GuardConfig(jam_detect=False), inject=(CellFault("move", nth=nth),), program=T304_PROGS[name],
                      inject_static=False)
    else:
        c = GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, release_fix=False,
                                      ban_fix=False, seg_fix=False, contact_fix=False),
                      gcfg=GuardConfig(jam_detect=False),
                      inject=tuple(scenarios(seed)["move"]), inject_static=False)
    out = {}
    wrapped = G.CellFaultInjector._displace

    def disp(self, it, s):
        out.update(wrapped(self, it, s), t=self.cell.t)
        raise _Stop

    G.CellFaultInjector._displace = disp
    try:
        c.run()
    except _Stop:
        pass
    finally:
        G.CellFaultInjector._displace = wrapped
        c.close()
    return {"kind": kind, "name": name, "seed": seed, "nth": nth, **out}


def probe(procs: int):
    D = json.loads(OUT.read_text())
    keys = sorted({(r["kind"], r["name"], r["seed"], r["nth"]) for r in D["results"] if r["kind"] in ("t208d", "t304")})
    with Pool(procs) as p:
        res = list(p.imap(probe_job, keys, chunksize=1))
    ov = {(r["kind"], r["name"], r["seed"]): r for r in res}
    for r in D["results"]:
        k = (r["kind"], r["name"], r["seed"])
        if k in ov:
            for f in r.get("faults", []):
                if f.get("fired"):
                    assert abs(f["d"] - ov[k]["d"]) < 1e-12 and f["to"] == ov[k]["to"], k  # 同一次注入
                    f["overlap_mm"] = ov[k]["overlap_mm"]
    D["overlap_probe"] = {"n": len(res), "note": "overlap_mm 由 probe_job 重算（只模擬到推移當下）"}
    OUT.write_text(json.dumps(D, ensure_ascii=False, default=str))
    print("probed", len(res), [(k, round(v["overlap_mm"], 2)) for k, v in ov.items() if v["overlap_mm"] > 0.5])


# ====================================================================== 受控試驗
CLS = ("green", "blue", "red")
H_SWEEP = (0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.030, 0.050)
XG = (0.0, 0.005, 0.010, 0.015, 0.020)
YG = (0.0, 0.005, 0.010, 0.015)


# 沿閉合軸的推移方向：藍柱（seed 0 的位置/方位）往 +y 推 45 mm 會與料盤零件重疊 9.2 mm（瞬移後被接觸求解抬起），
# 改往 −y（開發中以 overlap_mm 量測確認；所有試驗都記錄 overlap_mm）
SIGN = {"green": 1.0, "blue": -1.0, "red": 1.0}


def control_jobs():
    js = [("stop", c, h, (0.0, SIGN[c] * 0.045), True) for c in CLS for h in H_SWEEP]
    js += [("stop", c, h, (0.0, SIGN[c] * 0.045), False) for c in CLS for h in (0.010, 0.030, 0.050)]
    js += [("jaw", c, 0.05, (x, SIGN[c] * y), f) for c in CLS for x in XG for y in YG for f in (False, True)]
    return js


def control_job(a):
    from sixaxis.pretouch import push_trial

    exp, cls, h, push, f2 = a
    r = push_trial(cls, h=h, push=push, pretouch=f2)
    r["exp"] = exp
    return r


def control(procs: int):
    from sixaxis.graspsim import WN
    from sixaxis.pretouch import latency_bounds

    js = control_jobs()
    t0 = time.time()
    with Pool(procs) as p:
        res = list(p.imap(control_job, js, chunksize=1))
    lo, hi = latency_bounds()
    OUT_CTRL.write_text(json.dumps({"numpy": np.__version__, "wall_s": time.time() - t0, "wn": WN,
                                    "latency_bounds": [lo, hi], "results": res}, ensure_ascii=False, default=str))
    print("wrote", OUT_CTRL, f"{time.time() - t0:.0f}s")


# ====================================================================== 摘要
def pairs(res, kind, seeds=None):
    d = {}
    for r in res:
        if r["kind"] == kind and (seeds is None or r["seed"] in seeds):
            d.setdefault((r["name"], r["seed"]), {})[r["f002"]] = r
    return [(k, v[False], v[True]) for k, v in sorted(d.items()) if False in v and True in v]


def same_run(a, b) -> bool:
    return (a["outcome"] == b["outcome"] and a["makespan"] == b["makespan"] and a["skills"] == b["skills"]
            and a["alarms"] == b["alarms"] and a["final"] == b["final"])


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(b, c):
    from math import comb

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def mech(pr: dict) -> str:
    """F001 的取料失敗機制分類（置中檢查當下）。"""
    tilt = pr["tilt_deg"]
    if not pr["grip_ok"]:
        return "empty_upright" if tilt <= 5 else "empty_tilted"
    return "grip_upright" if tilt <= 5 else "grip_tilted"


def table(P) -> dict:
    out = {}
    for arm, idx in (("old", 1), ("new", 2)):
        rs = [p[idx] for p in P]
        oc = Counter(r["outcome"] for r in rs)
        k = oc["success"]
        out[arm] = {"n": len(rs), "outcome": dict(oc), "success": k, "wilson": wilson(k, len(rs)),
                    "n_correct": sum(r.get("n_correct", 0) for r in rs), "n_items": sum(r.get("n_items", 0) for r in rs),
                    "goal_ok": sum(bool(r.get("goal_ok")) for r in rs),
                    "disturbed": sum(len(r.get("disturbed") or []) for r in rs),
                    "operator": dict(Counter(o for r in rs for o in r["operator"])),
                    "mech": dict(Counter(mech(x) for r in rs for x in r.get("pick_release", []))),
                    "stops": dict(Counter(x.get("stage") for r in rs for x in r.get("pretouch", [])
                                          if x.get("stopped")))}
    b = sum(1 for _, a, n in P if a["outcome"] == "success" and n["outcome"] != "success")
    c = sum(1 for _, a, n in P if a["outcome"] != "success" and n["outcome"] == "success")
    out["mcnemar"] = {"old_only": b, "new_only": c, "p": mcnemar_exact(b, c)}
    out["trans"] = dict(Counter(f"{a['outcome']}→{n['outcome']}" for _, a, n in P))
    out["identical"] = sum(same_run(a, n) for _, a, n in P)
    out["dT"] = [round(n["makespan"] - a["makespan"], 3) for _, a, n in P]
    rows = []
    for k, a, n in P:
        f = next((x for x in n.get("faults", []) if x.get("fired")), {})
        rows.append({"name": k[0], "seed": k[1], "cls": f.get("cls"), "d_mm": round(1e3 * f.get("d", 0.0), 1),
                     "skill": f.get("skill"), "overlap_mm": round(f.get("overlap_mm", float("nan")), 2),
                     "old": a["outcome"], "new": n["outcome"],
                     "old_mech": [mech(x) for x in a.get("pick_release", [])],
                     "new_mech": [mech(x) for x in n.get("pick_release", [])],
                     "new_stops": [x.get("stage") for x in n.get("pretouch", []) if x.get("stopped")],
                     "old_ops": a["operator"], "new_ops": n["operator"],
                     "dT": round(n["makespan"] - a["makespan"], 3)})
    out["rows"] = rows
    out["overlap_pairs"] = sum(1 for r in rows if r["overlap_mm"] > 0.5)
    return out


def summary(path=OUT, ctrl=OUT_CTRL) -> dict:
    from sixaxis.graspsim import WN
    from sixaxis.pretouch import stop_travel_discrete

    D = json.loads(Path(path).read_text())
    res = D["results"]
    S = {"numpy": D["numpy"]}
    S["t208d_dev"] = table(pairs(res, "t208d", set(DEV_SEEDS)))
    S["t208d_hold"] = table(pairs(res, "t208d", set(HOLD_SEEDS)))
    S["t208d_all"] = table(pairs(res, "t208d"))
    S["t304_report_f001"] = table(pairs(res, "t304", {n + k for _, n in T304_CASES for k in (0, 12)}))
    S["t304_hold"] = table(pairs(res, "t304", {n + 24 for _, n in T304_CASES}))
    S["t304_all"] = table(pairs(res, "t304"))
    Pn = pairs(res, "nominal")
    S["nominal"] = {"n": len(Pn), "identical": sum(same_run(a, n) for _, a, n in Pn)}
    Po = pairs(res, "other")
    S["other"] = {"n": len(Po), "identical": sum(same_run(a, n) for _, a, n in Po),
                  "by": {f"{k[0]} s{k[1]}": same_run(a, n) for k, a, n in Po}}
    # 標稱誤報餘裕（f002=True 的所有未停止下降）
    nom = [x for r in res if r["f002"] and r["kind"] in ("nominal", "other", "t304nom") for x in r["pretouch"]]
    allpt = [x for r in res if r["f002"] for x in r.get("pretouch", [])]
    S["nominal_margin"] = {
        "n_descents": len(nom), "n_stops": sum(x["stopped"] for x in nom),
        "c_min_mm": min(x["c_min_mm"] for x in nom),
        "e_y_max_mm": max(x["jaw"]["e_y_mm"] for x in nom if "jaw" in x),
        "xt_abs_max_mm": max(abs(x["jaw"].get(f"xt{i}_mm", 0.0)) for x in nom if "jaw" in x for i in (0, 1)),
        "curv_range": [min(x["jaw"].get(f"curv{i}", 0.0) for x in nom if "jaw" in x for i in (0, 1)),
                       max(x["jaw"].get(f"curv{i}", 0.0) for x in nom if "jaw" in x for i in (0, 1))],
    }
    st = [x for x in allpt if x.get("stopped") and x.get("stage") == "descent"]
    moving = [x for x in st if x["v_tcp"] > 0.05]
    S["stops"] = {"n_descents": len(allpt), "stage": dict(Counter(x.get("stage") for x in allpt if x["stopped"])),
                  "descent_gap_true_min_mm": min((x["gap_true_mm"] for x in st), default=None),
                  "descent_at_start": len(st) - len(moving),
                  "travel_ratio": [round(x["travel_mm"] / x["travel_pred_mm"], 3) for x in moving],
                  "travel_ratio_discrete": [round(x["travel_mm"] / (1e3 * stop_travel_discrete(x["v_tcp"], WN)), 3)
                                            for x in moving],
                  "v_stop": [round(x["v_tcp"], 3) for x in moving]}
    # T304 標稱 vs 報告 JSON
    ref = {(r["name"], r["seed"]): r for r in json.loads(T304_EXEC.read_text())["results"] if r["kind"] == "nominal"}
    rows = []
    for r in res:
        if r["kind"] == "t304nom":
            a = ref[(r["name"], r["seed"])]
            sk = [(x["action"], bool(x["ok"]), x["t0"], x["t1"]) for x in a["skills"]]
            rows.append({"name": r["name"], "seed": r["seed"], "same_makespan": r["makespan"] == a["makespan"],
                         "same_skills": [list(x) for x in r["skills_full"]] == [list(x) for x in sk]})
    S["t304_nominal_vs_report"] = rows
    # f002=False 以新程式重跑 vs 匯入結果（F001 JSON／HEAD 工作樹）
    refs = {(r["kind"], r["name"], r["seed"]): r for r in res if not r["f002"] and r.get("imported")}
    for r in json.loads(F001_JSON.read_text())["results"]:
        if r["low_release"] and r["kind"] == "nominal":
            refs[("nominal", "nominal", r["seed"])] = {**r, "imported": "F001"}
    ver = []
    for r in res:
        if r["kind"] == "verify":
            kk = ("t304" if r["name"].startswith("P") else ("nominal" if r["name"] == "nominal" else "t208d"),
                  r["name"], r["seed"])
            a = refs.get(kk)
            ver.append({"key": kk, "src": a.get("imported") if a else None,
                        "identical": bool(a) and same_run(a, r)})
    S["verify"] = ver
    if Path(ctrl).exists():
        S["control"] = control_summary(json.loads(Path(ctrl).read_text()))
    return S


def control_summary(C) -> dict:
    from sixaxis.pretouch import stop_distance, stop_travel_discrete

    out = {"latency_bounds": C["latency_bounds"], "wn": C["wn"]}
    rows = []
    for r in C["results"]:
        if r["exp"] != "stop":
            continue
        row = {k: r.get(k) for k in ("cls", "h", "pretouch", "h_push", "v_push", "aborted", "stage", "contact",
                                      "f_max", "tilt_deg", "latency", "travel_mm", "travel_pred_mm",
                                      "gap_true_mm", "v_stop", "where", "overlap_mm", "stop_tau_ratio",
                                      "pre_tau_ratio")}
        if r["pretouch"] and r.get("v_push") is not None:
            lo, hi = C["latency_bounds"]
            row["s_lo_mm"] = stop_distance(r["v_push"], C["wn"], lo) * 1e3
            row["s_hi_mm"] = stop_distance(r["v_push"], C["wn"], hi) * 1e3
            # 離散時間停止距離（超越量以半隱式 Euler 峰值取代 v/(e ω_n)）
            dz = stop_travel_discrete(r["v_push"], C["wn"]) - r["v_push"] / C["wn"]
            row["sd_lo_mm"], row["sd_hi_mm"] = row["s_lo_mm"] + dz * 1e3, row["s_hi_mm"] + dz * 1e3
            if r.get("travel_mm") is not None and r.get("v_stop"):
                row["travel_disc_mm"] = stop_travel_discrete(r["v_stop"], C["wn"]) * 1e3
        rows.append(row)
    out["stop"] = rows
    J = {}
    for r in C["results"]:
        if r["exp"] == "jaw":
            J.setdefault((r["cls"], r["push"][0], r["push"][1]), {})[r["pretouch"]] = r
    jr = []
    for (cls, x, y), v in sorted(J.items()):
        o, n = v.get(False), v.get(True)
        if o is None or n is None:
            continue
        pr = o.get("pick_release")
        if o["ok"]:
            truth = "ok"
        elif o["tilt_deg"] > 5 or o["where"] == "floor":
            truth = "knocked"
        elif pr and not pr["grip_ok"]:
            truth = "empty"
        else:
            truth = "offcenter"
        jr.append({"cls": cls, "x_mm": x * 1e3, "y_mm": abs(y) * 1e3, "truth": truth, "old_tilt": o["tilt_deg"],
                   "overlap_mm": max(o.get("overlap_mm") or 0.0, n.get("overlap_mm") or 0.0),
                   "new_stage": n["stage"], "new_aborted": n["aborted"], "new_ok": n["ok"], "new_tilt": n["tilt_deg"],
                   "new_contact": n["contact"], "jaw": n.get("jaw")})
    out["jaw"] = jr
    out["jaw_confusion"] = dict(Counter(f"{r['truth']}|{'reject' if r['new_aborted'] else 'accept'}" for r in jr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed-base", default=None, help="HEAD 工作樹 f002=False 結果（jsonl）匯入快取")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--probe", action="store_true", help="重算推移落點重疊（只模擬到推移當下）並寫回 JSON")
    a = ap.parse_args()
    if a.probe:
        probe(a.procs)
    elif a.summary:
        print(json.dumps(summary(), ensure_ascii=False, indent=1, default=str))
    elif a.control:
        control(a.procs)
    else:
        seed_cache(a.seed_base)
        run(a.procs)


if __name__ == "__main__":
    main()
