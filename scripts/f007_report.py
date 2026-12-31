"""F007 修正驗證：抓取幾何死結（互相阻擋）在班次中的偵測與升級（`sixaxis/deadlock.py`、`ShiftConfig.deadlock_fix`）。

1. control：受控相機試驗（`segment.PairBench` 輸送帶末端相機，不推進模擬、位姿為精確幾何值）——
   * side：兩件並排靠擋料板（前緣離擋料板 19 mm，ZPA 停止位置）× 9 種類別序對 × 俯視間隙 0–40 mm（2.5 mm 步）
     × 2 次隨機（整對置中 ±2 mm、各件 yaw ±5°；間隙大時外側件離護欄可能 < 28 mm＝靜態阻擋，另計）；
   * corner：單件靠擋料板、離護欄 2–40 mm（靜態阻擋邊界）× 3 類別 × 2 次隨機；
   * queue：標稱累積（2–4 件沿 x 排隊、間隙 20 mm、橫向 ±8 mm、yaw ±10°＝T305a 到達分佈）60 組＝不應有死結。
   每組以相機偵測（F006 分割開）跑閉包分析，與「真值幾何」（同一位姿的理想偵測）比較：每件狀態
   （ok/temporary/static/mutual/obstacle）與是否有永久阻擋（R ≠ ∅）的一致率。
2. bench：班次工作站受控試驗台（`shiftfault.belt_cell`：無來料、無故障、機台一直加工）× F007 開/關：
   A＝T305b λ_f = 20 seed 1 的藍#68/紅#75 真值位姿；B＝紅/藍並排靠擋料板 5 mm（互相阻擋）；
   C＝藍/綠並排 26.25 mm（暫時阻擋：藍可抓、綠被藍擋）；D＝紅單件卡在護欄＋擋料板角落（靜態阻擋）。
3. shifts：T305b 飽和班次 λ_f = 20 × seed 1–3（F006 報告的同一組；seed 1＝迴歸案例）以 F001–F007 全開重跑，
   與 data/2026-12-10_F006.json 比對（seed 2/3 無死結應相同）；新種子 4–5 開/關配對。

每組快取 data/f007_runs/<key>.json（不入庫），彙總寫 data/<TAG>.json。numpy 2.5.3（與 F002–F006 報告相同）。

用法：PYTHONPATH=.:scripts python3 scripts/f007_report.py --control [--procs 4]   （≈ 2 分鐘）
      PYTHONPATH=.:scripts python3 scripts/f007_report.py --bench [--procs 4]     （8 組 ≈ 10 分鐘）
      PYTHONPATH=.:scripts python3 scripts/f007_report.py --shifts [--procs 4]    （7 班 ≈ 50 分鐘/4 行程）
      PYTHONPATH=.:scripts python3 scripts/f007_report.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

TAG = "2026-12-10_F007"
OUT = Path("data") / f"{TAG}.json"
CACHE = Path("data/f007_runs")
F006 = Path("data/2026-12-10_F006.json")
CLS = ("red", "blue", "green")
SIDE_GAPS = tuple(np.round(np.arange(0.0, 0.0401, 0.0025), 4))
FRONT_GAP = 0.019  # 前緣離擋料板（ZPA 停止間隙 20 mm 減 1 mm，保證區段停止）
MATCH_MM = 5.0
SHIFT_SEEDS = (1, 2, 3)
NEW_SEEDS = (4, 5)


# ====================================================================== 幾何輔助
def _quat_yaw(yaw):
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def _foot(cls, xy, yaw):
    from sixaxis.injectgeom import hull2, vertices
    from sixaxis.sorting import CLASSES

    return hull2(vertices(CLASSES[cls].spec, (xy[0], xy[1], 0.0), _quat_yaw(yaw))[:, :2])


def _front_x(cls, yaw, y):
    """使俯視輪廓前緣（最大 x）離擋料板 FRONT_GAP 的中心 x。"""
    from sixaxis import scene as S

    return S.STOP_X - FRONT_GAP - float(_foot(cls, (0.0, y), yaw)[:, 0].max())


def _side_pair(ca, ya, cb, yb, gap, yc):
    """兩件並排靠擋料板（A 在 −y 側），俯視有號間隙 = gap（B 的 y 二分）；回傳 [(cls, xy, yaw)]。"""
    from sixaxis.injectgeom import poly_sdist

    def place(c, yaw, y):
        return (_front_x(c, yaw, y), y)

    # 先把 A 放在 yc − 30 mm，B 的 y 二分使間隙 = gap，再整對平移使中點在 yc
    pa = place(ca, ya, yc - 0.03)
    A = _foot(ca, pa, ya)
    lo, hi = pa[1], pa[1] + 0.2
    for _ in range(40):
        m = (lo + hi) / 2
        if poly_sdist(A, _foot(cb, place(cb, yb, m), yb)) < gap:
            lo = m
        else:
            hi = m
    pb_ = place(cb, yb, (lo + hi) / 2)
    sh = yc - (pa[1] + pb_[1]) / 2
    return [(ca, (pa[0], pa[1] + sh), ya), (cb, (pb_[0], pb_[1] + sh), yb)]


def truth_det(cls, xy, yaw):
    """真值幾何的理想偵測（與相機偵測同一資料結構：yaw＝w 邊方向，箱體 w＝size[0]）。"""
    from sixaxis.sorting import CLASSES, ROUND_T, Detection

    sp = CLASSES[cls].spec
    if sp.shape == "box":
        w, l, h, r = sp.size[0], sp.size[1], sp.size[2], 1.0
    else:
        w = l = 2 * sp.size[0]
        h, r = sp.size[1], ROUND_T - 0.1
    return Detection(cls, np.array([float(xy[0]), float(xy[1])]), float(yaw), w, l, h, r, 1000, np.zeros(3))


def classify(dets_targets, dets_obst):
    from sixaxis.deadlock import analyse
    from sixaxis.shift import BELT_FP

    a = analyse(dets_targets, dets_obst, BELT_FP)
    return a


# ====================================================================== 1. 受控相機試驗
_BENCH = None


def _bench():
    global _BENCH
    if _BENCH is None:
        from sixaxis.segment import PairBench

        _BENCH = PairBench()
    return _BENCH


def control_specs() -> list[dict]:
    from sixaxis import scene as S
    from sixaxis.shift import BELT_YC

    rng = np.random.default_rng(7007)
    specs = []
    for ca in CLS:
        for cb in CLS:
            for g in SIDE_GAPS:
                for rep in range(2):
                    yc = BELT_YC + float(rng.uniform(-0.002, 0.002))
                    ya, yb = (float(v) for v in np.radians(rng.uniform(-5, 5, 2)))
                    specs.append({"set": "side", "pair": f"{ca}-{cb}", "gap_mm": float(g * 1e3), "rep": rep,
                                  "parts": _side_pair(ca, ya, cb, yb, float(g), yc)})
    for c in CLS:
        for d in np.arange(0.002, 0.0401, 0.002):
            for rep in range(2):
                yaw = float(np.radians(rng.uniform(-5, 5)))
                y_edge = float(_foot(c, (0.0, 0.0), yaw)[:, 1].max())
                y = S.BELT_Y1 - d - y_edge
                specs.append({"set": "corner", "pair": c, "gap_mm": float(d * 1e3), "rep": rep,
                              "parts": [(c, (_front_x(c, yaw, y), y), yaw)]})
    for k in range(60):
        n = int(rng.integers(2, 5))
        cls = [CLS[int(i)] for i in rng.choice(3, size=n, p=[0.4, 0.3, 0.3])]
        parts, x_front = [], S.STOP_X - FRONT_GAP
        for c in cls:
            yaw = float(np.radians(rng.uniform(-10, 10)))
            y = BELT_YC + float(rng.uniform(-0.008, 0.008))
            F = _foot(c, (0.0, y), yaw)
            x = x_front - float(F[:, 0].max())
            parts.append((c, (x, y), yaw))
            x_front = x + float(F[:, 0].min()) - 0.020
        specs.append({"set": "queue", "pair": "-".join(cls), "gap_mm": 20.0, "rep": k, "parts": parts})
    return specs


def control_trial(spec: dict) -> dict:
    from sixaxis.shift import BELT_ROI

    B = _bench()
    B.clear()
    for c, xy, yaw in spec["parts"]:
        B.place(c, xy, yaw)
    C = B.cams["belt"]
    rgb, depth, seg = C.capture(B.s.cid)
    dets = C.detect_image(rgb, depth, seg, None, 150, {}, segment=True)
    tg = [d for d in dets if d.consistent and d.source != "unknown"]
    ob = [d for d in dets if not (d.consistent and d.source != "unknown")]
    a_cam = classify(tg, ob)
    tr = [truth_det(c, xy, yaw) for c, xy, yaw in spec["parts"]]
    a_tr = classify(tr, [])
    rows = []
    for (c, xy, _), t in zip(spec["parts"], tr, strict=True):
        m = [d for d in tg if d.cls == c and np.hypot(*(d.xy - np.asarray(xy))) * 1e3 <= MATCH_MM]
        st_cam = a_cam.status[id(m[0])] if m else ("obstacle_det" if ob else "missing")
        rows.append({"cls": c, "truth": a_tr.status[id(t)], "cam": st_cam,
                     "err_mm": float(np.hypot(*(m[0].xy - np.asarray(xy))) * 1e3) if m else None})
    sug_t = a_tr.suggest
    sug_c = a_cam.suggest
    same_sug = None
    if sug_t is not None and sug_c is not None:
        same_sug = bool(np.hypot(*(sug_t.xy - sug_c.xy)) * 1e3 <= MATCH_MM)
    in_roi = all(_foot(c, xy, yaw)[:, 0].min() > BELT_ROI[0] + 0.003 for c, xy, yaw in spec["parts"])
    return {k: spec[k] for k in ("set", "pair", "gap_mm", "rep")} | {
        "parts": [(c, [float(v) for v in xy], float(yaw)) for c, xy, yaw in spec["parts"]],
        "rows": rows, "R_truth": len(a_tr.R) > 0, "R_cam": len(a_cam.R) > 0, "same_suggest": same_sug,
        "n_dets": len(dets), "src": [d.source for d in dets], "in_roi": in_roi}


def run_control(procs: int):
    specs = control_specs()
    t0 = time.time()
    with Pool(procs) as p:
        rows = p.map(control_trial, specs, chunksize=8)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "control.json").write_text(json.dumps({"rows": rows, "wall": time.time() - t0}, default=float))
    print(len(rows), "trials", round(time.time() - t0, 1), "s")


# ====================================================================== 2. 班次工作站受控試驗台
def bench_configs() -> dict:
    from sixaxis.shift import BELT_YC

    def yq(qz, qw):
        return float(2 * np.arctan2(qz, qw))

    # A：T305b λ_f = 20 seed 1 於 246 s 的真值位姿（F006 臂；body 68 藍、75 紅）
    return {
        "A": [("blue", (0.4775, 0.44749), yq(-0.06867, 0.99764)), ("red", (0.47516, 0.5069), yq(-0.01877, 0.99982))],
        "B": _side_pair("red", 0.0, "blue", 0.0, 0.005, BELT_YC),
        "C": _side_pair("blue", 0.0, "green", 0.0, 0.02625, BELT_YC),
        "D": [("red", (_front_x("red", 0.0, 0.5069), 0.5069), 0.0)],
    }


def _key(j) -> str:
    return "_".join(str(x) for x in j)


def bench_job(j):
    out = CACHE / f"{_key(j)}.json"
    if out.exists():
        return json.loads(out.read_text())
    _, name, fix = j
    from sixaxis.shiftfault import belt_cell

    w = time.time()
    c = belt_cell(bench_configs()[name], T_shift=260.0, deadlock_fix=fix, contact_fix=False)
    try:
        m = c.run()
    finally:
        c.close()
    r = {"kind": "bench", "name": name, "fix": fix, "sorted": m["sorted"], "finished": m["finished"],
         "operator": [{"t": o["t"] - m["t0"], "why": o["why"],
                       **({"remove": {k: v for k, v in o["remove"].items() if k != "poly"},
                           "members": o["members"], "freed": o["freed"]} if o["why"] == "grasp_deadlock" else {})}
                      for o in m["operator"]],
         "removed": m["removed"], "deadlocks": m.get("deadlocks", []), "final_audit": m["final_audit"],
         "interventions": [{k: v for k, v in x.items() if k in ("t0", "D", "t1", "causes")} for x in m["interventions"]],
         "skills": [(r_["action"], bool(r_["ok"]), round(r_["t0"] - m["t0"], 3), round(r_["t1"] - m["t0"], 3))
                    for r_ in m["skill_log"] if r_["action"] != "wait"],
         "done": [{"i": d["i"], "t": d["t"] - m["t0"], "where": d["where"]} for d in c.done_log],
         "alarms": [(a["kind"], round(a["t"], 3)) for a in m["alarms"]],
         "wall": time.time() - w, "numpy": np.__version__}
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False, default=float))
    return r


# ====================================================================== 3. 班次
def shift_job(j):
    out = CACHE / f"{_key(j)}.json"
    if out.exists():
        return json.loads(out.read_text())
    _, seed, fix = j
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    w = time.time()
    c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=1800.0, deadlock_fix=fix, contact_fix=False),
                       fcfg=FaultConfig(rate_h=20.0))
    n_load_skip = [0]
    base_loadable = type(c).__mro__[1].loadable  # ShiftCell.loadable

    def counted(bb, _c=c):
        r = base_loadable(_c, bb)
        if fix:
            from sixaxis.taskcell import TaskCell

            if len(TaskCell.loadable(_c, bb)) != len(r):
                n_load_skip[0] += 1
        return r

    c.loadable = counted
    try:
        m = c.run()
    finally:
        c.close()
    keep = ("finished", "sorted", "pretouch_stops", "downtime", "availability", "scrapped", "n_interventions")
    r = {k: m[k] for k in keep}
    r.update(kind="shift", seed=seed, fix=fix,
             pick_fail=sum(1 for x in m["alarms"] if x["kind"] == "pick_fail"),
             operator=[o["why"] for o in m["operator"]],
             operator_t=[round(o["t"] - m["t0"], 3) for o in m["operator"]],
             dl_calls=[{"t": o["t"] - m["t0"], "remove": {k: v for k, v in o["remove"].items() if k != "poly"},
                        "members": o["members"], "freed": o["freed"]}
                       for o in m["operator"] if o["why"] == "grasp_deadlock"],
             removed=[(x["cls"], x["why"], round(x["t"], 3)) for x in m["removed"]],
             audit_bad=len(m["audit_bad"]), final_audit=m["final_audit"],
             deadlocks=m.get("deadlocks", []), load_skips=n_load_skip[0],
             alarms=[(x["kind"], round(x["t"], 3)) for x in m["alarms"]],
             interventions=[{k: v for k, v in x.items() if k in ("t0", "D", "t1", "causes")}
                            for x in m["interventions"]],
             fin_times=m["fin_times"], wall=time.time() - w, numpy=np.__version__)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, ensure_ascii=False, default=float))
    return r


def run_jobs(jobs, fn, procs):
    todo = [j for j in jobs if not (CACHE / f"{_key(j)}.json").exists()]
    print(len(jobs), "jobs,", len(todo), "to run", flush=True)
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(fn, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r.get('name', r.get('seed'))} "
                  f"fix={r['fix']} sorted={r['sorted']} op={[o if isinstance(o, str) else o['why'] for o in r['operator']]} "
                  f"wall={r['wall']:.0f}s", flush=True)


def bench_jobs():
    return [("bench", n, f) for n in ("A", "B", "C", "D") for f in (True, False)]


def shift_jobs():
    return [("shift", s, True) for s in SHIFT_SEEDS] + [("shift", s, f) for s in NEW_SEEDS for f in (True, False)]


# ====================================================================== 4. 彙總
def summarize() -> dict:
    from sixaxis.stats import wilson

    out: dict = {"tag": TAG, "numpy": np.__version__}
    cp = CACHE / "control.json"
    if cp.exists():
        R = json.loads(cp.read_text())
        rows = R["rows"]
        ctl: dict = {"n": len(rows), "wall": R["wall"]}
        from sixaxis.shift import BELT_ROI

        for r in rows:  # 整件在末端相機 ROI 內（3 mm）者才計入狀態比較（排隊組最後一件可能在 ROI 外/被截斷）
            for p, (c, xy, yaw) in zip(r["rows"], r["parts"], strict=True):
                p["in_roi"] = bool(_foot(c, xy, yaw)[:, 0].min() > BELT_ROI[0] + 0.003)
        for st in ("side", "corner", "queue"):
            rr = [r for r in rows if r["set"] == st]
            parts = [p for r in rr for p in r["rows"] if p["in_roi"]]
            agree = sum(p["truth"] == p["cam"] for p in parts)
            dec = sum(r["R_truth"] == r["R_cam"] for r in rr)
            ctl[st] = {"n": len(rr), "n_parts": len(parts), "status_agree": agree,
                       "status_ci": wilson(agree, len(parts)), "decision_agree": dec,
                       "decision_ci": wilson(dec, len(rr)),
                       "R_truth": sum(r["R_truth"] for r in rr), "R_cam": sum(r["R_cam"] for r in rr),
                       "suggest_same": [sum(1 for r in rr if r["same_suggest"]),
                                        sum(1 for r in rr if r["same_suggest"] is not None)],
                       "disagree": [{k: r[k] for k in ("pair", "gap_mm", "rep")} | {
                           "truth": [p["truth"] for p in r["rows"]], "cam": [p["cam"] for p in r["rows"]]}
                           for r in rr if any(p["truth"] != p["cam"] for p in r["rows"] if p["in_roi"])],
                       "out_of_roi": sum(1 for r in rr for p in r["rows"] if not p["in_roi"]),
                       "err_mm_max": max((p["err_mm"] for p in parts if p["err_mm"] is not None), default=None)}
        # 並排：每種序對的「永久阻擋」上界間隙（真值）
        side = [r for r in rows if r["set"] == "side"]
        bound = {}
        for pr in sorted({r["pair"] for r in side}):
            g_dead = [r["gap_mm"] for r in side if r["pair"] == pr and r["R_truth"]]
            g_ok = [r["gap_mm"] for r in side if r["pair"] == pr and not r["R_truth"]]
            bound[pr] = {"max_dead": max(g_dead, default=None), "min_free": min(g_ok, default=None),
                         "status_by_gap": {f"{g:.1f}": sorted({"/".join(p["truth"] for p in r["rows"])
                                                               for r in side if r["pair"] == pr and r["gap_mm"] == g})
                                           for g in sorted({r["gap_mm"] for r in side})}}
        ctl["side_bound"] = bound
        # 純並排（兩件皆非 static）：真值兩件皆 mutual 的最大間隙、兩件皆無永久阻擋的最小間隙
        mut = {}
        for pr in sorted({r["pair"] for r in side}):
            rr = [r for r in side if r["pair"] == pr and not any(p["truth"] == "static" for p in r["rows"])]
            mut[pr] = {"max_mutual": max((r["gap_mm"] for r in rr if all(p["truth"] == "mutual" for p in r["rows"])),
                                         default=None),
                       "min_free": min((r["gap_mm"] for r in rr if not r["R_truth"]), default=None),
                       "temporary_gaps": sorted({r["gap_mm"] for r in rr
                                                 if any(p["truth"] == "temporary" for p in r["rows"])}),
                       "n": len(rr)}
        ctl["side_mutual"] = mut
        ctl["side_static_trials"] = sum(1 for r in side if any(p["truth"] == "static" for p in r["rows"]))
        corner = [r for r in rows if r["set"] == "corner"]
        ctl["corner_bound"] = {c: {"max_static": max((r["gap_mm"] for r in corner if r["pair"] == c
                                                      and r["rows"][0]["truth"] == "static"), default=None),
                                   "min_free": min((r["gap_mm"] for r in corner if r["pair"] == c
                                                    and r["rows"][0]["truth"] != "static"), default=None)}
                               for c in CLS}
        out["control"] = ctl
    bench = {}
    for j in bench_jobs():
        p = CACHE / f"{_key(j)}.json"
        if p.exists():
            bench[f"{j[1]}_{'on' if j[2] else 'off'}"] = json.loads(p.read_text())
    out["bench"] = bench
    f6 = {r["seed"]: r for r in json.loads(F006.read_text())["shift"]} if F006.exists() else {}
    shifts = []
    for j in shift_jobs():
        p = CACHE / f"{_key(j)}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r["fix"] and r["seed"] in f6:
            o = f6[r["seed"]]
            r["f006"] = {k: o[k] for k in ("finished", "sorted", "operator", "downtime", "availability",
                                           "scrapped", "abnormal_end", "alarms")}
            r["same_as_f006"] = all(r[k] == o[k] for k in ("finished", "sorted", "downtime", "scrapped")) and \
                [list(a) for a in r["alarms"]] == [list(a) for a in o["alarms"]] and r["operator"] == o["operator"]
        shifts.append(r)
    # 新種子開/關配對
    pairs = {}
    for s in NEW_SEEDS:
        on = next((r for r in shifts if r["seed"] == s and r["fix"]), None)
        off = next((r for r in shifts if r["seed"] == s and not r["fix"]), None)
        if on and off:
            same = all(on[k] == off[k] for k in ("finished", "sorted", "downtime", "scrapped", "fin_times")) and \
                on["alarms"] == off["alarms"] and on["operator"] == off["operator"]
            pairs[s] = {"identical": same, "on": {k: on[k] for k in ("finished", "sorted", "operator", "downtime")},
                        "off": {k: off[k] for k in ("finished", "sorted", "operator", "downtime")},
                        "dl_enter_on": sum(1 for e in on["deadlocks"] if e["ev"] == "enter"),
                        "abnormal_off": off["final_audit"]["abnormal"]}
    out["shifts"] = shifts
    out["pairs"] = pairs
    # 影子模式（scripts/f007_shadow.py：F007 關的班次只讀跑閉包分析）：舊行為靜默留下的死結件
    out["shadow"] = {}
    for sp in sorted(CACHE.glob("shadow_*.json")):
        r = json.loads(sp.read_text())
        off = next((x for x in shifts if x["seed"] == r["seed"] and not x["fix"]), None)
        out["shadow"][r["seed"]] = {"dl": r["dl"], "stuck_end": r["stuck_end"], "t0": r["t0"],
                                    "same_as_off": off is not None and all(off[k] == r[k] for k in
                                                                           ("finished", "sorted", "downtime"))}
    # 暫態（未升級即離開 R）的持續時間
    trans = [e["dur"] for r in shifts if r["fix"] for e in r["deadlocks"] if e["ev"] == "exit" and not e["escalated"]]
    out["transient_dur"] = {"n": len(trans), "max": max(trans, default=None), "all": trans}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print("wrote", OUT)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--shifts", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.control:
        run_control(a.procs)
    if a.bench:
        run_jobs(bench_jobs(), bench_job, a.procs)
    if a.shifts:
        run_jobs(shift_jobs(), shift_job, a.procs)
    if a.summary or not (a.control or a.bench or a.shifts):
        summarize()


if __name__ == "__main__":
    main()
