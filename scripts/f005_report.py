"""F005 修正驗證：T208d 推移注入器落點的靜態體間隙檢查（`GuardCell.inject_static`，`f005=True/False`）。

QA 2026-12-09 發現 `CellFaultInjector._displace` 不檢查靜態場景體，ZONE 與治具後擋板 `fix_back` 重疊，
T208d seed 51/61 的紅方塊被瞬移進擋板後由接觸求解彈出（注入假象）。本腳本：

1. geom：幾何判定驗證——重建 QA 的 95 個推移落點（docs/qa/data/2026-12-09_fixture_overlap.json），
   比較解析間隙（`injectgeom.static_clearance`，尖角）與 PyBullet getClosestPoints（QA 量測）；
   另以受控方塊–擋板配置量測差值是否等於 Bullet 碰撞邊界圓角律 m(|cos ψ| + |sin ψ| − 1)。
2. cells：目前預設（F001–F004 開）下 f005=True 跑 T208d 推移 seed 45–100、T304 推移 24 回合
   （P1 nth 1／P7 nth 1–5 × 種子偏移 36、48（QA 新種子）＋60、72（新））；
   舊注入器的落點會重疊者（注入器紀錄 legacy_clear_mm < 0）自動補跑 f005=False 臂配對；
   另抽 2 個不重疊種子跑 f005=False，檢查兩臂逐位元相同。
3. shift：T305b 故障班次 λ_f = 20 seed 1–3（F004 開，與 data/2026-12-09_F004.json 比對；班次用 ShiftFaultInjector，F005 不涉入）。
4. verify：f005=True 以舊旗標重跑既有報告的回合，須與既有 JSON 逐位元相同（技能序列＋完工時間＋結果）：
   T208d（F002 JSON seed 2）、T304（F002 JSON P7 seed 25）、F001（F001 JSON seed 3）、F003（data/f003_runs seed 45）。
5. 相機合併普查（只讀）：每次取料區/輸送帶相機偵測時，以渲染的分割影像（模擬真值，量測用）檢查每個前景連通區
   含幾個零件 body（各 ≥ 20 px）；≥ 2 即「合併偵測」。另記兩件的俯視輪廓間隙（`injectgeom`，解析）。
   分類：注入假象（靜態重疊、注入當下與鄰物重疊）vs 非假象。

每回合快取 data/f005_runs/<key>.json（不入庫），彙總寫 data/<TAG>.json。numpy 2.5.3（與 F002–F004 報告相同）。

用法：PYTHONPATH=.:scripts python3 scripts/f005_report.py [--procs 4]     （跑全部，含自動補跑舊注入器臂）
      PYTHONPATH=.:scripts python3 scripts/f005_report.py --geom         （只跑幾何驗證，≈ 1 分鐘）
      PYTHONPATH=.:scripts python3 scripts/f005_report.py --summary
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

TAG = "2026-12-10_F005"
OUT = Path("data") / f"{TAG}.json"
CACHE = Path("data/f005_runs")
QA_OVERLAP = Path("docs/qa/data/2026-12-09_fixture_overlap.json")
QA_REPRO = Path("docs/qa/data/2026-12-09_T7_repro.json")
F001 = Path("data/2026-12-08_F001.json")
F002 = Path("data/2026-12-08_F002.json")
F003_CELL = Path("data/f003_runs/cell.jsonl")
F004 = Path("data/2026-12-09_F004.json")
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}
T208D_SEEDS = list(range(45, 101))
T304_CASES = [("P1", 1)] + [("P7", n) for n in range(1, 6)]
T304_OFFS = (36, 48, 60, 72)  # 36/48＝QA 2026-12-09 新種子；60/72＝本項新增
SPOT_OLD = (67, 68)  # 不重疊種子的舊注入器臂（逐位元抽驗）
VERIFY = [("t208d-F002", "move", 2, None), ("t304-F002", "P7", 25, 1), ("t208d-F001", "move", 3, None),
          ("t208d-F003", "move", 45, None)]
MIN_BODY_PX = 20


def main_jobs() -> list:
    js = [("shift", "r20", s, None, True) for s in (1, 2, 3)]  # 最長的先排
    js += [("t208d", "move", s, None, True) for s in T208D_SEEDS]
    for nm, n in T304_CASES:
        js += [("t304", nm, n + o, n, True) for o in T304_OFFS]
    js += [("t208d", "move", s, None, False) for s in SPOT_OLD]
    js += [("verify", k, s, n, True) for k, _, s, n in VERIFY]
    return js


def old_arm_jobs() -> list:
    """f005=True 回合中舊注入器落點會與靜態體重疊者 → 補跑 f005=False 臂。"""
    out = []
    for j in main_jobs():
        if j[0] not in ("t208d", "t304") or not j[4]:
            continue
        p = CACHE / f"{_key(j)}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if any((f.get("legacy_clear_mm") is not None and f["legacy_clear_mm"] < 0) for f in r.get("faults", [])):
            out.append((j[0], j[1], j[2], j[3], False))
    return out


def _key(j) -> str:
    kind, name, seed, nth, f5 = j
    return f"{kind}_{name}_s{seed}_n{nth}_f{int(f5)}"


def _slim_cell(m: dict) -> dict:
    keep = ("seed", "scenario", "outcome", "success", "n_correct", "n_items", "makespan", "tree_status",
            "pick_release", "final", "faults", "pretouch", "bans")
    s = {k: m[k] for k in keep if k in m}
    s["alarms"] = [a["kind"] for a in m.get("alarms", [])]
    s["operator"] = [o["why"] for o in m.get("operator", [])]
    s["recoveries"] = [r["kind"] for r in m.get("recoveries", [])]
    s["skills"] = [(r["action"], bool(r["ok"]), round(r["t0"], 3), round(r["t1"], 3)) for r in m.get("skills", [])]
    return s


# ====================================================================== 相機合併普查（只讀）
def instrument_camera(cell, log: list):
    """包住 `cell.cam.capture/detect`（實例屬性）：偵測結果不變，另以分割影像記錄合併連通區。"""
    import pybullet as pb

    from sixaxis.injectgeom import Z_TOL, hull2, poly_sdist, vertices
    from sixaxis.sorting import CLASSES

    cam = cell.cam
    cap0, det0 = cam.capture, cam.detect
    stash: dict = {}

    def capture(cid):
        r = cap0(cid)
        stash["seg"] = r[2]
        return r

    def cls_map() -> dict:
        live = getattr(cell, "_live", None)
        if live is not None:
            return {b: it.cls for b, (it, _p) in live.items() if it is not None}
        return {it.body: it.cls for it in cell.items}

    def gap(b1, c1, b2, c2):
        cid = cell.s.cid
        W = [vertices(CLASSES[c].spec, *pb.getBasePositionAndOrientation(b, physicsClientId=cid))
             for b, c in ((b1, c1), (b2, c2))]
        if min(W[0][:, 2].max(), W[1][:, 2].max()) - max(W[0][:, 2].min(), W[1][:, 2].min()) <= Z_TOL:
            return None
        return float(poly_sdist(hull2(W[0][:, :2]), hull2(W[1][:, :2])) * 1e3)

    def detect(cid, robot_id=None, min_px=150, out=None):
        o = {} if out is None else out
        dets = det0(cid, robot_id, min_px, o)
        lab, seg = o["labels"], stash["seg"]
        body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)
        parts = set(cell.s.wc.parts)
        cm = None
        rec = []
        for k in range(1, int(lab.max()) + 1):
            m = lab == k
            if int(m.sum()) < min_px:
                continue
            ids, cnt = np.unique(body[m], return_counts=True)
            P = [(int(i), int(c)) for i, c in zip(ids, cnt, strict=True) if int(i) in parts and c >= MIN_BODY_PX]
            if len(P) >= 2:
                cm = cls_map() if cm is None else cm
                P.sort(key=lambda x: -x[1])
                b1, b2 = P[0][0], P[1][0]
                c1, c2 = cm.get(b1), cm.get(b2)
                g = gap(b1, c1, b2, c2) if c1 and c2 else None
                rec.append({"bodies": [b for b, _ in P], "px": [n for _, n in P], "cls": [cm.get(b) for b, _ in P],
                            "gap_mm": g})
        log.append({"t": float(cell.t), "n_dets": len(dets), "merged": rec})
        return dets

    cam.capture, cam.detect = capture, detect


def _cam_summary(log: list) -> dict:
    caps = len(log)
    mcaps = [x for x in log if x["merged"]]
    pairs = {}
    for x in mcaps:
        for r in x["merged"]:
            k = tuple(sorted(r["bodies"][:2]))
            e = pairs.setdefault(str(k), {"cls": r["cls"][:2], "n": 0, "t0": x["t"], "t1": x["t"], "gap_mm": []})
            e["n"] += 1
            e["t1"] = x["t"]
            if r["gap_mm"] is not None:
                e["gap_mm"].append(round(r["gap_mm"], 2))
    return {"captures": caps, "merged_captures": len(mcaps), "pairs": pairs,
            "first_t": mcaps[0]["t"] if mcaps else None}


# ====================================================================== 回合
def job(j):
    out = CACHE / f"{_key(j)}.json"
    if out.exists():
        return json.loads(out.read_text())
    kind, name, seed, nth, f5 = j
    w = time.time()
    log: list = []
    if kind == "shift":
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=1800.0, ban_fix=True, seg_fix=False, contact_fix=False, deadlock_fix=False),
                           fcfg=FaultConfig(rate_h=20.0))
        instrument_camera(c, log)
        try:
            m = c.run()
        finally:
            c.close()
        keep = ("finished", "sorted", "pretouch_stops", "downtime", "availability", "scrapped")
        r = {k: m[k] for k in keep}
        r.update(pick_fail=sum(1 for x in m["alarms"] if x["kind"] == "pick_fail"),
                 operator=[o["why"] for o in m["operator"]], removed=[(x["cls"], x["why"]) for x in m["removed"]],
                 audit_bad=len(m["audit_bad"]), abnormal_end=len(m["final_audit"]["abnormal"]),
                 bans=[{k2: v for k2, v in x.items() if k2 != "pts"} for x in m.get("bans", [])])
        m = r
    elif kind == "verify":
        from sixaxis.guard import CellFault, run_guard_cell
        from sixaxis.ordercell import run_order

        if name == "t208d-F002":
            m = run_guard_cell(seed, "move", guard=True, f003=False, f004=False, f005=True, f006=False, f013=False)
        elif name == "t304-F002":
            m = run_order(T304_PROGS["P7"], seed=seed, n_tray=3, T_m=15.0, faults=[CellFault("move", nth=nth)],
                          f003=False, f004=False, f005=True, f006=False, f013=False)
        elif name == "t208d-F001":
            m = run_guard_cell(seed, "move", guard=True, f001=True, f002=False, f003=False, f004=False, f005=True, f006=False, f013=False)
        else:  # t208d-F003
            m = run_guard_cell(seed, "move", guard=True, f003=True, f004=False, f005=True, f006=False, f013=False)
        m = _slim_cell(m)
    else:
        from sixaxis.guard import CellFault, GuardCell, GuardConfig, scenarios
        from sixaxis.ordercell import OrderCell
        from sixaxis.taskcell import CellConfig

        gcfg = GuardConfig(guard=True, recount=True, jam_detect=True)
        if kind == "t304":  # = run_order 預設（F001–F004 開）
            cfg = CellConfig(policy="bt", seed=seed, T_m=15.0, n_tray=3, t_limit=600.0, low_release=True,
                             pretouch=True, release_fix=True, ban_fix=True, seg_fix=False, contact_fix=False)
            c = OrderCell(ccfg=cfg, gcfg=gcfg, inject=(CellFault("move", nth=nth),), program=T304_PROGS[name],
                          inject_static=f5)
        else:  # = run_guard_cell 預設
            cfg = CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, low_release=True, pretouch=True,
                             release_fix=True, ban_fix=True, seg_fix=False, contact_fix=False)
            c = GuardCell(ccfg=cfg, gcfg=gcfg, inject=tuple(scenarios(seed)["move"]), inject_static=f5)
        instrument_camera(c, log)
        try:
            m = c.run()
        finally:
            c.close()
        m["scenario"] = "move"
        m = _slim_cell(m)
    if kind != "verify":
        m["camera"] = _cam_summary(log)
    m.update(kind=kind, name=name, seed=seed, nth=nth, f005=f5, wall=time.time() - w, numpy=np.__version__)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, ensure_ascii=False, default=float))
    return m


def _run_list(js: list, procs: int):
    todo = [j for j in js if not (CACHE / f"{_key(j)}.json").exists()]
    print(len(js), "jobs,", len(todo), "to run", flush=True)
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(job, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r['kind']} {r['name']} s{r['seed']} "
                  f"f005={r['f005']} {r.get('outcome', r.get('finished'))} wall={r['wall']:.0f}s", flush=True)


def run(procs: int):
    _run_list(main_jobs(), procs)
    _run_list(old_arm_jobs(), procs)


# ====================================================================== 幾何驗證
def geom_job(c: dict) -> dict:
    import pybullet as pb

    from sixaxis.guard import GuardCell, GuardConfig, scenarios
    from sixaxis.injectgeom import static_clearance
    from sixaxis.ordercell import OrderCell
    from sixaxis.planning import boxes_from_bodies
    from sixaxis.sorting import CLASSES
    from sixaxis.taskcell import CellConfig

    if c["kind"] == "t208d":
        cell = GuardCell(ccfg=CellConfig(policy="bt", seed=c["seed"], T_m=15.0, t_limit=1.0, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True), inject=tuple(scenarios(c["seed"])["move"]))
    else:
        cell = OrderCell(ccfg=CellConfig(policy="bt", seed=c["seed"], T_m=15.0, n_tray=3, t_limit=1.0, seg_fix=False, contact_fix=False),
                         gcfg=GuardConfig(guard=True), inject=(), program=T304_PROGS[c["name"]])
    try:
        cid = cell.s.cid
        it = min((x for x in cell.items if x.cls == c["cls"]),
                 key=lambda x: np.hypot(*(np.array(pb.getBasePositionAndOrientation(x.body, physicsClientId=cid)[0][:2])
                                          - np.array(c["from"]))))
        p, q = pb.getBasePositionAndOrientation(it.body, physicsClientId=cid)
        boxes = boxes_from_bodies(cid, cell.s.wc.bodies)
        d, nm = static_clearance(CLASSES[it.cls].spec, (c["to"][0], c["to"][1], p[2]), q, boxes)
        yaw = float(np.degrees(pb.getEulerFromQuaternion(q)[2]))
        return {"src": c["src"], "kind": c["kind"], "name": c["name"], "seed": c["seed"], "cls": c["cls"],
                "outcome": c["outcome"], "pb_mm": c["static_min_mm"], "pb_body": c["static_min_body"],
                "ana_mm": float(d * 1e3) if np.isfinite(d) else None, "ana_body": nm, "yaw_deg": yaw}
    finally:
        cell.close()


def rounding_check() -> list:
    """受控：50 mm 方塊（各 yaw）頂點朝擋板面、解析間隙 g ∈ {+10, −5} mm，比較 getClosestPoints。"""
    import pybullet as pb

    from sixaxis.gripper import CUBE
    from sixaxis.injectgeom import static_clearance
    from sixaxis.planning import Box

    cid = pb.connect(pb.DIRECT)
    try:
        wall = pb.createMultiBody(0, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.005, 0.05, 0.015],
                                                             physicsClientId=cid), -1, [0.48, 0.14, 0.115],
                                  physicsClientId=cid)
        cube = pb.createMultiBody(0.2, pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.025] * 3,
                                                               physicsClientId=cid), -1, [0, 0, 0.125],
                                  physicsClientId=cid)
        B = [Box((0.48, 0.14, 0.115), (0.005, 0.05, 0.015), "fix_back")]
        rows = []
        for yd in (0.0, 8.0, 15.0, 30.0, 45.0):
            for g in (0.010, -0.005):
                y = np.radians(yd)
                q = [0, 0, np.sin(y / 2), np.cos(y / 2)]
                ext = 0.025 * (abs(np.cos(y)) + abs(np.sin(y)))
                p = [0.475 - g - ext, 0.14, 0.125]
                pb.resetBasePositionAndOrientation(cube, p, q, physicsClientId=cid)
                d_pb = min(x[8] for x in pb.getClosestPoints(cube, wall, 0.05, physicsClientId=cid))
                d_an = static_clearance(CUBE, p, q, B)[0]
                rows.append({"yaw_deg": yd, "gap_set_mm": g * 1e3, "ana_mm": d_an * 1e3, "pb_mm": d_pb * 1e3,
                             "diff_mm": (d_pb - d_an) * 1e3,
                             "law_1mm": 1.0 * (abs(np.cos(y)) + abs(np.sin(y)) - 1.0)})
        return rows
    finally:
        pb.disconnect(cid)


def geom(procs: int) -> dict:
    rows = json.loads(QA_OVERLAP.read_text())["rows"]
    with Pool(procs) as p:
        res = p.map(geom_job, rows)
    out = {"rows": res, "rounding": rounding_check()}
    (CACHE / "geom.json").parent.mkdir(parents=True, exist_ok=True)
    (CACHE / "geom.json").write_text(json.dumps(out, ensure_ascii=False, default=float))
    return out


# ====================================================================== 彙總
def _cell_row(r: dict) -> dict:
    st = [p for p in r.get("pretouch", []) if p.get("stopped")]
    f = next((x for x in r.get("faults", []) if x.get("fired")), {})
    return {"outcome": r["outcome"], "success": r["outcome"] == "success", "n_correct": r.get("n_correct"),
            "n_items": r.get("n_items"), "makespan": r["makespan"], "stops": len(st),
            "pick_fail": r["alarms"].count("pick_fail"), "operator": r["operator"], "alarms": r["alarms"],
            "fired": bool(f), "cls": f.get("cls"), "to": f.get("to"), "legacy_to": f.get("legacy_to"),
            "legacy_clear_mm": f.get("legacy_clear_mm"), "static_clear_mm": f.get("static_clear_mm"),
            "items_clear_mm": f.get("items_clear_mm"), "rule": f.get("rule"), "dir_try": f.get("dir_try"),
            "d": f.get("d"), "d_eff": f.get("d_eff"),
            "camera": r.get("camera")}


def _same(a: dict, b: dict) -> bool:
    return ([list(x) for x in a["skills"]] == [list(x) for x in b["skills"]] and a["makespan"] == b["makespan"]
            and a["outcome"] == b["outcome"])


def summarize() -> dict:
    from scipy.stats import binomtest

    from sixaxis.stats import wilson

    runs = {}
    for j in main_jobs() + old_arm_jobs():
        p = CACHE / f"{_key(j)}.json"
        if p.exists():
            runs[_key(j)] = json.loads(p.read_text())
    out: dict = {"tag": TAG, "numpy": np.__version__, "n_runs": len(runs)}
    gp = CACHE / "geom.json"
    if gp.exists():
        G = json.loads(gp.read_text())
        rr = G["rows"]
        pen_pb = [r for r in rr if r["pb_mm"] is not None and r["pb_mm"] < 0]
        pen_an = [r for r in rr if r["ana_mm"] is not None and r["ana_mm"] < 0]
        both = [r for r in rr if r["pb_mm"] is not None and r["ana_mm"] is not None]
        out["geom"] = {"n": len(rr), "overlap_pb": [(r["kind"], r["seed"]) for r in pen_pb],
                       "overlap_ana": [(r["kind"], r["seed"]) for r in pen_an],
                       "same_class": all((r["pb_mm"] is not None and r["pb_mm"] < 0)
                                         == (r["ana_mm"] is not None and r["ana_mm"] < 0) for r in rr),
                       "min_pos_ana": min(r["ana_mm"] for r in rr if r["ana_mm"] is not None and r["ana_mm"] >= 0),
                       "diff_pb_minus_ana": [round(r["pb_mm"] - r["ana_mm"], 3) for r in both],
                       "rows": rr, "rounding": G["rounding"]}

    # ---- T208d / T304：f005=True 主臂
    cells = [r for r in runs.values() if r["kind"] in ("t208d", "t304") and r["f005"]]
    olds = {(r["kind"], r["name"], r["seed"]): r for r in runs.values()
            if r["kind"] in ("t208d", "t304") and not r["f005"]}
    rows = []
    for r in sorted(cells, key=lambda x: (x["kind"], x["name"], x["seed"])):
        row = {"kind": r["kind"], "name": r["name"], "seed": r["seed"], "nth": r["nth"], "new": _cell_row(r)}
        o = olds.get((r["kind"], r["name"], r["seed"]))
        if o is not None:
            row["old"] = _cell_row(o)
            row["identical"] = _same(o, r)
        rows.append(row)
    leg = [x for x in rows if x["new"]["legacy_clear_mm"] is not None and x["new"]["legacy_clear_mm"] < 0]
    fired = [x for x in rows if x["new"]["fired"]]

    def _sr(sel):
        k = sum(x["new"]["success"] for x in sel)
        return {"n": len(sel), "success": k, "wilson": list(wilson(k, len(sel))) if sel else None}

    out["cells"] = {
        "rows": rows,
        "t208d": _sr([x for x in rows if x["kind"] == "t208d"]),
        "t208d_45_66": _sr([x for x in rows if x["kind"] == "t208d" and 45 <= x["seed"] <= 66]),
        "t208d_67_100": _sr([x for x in rows if x["kind"] == "t208d" and x["seed"] >= 67]),
        "t304": _sr([x for x in rows if x["kind"] == "t304"]),
        "t304_rejected": sum(1 for x in rows if x["kind"] == "t304" and x["new"]["outcome"] == "rejected"),
        "fired": len(fired),
        "legacy_overlap": [(x["kind"], x["name"], x["seed"], round(x["new"]["legacy_clear_mm"], 2)) for x in leg],
        "new_static_min_mm": min((x["new"]["static_clear_mm"] for x in fired
                                  if x["new"]["static_clear_mm"] is not None), default=None),
        "new_static_overlap": sum(1 for x in fired if x["new"]["static_clear_mm"] is not None
                                  and x["new"]["static_clear_mm"] < 0),
        "rules": {k: sum(1 for x in fired if x["new"]["rule"] == k) for k in
                  ("legacy", "accept", "best_clear", "shrink", "blocked")},
        "replaced": [(x["kind"], x["name"], x["seed"], x["new"]["rule"], x["new"]["d_eff"], x["new"]["to"])
                     for x in fired if x["new"]["rule"] not in (None, "legacy")],
        "items_overlap": [(x["kind"], x["name"], x["seed"], round(x["new"]["items_clear_mm"], 2)) for x in fired
                          if x["new"]["items_clear_mm"] is not None and x["new"]["items_clear_mm"] < 0],
    }
    pairs = [x for x in rows if "old" in x]
    b = sum(1 for p in pairs if p["old"]["success"] and not p["new"]["success"])
    c = sum(1 for p in pairs if not p["old"]["success"] and p["new"]["success"])
    out["cells"]["pairs"] = {"n": len(pairs), "identical": sum(p["identical"] for p in pairs),
                             "old_success": sum(p["old"]["success"] for p in pairs),
                             "new_success": sum(p["new"]["success"] for p in pairs), "b_c": [b, c],
                             "mcnemar_p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}
    # QA 2026-12-09 的 F004 臂（同預設、無 F005；摘要欄位）對照
    Q = json.loads(QA_REPRO.read_text())["held_t208d"]["pairs"]
    qa = []
    for qp in Q:
        x = next((r for r in rows if r["kind"] == "t208d" and r["seed"] == qp["seed"]), None)
        if x is None:
            continue
        nw, q = x["new"], qp["new"]
        same = (nw["outcome"] == q["outcome"] and nw["n_correct"] == q["n_correct"] and nw["stops"] == q["stops"]
                and nw["makespan"] == q["makespan"] and nw["pick_fail"] == q["pick_fail"]
                and nw["operator"] == q["operator"])
        qa.append({"seed": qp["seed"], "legacy_overlap": nw["legacy_clear_mm"] is not None
                   and nw["legacy_clear_mm"] < 0, "same_as_qa": same, "qa_outcome": q["outcome"],
                   "new_outcome": nw["outcome"], "qa_makespan": q["makespan"], "new_makespan": nw["makespan"]})
    out["cells"]["qa_compare"] = {"rows": qa, "n": len(qa),
                                  "same_nonoverlap": sum(1 for x in qa if x["same_as_qa"] and not x["legacy_overlap"]),
                                  "n_nonoverlap": sum(1 for x in qa if not x["legacy_overlap"])}

    # ---- 相機合併普查（f005=True 主臂；注入假象分類）
    def art(x):
        n = x["new"]
        if n["static_clear_mm"] is not None and n["static_clear_mm"] < 0:
            return "static"
        if n["items_clear_mm"] is not None and n["items_clear_mm"] < 0:
            return "items"
        return "clean"

    cam = []
    for x in rows:
        cs = x["new"]["camera"]
        cam.append({"kind": x["kind"], "name": x["name"], "seed": x["seed"], "artifact": art(x) if x["new"]["fired"]
                    else "no_fire", "captures": cs["captures"], "merged_captures": cs["merged_captures"],
                    "pairs": cs["pairs"], "outcome": x["new"]["outcome"], "alarms": x["new"]["alarms"]})
    old_cam = []
    for x in pairs:
        cs = x["old"]["camera"]
        old_cam.append({"kind": x["kind"], "name": x["name"], "seed": x["seed"], "captures": cs["captures"],
                        "merged_captures": cs["merged_captures"], "pairs": cs["pairs"], "outcome": x["old"]["outcome"]})
    sh = [r for r in runs.values() if r["kind"] == "shift"]

    def _agg(sel):
        return {"episodes": len(sel), "with_merge": sum(1 for e in sel if e["merged_captures"]),
                "captures": sum(e["captures"] for e in sel), "merged_captures": sum(e["merged_captures"] for e in sel)}

    out["camera"] = {
        "cells": cam, "old_arm": old_cam,
        "by_artifact": {a: _agg([e for e in cam if e["artifact"] == a]) for a in ("clean", "items", "static", "no_fire")},
        "clean_fail_with_merge": [(e["kind"], e["name"], e["seed"], e["outcome"]) for e in cam
                                  if e["artifact"] in ("clean", "no_fire") and e["merged_captures"]
                                  and e["outcome"] != "success"],
        "shift": [{"seed": r["seed"], **r["camera"]} for r in sorted(sh, key=lambda r: r["seed"])],
    }
    # ---- 班次：vs F004 JSON（F004 開）
    F4 = {(x["cond"], x["seed"]): x["new"] for x in json.loads(F004.read_text())["shift"]["rows"]}
    shr = []
    for r in sorted(sh, key=lambda r: r["seed"]):
        ref = F4[("r20", r["seed"])]
        keys = ("finished", "sorted", "pretouch_stops", "pick_fail", "operator", "downtime", "availability",
                "scrapped", "removed", "audit_bad", "abnormal_end", "bans")
        diff = [k for k in keys if json.loads(json.dumps(r[k])) != json.loads(json.dumps(ref[k]))]
        shr.append({"seed": r["seed"], "identical": not diff, "diff_keys": diff,
                    "finished": r["finished"], "sorted": r["sorted"], "operator": r["operator"], "wall": r["wall"]})
    out["shift"] = shr

    # ---- 驗證：f005=True × 舊旗標 vs 既有 JSON
    ver = []
    F2 = {(r["kind"], r["name"], r["seed"]): r for r in json.loads(F002.read_text())["results"]
          if r["f002"] and r["kind"] in ("t208d", "t304")}
    F1 = {(r["kind"], r["seed"]): r for r in json.loads(F001.read_text())["results"]
          if r.get("low_release") and r["kind"] == "t208d"}
    F3 = {}
    for ln in F003_CELL.read_text().splitlines():
        d = json.loads(ln)
        jj = json.loads(d["job"])
        if jj[1] == "move" and jj[4] is True and jj[5] is True and jj[6] is None:
            F3[jj[2]] = d["res"]
    for r in runs.values():
        if r["kind"] != "verify":
            continue
        ref = {"t208d-F002": lambda: F2[("t208d", "move", r["seed"])],
               "t304-F002": lambda: F2[("t304", "P7", r["seed"])],
               "t208d-F001": lambda: F1[("t208d", r["seed"])],
               "t208d-F003": lambda: F3[r["seed"]]}[r["name"]]()
        f = next((x for x in r.get("faults", []) if x.get("fired")), {})
        ver.append({"case": r["name"], "seed": r["seed"], "identical": _same(ref, r),
                    "legacy_clear_mm": f.get("legacy_clear_mm"), "rule": f.get("rule"),
                    "outcome": r["outcome"], "makespan": r["makespan"], "ref_makespan": ref["makespan"]})
    out["verify"] = sorted(ver, key=lambda v: v["case"])
    OUT.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print("wrote", OUT)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--geom", action="store_true")
    a = ap.parse_args()
    if a.geom:
        geom(a.procs)
    elif not a.summary:
        geom(a.procs)
        run(a.procs)
    s = summarize()
    print(json.dumps({k: v for k, v in s.get("cells", {}).items() if k not in ("rows",)}, ensure_ascii=False,
                     default=float)[:3000])
