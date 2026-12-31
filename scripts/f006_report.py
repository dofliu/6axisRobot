"""F006 修正驗證：俯視相機前景連通區的合併判別與分割（`OverheadCamera.segment`，`CellConfig.seg_fix`，`f006=`）。

1. control：受控試驗台（`segment.PairBench`，不推進模擬、間隙為精確幾何值）——
   * pairs：取料區相機／輸送帶末端相機 × 間隙 0–10 mm × 9 種類別序對 × 5 次隨機位姿（兩件皆在 ROI 內 3 mm）；
   * singles：單一零件（直立、側躺、傾斜 5/10/20°）＝合併判別不應觸發（誤判率）；
   * tipped：側躺零件緊鄰直立零件（直立件應找到、側躺件應被偵測或未知障礙覆蓋）；
   * triples：三件成列/成團、間隙 0–2 mm。
   同一張影像同時跑舊偵測（segment=False）與新偵測，真值（分割影像 body id、零件位姿）只用於量測。
2. cells：F005 的回合集合（T208d 推移 seed 45–100、T304 推移 24 回合、T305b λ_f = 20 seed 1–3 班次）以 F001–F006 全開重跑，
   相機普查：每張影像以同一張影像再跑一次舊偵測，記錄真值合併連通區（≥ 2 個零件 body，各 ≥ 20 px）中各零件被
   舊/新偵測找到（類別相符、一致、xy 誤差 ≤ 5 mm）或被覆蓋（任一偵測輪廓與零件俯視輪廓相交）的比例；
   觸發合併判別但真值為單一零件的連通區＝誤分割。回合結果與 data/2026-12-10_F005.json 逐回合比對
   （無合併影像的回合應逐位元相同：完工時間浮點全等）。
3. verify：f006=False, f013=False 重跑 T304 P7 s61 與 T208d move s76（F005 JSON 的合併回合），須與 F005 JSON 完全相同。

每回合快取 data/f006_runs/<key>.json（不入庫），彙總寫 data/<TAG>.json。numpy 2.5.3（與 F002–F005 報告相同）。

用法：PYTHONPATH=.:scripts python3 scripts/f006_report.py --control [--procs 4]   （受控試驗，≈ 10 分鐘/4 行程）
      PYTHONPATH=.:scripts python3 scripts/f006_report.py --cells [--procs 4]     （回合＋班次，≈ 50 分鐘/4 行程）
      PYTHONPATH=.:scripts python3 scripts/f006_report.py --summary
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

TAG = "2026-12-10_F006"
OUT = Path("data") / f"{TAG}.json"
CACHE = Path("data/f006_runs")
F005 = Path("data/2026-12-10_F005.json")
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}
T208D_SEEDS = list(range(45, 101))
T304_CASES = [("P1", 1)] + [("P7", n) for n in range(1, 6)]
T304_OFFS = (36, 48, 60, 72)
VERIFY = [("t304", "P7", 61, 1), ("t208d", "move", 76, None)]
MIN_BODY_PX = 20
FOUND_MM = 5.0
CLS = ("red", "blue", "green")
GAPS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0)
REPS = 5


# ====================================================================== 共用：真值評分
def _foot(cls: str, pos, quat):
    from sixaxis.injectgeom import hull2, vertices
    from sixaxis.sorting import CLASSES

    return hull2(vertices(CLASSES[cls].spec, pos, quat)[:, :2])


def _upright(cls: str, quat) -> bool:
    """零件「可被找到」：圓柱/長方柱 z 軸鉛直（5° 內）；方塊任一軸鉛直即可（立方體對稱）。"""
    import pybullet as pb

    R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
    c = np.cos(np.radians(5.0))
    if cls == "red":
        return bool(np.max(np.abs(R[2, :])) >= c)
    return bool(abs(R[2, 2]) >= c)


def score_image(dets, bodies: list[dict]) -> list[dict]:
    """bodies：[{"body", "cls", "pos", "quat"}]；回傳每件 {found, covered, err_mm}。"""
    from sixaxis.sorting import _overlap

    out = []
    for b in bodies:
        xy = np.asarray(b["pos"][:2])
        fp = _foot(b["cls"], b["pos"], b["quat"])
        cand = [d for d in dets if d.cls == b["cls"] and d.consistent and d.source != "unknown"]
        err = min((float(np.hypot(*(d.xy - xy))) * 1e3 for d in cand), default=None)
        found = err is not None and err <= FOUND_MM and b["upright"]
        covered = found or any(_overlap(np.asarray(d.poly), fp) for d in dets)
        out.append({"found": bool(found), "covered": bool(covered), "err_mm": err})
    return out


def _same_dets(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if (x.cls, x.yaw, x.w, x.l, x.height, x.roundness, x.n_px, x.consistent) != (
                y.cls, y.yaw, y.w, y.l, y.height, y.roundness, y.n_px, y.consistent):
            return False
        if not (np.array_equal(x.xy, y.xy) and np.array_equal(x.chroma, y.chroma)):
            return False
    return True


# ====================================================================== 1. 受控試驗
_BENCH = None


def _bench():
    global _BENCH
    if _BENCH is None:
        from sixaxis.segment import PairBench

        _BENCH = PairBench()
    return _BENCH


def _roi(cam: str):
    from sixaxis import shift as SH
    from sixaxis.sorting import ZONE

    return ZONE if cam == "bench" else SH.BELT_ROI


def _inside(P, roi, m=0.003) -> bool:
    return bool(P[:, 0].min() > roi[0] + m and P[:, 0].max() < roi[1] - m and P[:, 1].min() > roi[2] + m
                and P[:, 1].max() < roi[3] - m)


def _quat_yaw(yaw):
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def _pose_lowest(cls, quat, xy):
    """姿態 quat 下使最低頂點貼台面的中心高度。"""
    from sixaxis import scene as S
    from sixaxis.injectgeom import vertices
    from sixaxis.sorting import CLASSES

    V = vertices(CLASSES[cls].spec, (xy[0], xy[1], 0.0), quat)
    return S.BENCH_TOP - float(V[:, 2].min())


def _tipped_quat(kind: str, yaw: float, tilt_deg: float = 0.0, axis_ang: float = 0.0):
    """側躺/傾斜姿態：lie_x＝繞物件 x 轉 90°（圓柱側躺、長方柱以 40×70 面朝下）、lie_y＝繞 y 轉 90°（60×70 面朝下）；
    tilt＝繞水平軸（方位 axis_ang）傾斜 tilt_deg。之後再繞世界 z 轉 yaw。"""
    import pybullet as pb

    q = (0.0, 0.0, 0.0, 1.0)
    if kind == "lie_x":
        q = pb.getQuaternionFromEuler((np.pi / 2, 0.0, 0.0))
    elif kind == "lie_y":
        q = pb.getQuaternionFromEuler((0.0, np.pi / 2, 0.0))
    elif kind == "tilt":
        ax = (float(np.cos(axis_ang)), float(np.sin(axis_ang)), 0.0)
        q = pb.getQuaternionFromAxisAngle(ax, np.radians(tilt_deg))
    _, qq = pb.multiplyTransforms((0, 0, 0), _quat_yaw(yaw), (0, 0, 0), q)
    return tuple(float(v) for v in qq)


def control_trial(spec: dict) -> dict:
    """spec：{"cam", "parts": [{"cls", "xy", "quat", "z"}], ...}；回傳舊/新偵測評分。"""
    B = _bench()
    B.clear()
    bodies = []
    for p in spec["parts"]:
        b = B.place(p["cls"], p["xy"], 0.0, quat=p["quat"], z=p["z"])
        bodies.append({"body": b, "cls": p["cls"], "pos": (p["xy"][0], p["xy"][1], p["z"]), "quat": p["quat"],
                       "upright": _upright(p["cls"], p["quat"])})
    C = B.cams[spec["cam"]]
    rgb, depth, seg = C.capture(B.s.cid)
    o0, o1 = {}, {}
    d0 = C.detect_image(rgb, depth, seg, None, 150, o0, segment=False)
    d1 = C.detect_image(rgb, depth, seg, None, 150, o1, segment=True)
    body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)
    lab = o0["labels"]
    comp = {}
    for b in bodies:
        px = lab[body == b["body"]]
        px = px[px > 0]
        comp[b["body"]] = int(np.bincount(px).argmax()) if len(px) >= MIN_BODY_PX else 0
    labs = [comp[b["body"]] for b in bodies if comp[b["body"]] > 0]
    merged = len(set(labs)) < len(labs)
    flags = o1.get("segment", [])
    single_flag = []
    for f in flags:
        n_b = sum(1 for b in bodies if comp[b["body"]] == f["label"])
        if n_b < 2:
            single_flag.append(f["reason"])
    s0, s1 = score_image(d0, bodies), score_image(d1, bodies)
    return {**{k: v for k, v in spec.items() if k != "parts"},
            "cls": [p["cls"] for p in spec["parts"]], "merged": merged, "identical": _same_dets(d0, d1),
            "flags": [f["reason"] for f in flags], "single_flag": single_flag,
            "old": s0, "new": s1, "n_old": len(d0), "n_new": len(d1),
            "src_new": [d.source for d in d1], "upright": [b["upright"] for b in bodies]}


def control_specs() -> list[dict]:
    from sixaxis.segment import pair_offset

    rng = np.random.default_rng(6006)
    specs = []

    def place_pair(cam, ca, qa, cb, qb_yaw, gap, za=None, tag="pairs"):
        roi = _roi(cam)
        for _ in range(200):
            ya, yb, phi = rng.uniform(-np.pi, np.pi, 3)
            qa_ = qa(ya) if callable(qa) else _quat_yaw(ya)
            if za is None:
                r = pair_offset(ca, ya, cb, yb, phi, gap)
            else:  # 側躺件（A）與直立件（B）的俯視輪廓間隙
                r = _offset_general(ca, qa_, cb, _quat_yaw(yb), phi, gap)
            FA, FB = _foot(ca, (0, 0, 0), qa_), _foot(cb, (r * np.cos(phi), r * np.sin(phi), 0), _quat_yaw(yb))
            for _k in range(200):  # 平移：兩件俯視輪廓皆在 ROI 內 3 mm
                c = np.array([rng.uniform(roi[0], roi[1]), rng.uniform(roi[2], roi[3])])
                if _inside(FA + c, roi) and _inside(FB + c, roi):
                    break
            else:
                continue
            bxy = c + r * np.array([np.cos(phi), np.sin(phi)])
            if True:
                parts = [{"cls": ca, "xy": c.tolist(), "quat": qa_, "z": za(qa_, c) if za else None},
                         {"cls": cb, "xy": bxy.tolist(), "quat": _quat_yaw(yb), "z": None}]
                for p in parts:
                    if p["z"] is None:
                        p["z"] = _pose_lowest(p["cls"], p["quat"], p["xy"])
                specs.append({"set": tag, "cam": cam, "gap_mm": gap * 1e3, "parts": parts})
                return
        raise RuntimeError("placement failed")

    for cam in ("bench", "belt"):
        for gap in GAPS:
            for ca in CLS:
                for cb in CLS:
                    for _ in range(REPS):
                        place_pair(cam, ca, None, cb, None, gap * 1e-3)
    # singles：直立 10 × 類別、側躺、傾斜
    for cam in ("bench", "belt"):
        roi = _roi(cam)
        for cls in CLS:
            kinds = ([("upright", 0.0)] * 10 + [("tilt", 5.0)] * 4 + [("tilt", 10.0)] * 4 + [("tilt", 15.0)] * 4
                     + [("tilt", 20.0)] * 4)
            if cls != "red":
                kinds += [("lie_x", 0.0)] * 4
            if cls == "blue":
                kinds += [("lie_y", 0.0)] * 4
            for kind, tilt in kinds:
                for _ in range(4000):
                    yaw, ax = rng.uniform(-np.pi, np.pi, 2)
                    q = _quat_yaw(yaw) if kind == "upright" else _tipped_quat(kind, yaw, tilt, ax)
                    c = np.array([rng.uniform(roi[0], roi[1]), rng.uniform(roi[2], roi[3])])
                    if _inside(_foot(cls, (c[0], c[1], 0), q), roi):
                        specs.append({"set": "singles", "cam": cam, "pose": kind, "tilt": tilt, "gap_mm": None,
                                      "parts": [{"cls": cls, "xy": c.tolist(), "quat": q,
                                                 "z": _pose_lowest(cls, q, c)}]})
                        break
    # tipped：側躺（圓柱 lie_x、長方柱 lie_x/lie_y）緊鄰直立件
    for cam in ("bench", "belt"):
        for ca, kind in (("green", "lie_x"), ("blue", "lie_x"), ("blue", "lie_y")):
            for cb in CLS:
                for gap in (0.0, 1.0, 2.0, 3.0):
                    place_pair(cam, ca, lambda y, k=kind: _tipped_quat(k, y), cb, None, gap * 1e-3,
                               za=lambda q, c, a=ca: _pose_lowest(a, q, c), tag="tipped")
    # leaning：傾斜 10°/20° 的零件（頂面非水平、無核心）緊鄰直立件，間隙 1 mm
    for cam in ("bench", "belt"):
        for ca in CLS:
            for cb in CLS:
                for tilt in (10.0, 20.0):
                    ax = float(rng.uniform(-np.pi, np.pi))
                    place_pair(cam, ca, lambda y, t=tilt, a=ax: _tipped_quat("tilt", y, t, a), cb, None, 1e-3,
                               za=lambda q, c, a=ca: _pose_lowest(a, q, c), tag="leaning")
    # triples：A–B–C 成列或成團（B 在 A 旁、C 在 B 旁，間隙 0–2 mm）
    for cam in ("bench", "belt"):
        for _ in range(30):
            cl = [CLS[i] for i in rng.integers(0, 3, 3)]
            gaps = rng.choice([0.0, 0.5, 1.0, 2.0], 2)
            spec = _triple(rng, cam, cl, gaps)
            if spec is not None:
                specs.append(spec)
    return specs


def _offset_general(ca, qa, cb, qb, phi, gap) -> float:
    from sixaxis.injectgeom import poly_sdist

    A = _foot(ca, (0, 0, 0), qa)
    u = np.array([np.cos(phi), np.sin(phi)])
    lo, hi = 0.0, 0.25
    for _ in range(32):  # 區間 0.2–0.25 m / 2³² < 1e-10 m
        r = (lo + hi) / 2
        if poly_sdist(A, _foot(cb, (r * u[0], r * u[1], 0), qb)) < gap:
            lo = r
        else:
            hi = r
    return (lo + hi) / 2


def _triple(rng, cam, cl, gaps):
    from sixaxis.injectgeom import poly_sdist

    roi = _roi(cam)
    for _ in range(200):
        ys = rng.uniform(-np.pi, np.pi, 3)
        qs = [_quat_yaw(y) for y in ys]
        phi1, phi2 = rng.uniform(-np.pi, np.pi, 2)
        r1 = _offset_general(cl[0], qs[0], cl[1], qs[1], phi1, gaps[0] * 1e-3)
        b0 = r1 * np.array([np.cos(phi1), np.sin(phi1)])
        r2 = _offset_general(cl[1], qs[1], cl[2], qs[2], phi2, gaps[1] * 1e-3)
        d0 = b0 + r2 * np.array([np.cos(phi2), np.sin(phi2)])
        F0 = [_foot(k, (p[0], p[1], 0), q) for k, p, q in zip(cl, (np.zeros(2), b0, d0), qs, strict=True)]
        if poly_sdist(F0[0], F0[2]) < 0.0:
            continue
        for _k in range(200):
            c = np.array([rng.uniform(roi[0], roi[1]), rng.uniform(roi[2], roi[3])])
            if all(_inside(f + c, roi) for f in F0):
                break
        else:
            continue
        b, d = c + b0, c + d0
        parts = [{"cls": k, "xy": p.tolist(), "quat": q, "z": _pose_lowest(k, q, p)}
                 for k, p, q in zip(cl, (c, b, d), qs, strict=True)]
        return {"set": "triples", "cam": cam, "gap_mm": [g for g in gaps], "parts": parts}
    return None


def run_control(procs: int):
    specs = control_specs()
    print(len(specs), "control trials", flush=True)
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(control_trial, specs, chunksize=8)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "control.json").write_text(json.dumps({"rows": res, "wall": time.time() - t0}, ensure_ascii=False,
                                                   default=float))
    print(f"control done {time.time() - t0:.0f}s", flush=True)


# ====================================================================== 2. 回合（相機普查）
def instrument_camera(cell, log: list):
    """包住 `cell.cam.capture/detect`（實例屬性）：偵測結果不變（segment 依 cell 設定），
    另以同一張影像跑舊偵測（segment=False），並以分割影像真值評分合併連通區與誤分割。"""
    import pybullet as pb

    from sixaxis.injectgeom import hull2, poly_sdist, vertices
    from sixaxis.sorting import CLASSES, OCCL_PX

    cam = cell.cam
    cap0, det0 = cam.capture, cam.detect
    stash: dict = {}

    def capture(cid):
        r = cap0(cid)
        stash["img"] = r
        return r

    def cls_map() -> dict:
        live = getattr(cell, "_live", None)
        if live is not None:
            return {b: it.cls for b, (it, _p) in live.items() if it is not None}
        return {it.body: it.cls for it in cell.items}

    def detect(cid, robot_id=None, min_px=150, out=None):
        o = {} if out is None else out
        dets = det0(cid, robot_id, min_px, o)
        rgb, depth, seg = stash["img"]
        occl = int(o.get("occluded_px", 0))
        o_old: dict = {}
        old = cam.detect_image(rgb, depth, seg, robot_id, min_px, o_old, segment=False)
        lab = o_old["labels"]
        body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)
        parts = set(cell.s.wc.parts)
        cm = None
        comps = []
        bodies_in = {}
        for k in range(1, int(lab.max()) + 1):
            m = lab == k
            if int(m.sum()) < min_px:
                continue
            ids, cnt = np.unique(body[m], return_counts=True)
            P = [int(i) for i, c in zip(ids, cnt, strict=True) if int(i) in parts and c >= MIN_BODY_PX]
            bodies_in[k] = P
            if len(P) >= 2:
                cm = cls_map() if cm is None else cm
                bl = []
                for b in P:
                    pos, quat = pb.getBasePositionAndOrientation(b, physicsClientId=cid)
                    c = cm.get(b)
                    if c in CLASSES:
                        bl.append({"body": b, "cls": c, "pos": pos, "quat": quat, "upright": _upright(c, quat)})
                s0, s1 = score_image(old, bl), score_image(dets, bl)
                gap = None
                if len(bl) >= 2:
                    W = [vertices(CLASSES[x["cls"]].spec, x["pos"], x["quat"]) for x in bl[:2]]
                    gap = float(poly_sdist(hull2(W[0][:, :2]), hull2(W[1][:, :2])) * 1e3)
                comps.append({"label": k, "bodies": [b["body"] for b in bl], "cls": [b["cls"] for b in bl],
                              "upright": [b["upright"] for b in bl], "old": s0, "new": s1, "gap_mm": gap,
                              "occluded": occl > OCCL_PX,
                              "flagged": any(f["label"] == k for f in (o.get("segment") or []))})
        flags = o.get("segment", []) or []
        false_flags = [{"reason": f["reason"], "n_bodies": len(bodies_in.get(f["label"], []))}
                       for f in flags if len(bodies_in.get(f["label"], [])) < 2]
        log.append({"t": float(cell.t), "occluded_px": occl, "n_old": len(old), "n_new": len(dets), "merged": comps,
                    "flags": [f["reason"] for f in flags], "false_flags": false_flags,
                    "identical": _same_dets(old, dets),
                    "src": [d.source for d in dets if d.source != "cc"]})
        return dets

    cam.capture, cam.detect = capture, detect


def _cam_summary(log: list) -> dict:
    """occluded：手臂遮擋 > OCCL_PX 的影像（工作站會丟棄並重拍；F006 不分割）另計。"""
    from sixaxis.sorting import OCCL_PX

    mc = [c for x in log for c in x["merged"]]
    return {"captures": len(log), "merged_captures": sum(1 for x in log if x["merged"]),
            "occluded_captures": sum(1 for x in log if x["occluded_px"] > OCCL_PX),
            "merged_used": sum(1 for x in log if x["merged"] and x["occluded_px"] <= OCCL_PX),
            "flagged_captures": sum(1 for x in log if x["flags"]),
            "changed_captures": sum(1 for x in log if not x["identical"]),
            "false_flags": [f for x in log for f in x["false_flags"]],
            "merged_nomflag": sum(1 for x in log if x["merged"] and not x["flags"]),
            "comps": mc, "first_t": next((x["t"] for x in log if x["merged"]), None),
            "src": sorted({s for x in log for s in x["src"]})}


def _key(j) -> str:
    kind, name, seed, nth, f6 = j
    return f"{kind}_{name}_s{seed}_n{nth}_f{int(f6)}"


def cell_jobs() -> list:
    js = [("shift", "r20", s, None, True) for s in (1, 2, 3)]
    js += [("t208d", "move", s, None, True) for s in T208D_SEEDS]
    for nm, n in T304_CASES:
        js += [("t304", nm, n + o, n, True) for o in T304_OFFS]
    js += [(k, nm, s, n, False) for k, nm, s, n in VERIFY]
    return js


def _slim_cell(m: dict) -> dict:
    keep = ("seed", "scenario", "outcome", "success", "n_correct", "n_items", "makespan", "tree_status",
            "pick_release", "final", "faults", "pretouch", "bans")
    s = {k: m[k] for k in keep if k in m}
    s["alarms"] = [a["kind"] for a in m.get("alarms", [])]
    s["operator"] = [o["why"] for o in m.get("operator", [])]
    s["recoveries"] = [r["kind"] for r in m.get("recoveries", [])]
    s["skills"] = [(r["action"], bool(r["ok"]), round(r["t0"], 3), round(r["t1"], 3)) for r in m.get("skills", [])]
    return s


def cell_job(j):
    out = CACHE / f"{_key(j)}.json"
    if out.exists():
        return json.loads(out.read_text())
    kind, name, seed, nth, f6 = j
    w = time.time()
    log: list = []
    if kind == "shift":
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=1800.0, ban_fix=True, seg_fix=f6, contact_fix=False, deadlock_fix=False),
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
                 bans=[{k2: v for k2, v in x.items() if k2 != "pts"} for x in m.get("bans", [])],
                 alarms=[(x["kind"], round(x["t"], 3)) for x in m["alarms"]],
                 interventions=[{k2: v for k2, v in x.items() if k2 in ("why", "t", "D", "removed")}
                                for x in m.get("interventions", [])])
        m = r
    else:
        from sixaxis.guard import CellFault, GuardCell, GuardConfig, scenarios
        from sixaxis.ordercell import OrderCell
        from sixaxis.taskcell import CellConfig

        gcfg = GuardConfig(guard=True, recount=True, jam_detect=True)
        if kind == "t304":  # = run_order 預設（F001–F006 開）
            cfg = CellConfig(policy="bt", seed=seed, T_m=15.0, n_tray=3, t_limit=600.0, low_release=True,
                             pretouch=True, release_fix=True, ban_fix=True, seg_fix=f6, contact_fix=False)
            c = OrderCell(ccfg=cfg, gcfg=gcfg, inject=(CellFault("move", nth=nth),), program=T304_PROGS[name],
                          inject_static=True)
        else:  # = run_guard_cell 預設
            cfg = CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, low_release=True, pretouch=True,
                             release_fix=True, ban_fix=True, seg_fix=f6, contact_fix=False)
            c = GuardCell(ccfg=cfg, gcfg=gcfg, inject=tuple(scenarios(seed)["move"]), inject_static=True)
        instrument_camera(c, log)
        try:
            m = c.run()
        finally:
            c.close()
        m["scenario"] = "move"
        m = _slim_cell(m)
    m["camera"] = _cam_summary(log)
    m.update(kind=kind, name=name, seed=seed, nth=nth, f006=f6, wall=time.time() - w, numpy=np.__version__)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, ensure_ascii=False, default=float))
    return m


def run_cells(procs: int, only: str | None = None):
    js = cell_jobs()
    if only:
        js = [j for j in js if _key(j).startswith(only)]
    todo = [j for j in js if not (CACHE / f"{_key(j)}.json").exists()]
    print(len(js), "jobs,", len(todo), "to run", flush=True)
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(cell_job, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r['kind']} {r['name']} s{r['seed']} "
                  f"f006={r['f006']} {r.get('outcome', r.get('finished'))} wall={r['wall']:.0f}s "
                  f"merged={r['camera']['merged_captures']} flagged={r['camera']['flagged_captures']}", flush=True)


# ====================================================================== 3. 彙總
def _agg_scores(rows, key):
    n = sum(len(r[key]) for r in rows)
    f = sum(s["found"] for r in rows for s in r[key])
    c = sum(s["covered"] for r in rows for s in r[key])
    return n, f, c


def summarize() -> dict:
    from scipy.stats import binomtest

    from sixaxis.stats import wilson

    out: dict = {"tag": TAG, "numpy": np.__version__}
    cp = CACHE / "control.json"
    if cp.exists():
        R = json.loads(cp.read_text())
        rows = R["rows"]
        ctl: dict = {"n": len(rows), "wall": R["wall"]}
        pairs = [r for r in rows if r["set"] == "pairs"]
        tab = []
        for cam in ("bench", "belt"):
            for g in GAPS:
                sel = [r for r in pairs if r["cam"] == cam and abs(r["gap_mm"] - g) < 1e-9]
                ms = [r for r in sel if r["merged"]]
                n, f0, c0 = _agg_scores(ms, "old")
                _, f1, c1 = _agg_scores(ms, "new")
                tab.append({"cam": cam, "gap_mm": g, "n": len(sel), "merged": len(ms), "parts": n,
                            "old_found": f0, "new_found": f1, "new_covered": c1,
                            "nonmerged_identical": sum(r["identical"] for r in sel if not r["merged"]),
                            "nonmerged": sum(1 for r in sel if not r["merged"]),
                            "split2": sum(1 for r in ms if "split2" in r["src_new"]),
                            "unknown": sum(1 for r in ms if "unknown" in r["src_new"])})
        ctl["pairs"] = tab
        ms = [r for r in pairs if r["merged"]]
        n, f0, c0 = _agg_scores(ms, "old")
        _, f1, c1 = _agg_scores(ms, "new")
        ctl["pairs_total"] = {"trials": len(pairs), "merged": len(ms), "parts": n, "old_found": f0, "new_found": f1,
                              "new_covered": c1, "old_wilson": list(wilson(f0, n)), "new_wilson": list(wilson(f1, n)),
                              "nonmerged": sum(1 for r in pairs if not r["merged"]),
                              "nonmerged_identical": sum(r["identical"] for r in pairs if not r["merged"]),
                              "same_class_touch": [{"cam": r["cam"], "cls": r["cls"], "src": r["src_new"],
                                                    "new": [s["found"] for s in r["new"]]}
                                                   for r in pairs if r["gap_mm"] == 0 and r["cls"][0] == r["cls"][1]],
                              "misses": [{"cam": r["cam"], "gap": r["gap_mm"], "cls": r["cls"], "src": r["src_new"],
                                          "new": r["new"]} for r in ms if not all(s["found"] for s in r["new"])],
                              "max_err_mm": max((s["err_mm"] for r in ms for s in r["new"]
                                                 if s["found"]), default=None),
                              "err_mm": [s["err_mm"] for r in ms for s in r["new"] if s["found"]]}
        sg = [r for r in rows if r["set"] == "singles"]
        ctl["singles"] = [{"cam": cam, "pose": p, "tilt": t, "n": len(sel),
                           "flagged": sum(1 for r in sel if r["flags"]),
                           "identical": sum(r["identical"] for r in sel),
                           "reasons": sorted({f for r in sel for f in r["flags"]})}
                          for cam in ("bench", "belt")
                          for p, t in (("upright", 0.0), ("tilt", 5.0), ("tilt", 10.0), ("tilt", 15.0), ("tilt", 20.0),
                                       ("lie_x", 0.0), ("lie_y", 0.0))
                          for sel in [[r for r in sg if r["cam"] == cam and r["pose"] == p and r["tilt"] == t]]
                          if sel]
        tp = [r for r in rows if r["set"] == "tipped"]
        ctl["tipped"] = {"n": len(tp), "merged": sum(r["merged"] for r in tp),
                         "upright_found_old": sum(r["old"][1]["found"] for r in tp if r["merged"]),
                         "upright_found_new": sum(r["new"][1]["found"] for r in tp if r["merged"]),
                         "tipped_covered_old": sum(r["old"][0]["covered"] for r in tp if r["merged"]),
                         "tipped_covered_new": sum(r["new"][0]["covered"] for r in tp if r["merged"]),
                         "nonmerged_identical": sum(r["identical"] for r in tp if not r["merged"]),
                         "nonmerged": sum(1 for r in tp if not r["merged"]),
                         "src": sorted({s for r in tp for s in r["src_new"]}),
                         "rows": [{"cam": r["cam"], "gap": r["gap_mm"], "cls": r["cls"], "merged": r["merged"],
                                   "src": r["src_new"], "old": r["old"], "new": r["new"]} for r in tp]}
        ln = [r for r in rows if r["set"] == "leaning"]
        ctl["leaning"] = {"n": len(ln), "merged": sum(r["merged"] for r in ln),
                          "upright_found_old": sum(r["old"][1]["found"] for r in ln if r["merged"]),
                          "upright_found_new": sum(r["new"][1]["found"] for r in ln if r["merged"]),
                          "tilted_covered_old": sum(r["old"][0]["covered"] for r in ln if r["merged"]),
                          "tilted_covered_new": sum(r["new"][0]["covered"] for r in ln if r["merged"]),
                          "nonmerged_identical": sum(r["identical"] for r in ln if not r["merged"]),
                          "nonmerged": sum(1 for r in ln if not r["merged"]),
                          "reasons": sorted({f for r in ln for f in r["flags"]}),
                          "src": sorted({s for r in ln for s in r["src_new"]}),
                          "rows": [{"cam": r["cam"], "cls": r["cls"], "merged": r["merged"], "flags": r["flags"],
                                    "src": r["src_new"], "old": r["old"], "new": r["new"]} for r in ln]}
        ctl["reasons"] = {k: sum(1 for r in rows for f in r["flags"] if f == k)
                          for k in ("cores", "oversize", "residual")}
        tr = [r for r in rows if r["set"] == "triples"]
        mt = [r for r in tr if r["merged"]]
        n, f0, c0 = _agg_scores(mt, "old")
        _, f1, c1 = _agg_scores(mt, "new")
        ctl["triples"] = {"n": len(tr), "merged": len(mt), "parts": n, "old_found": f0, "new_found": f1,
                          "new_covered": c1, "nonmerged_identical": sum(r["identical"] for r in tr if not r["merged"]),
                          "nonmerged": sum(1 for r in tr if not r["merged"]),
                          "misses": [{"cam": r["cam"], "gap": r["gap_mm"], "cls": r["cls"], "src": r["src_new"],
                                      "new": r["new"]} for r in mt if not all(s["found"] for s in r["new"])]}
        allr = rows
        ctl["false_flag_components"] = sum(len(r["single_flag"]) for r in allr)
        ctl["false_flag_rows"] = [{"set": r["set"], "cam": r["cam"], "pose": r.get("pose"), "tilt": r.get("tilt"),
                                   "cls": r["cls"], "reasons": r["single_flag"]} for r in allr if r["single_flag"]]
        out["control"] = ctl

    # ---- 回合
    runs = {}
    for j in cell_jobs():
        p = CACHE / f"{_key(j)}.json"
        if p.exists():
            runs[_key(j)] = json.loads(p.read_text())
    if runs:
        F5 = json.loads(F005.read_text())
        ref = {(r["kind"], r["name"], r["seed"]): r["new"] for r in F5["cells"]["rows"]}
        ref_sh = {r["seed"]: r for r in F5["shift"]}
        rows = []
        for r in sorted((r for r in runs.values() if r["kind"] in ("t208d", "t304") and r["f006"]),
                        key=lambda x: (x["kind"], x["name"], x["seed"])):
            o = ref.get((r["kind"], r["name"], r["seed"]))
            cam = r["camera"]
            st = [p for p in r.get("pretouch", []) if p.get("stopped")]
            row = {"kind": r["kind"], "name": r["name"], "seed": r["seed"], "outcome": r["outcome"],
                   "success": r["outcome"] == "success", "makespan": r["makespan"], "n_correct": r.get("n_correct"),
                   "stops": len(st), "operator": r["operator"], "alarms": r["alarms"],
                   "captures": cam["captures"], "merged_captures": cam["merged_captures"],
                   "flagged_captures": cam["flagged_captures"], "changed_captures": cam["changed_captures"],
                   "false_flags": cam["false_flags"], "src": cam["src"]}
            if o is not None:
                row.update(f005_outcome=o["outcome"], f005_success=o["success"], f005_makespan=o["makespan"],
                           f005_merged=o["camera"]["merged_captures"], f005_operator=o["operator"],
                           identical=(o["outcome"] == r["outcome"] and o["makespan"] == r["makespan"]
                                      and o["n_correct"] == r.get("n_correct") and o["stops"] == len(st)
                                      and o["operator"] == r["operator"] and o["alarms"] == r["alarms"]
                                      and o["camera"]["captures"] == cam["captures"]))
            rows.append(row)
        allc = [c for r in runs.values() if r["kind"] in ("t208d", "t304", "shift") and r["f006"]
                for c in r["camera"]["comps"]]
        comps = [c for c in allc if not c["occluded"]]  # 工作站實際使用的影像（遮擋 > OCCL_PX 者丟棄重拍）
        n = sum(len(c["new"]) for c in comps)
        fu = sum(1 for c in comps for s, u in zip(c["new"], c["upright"], strict=True) if u)
        f0 = sum(s["found"] for c in comps for s in c["old"])
        f1 = sum(s["found"] for c in comps for s in c["new"])
        c1 = sum(s["covered"] for c in comps for s in c["new"])
        caps = sum(r["camera"]["captures"] for r in runs.values() if r["f006"])
        ff = [f for r in runs.values() if r["f006"] for f in r["camera"]["false_flags"]]
        b = sum(1 for x in rows if "f005_success" in x and x["f005_success"] and not x["success"])
        c = sum(1 for x in rows if "f005_success" in x and not x["f005_success"] and x["success"])
        out["cells"] = {
            "rows": rows,
            "t208d": {"n": sum(1 for x in rows if x["kind"] == "t208d"),
                      "success": sum(x["success"] for x in rows if x["kind"] == "t208d")},
            "t304": {"n": sum(1 for x in rows if x["kind"] == "t304"),
                     "success": sum(x["success"] for x in rows if x["kind"] == "t304"),
                     "rejected": sum(1 for x in rows if x["kind"] == "t304" and x["outcome"] == "rejected")},
            "identical": sum(1 for x in rows if x.get("identical")),
            "nonmerged": sum(1 for x in rows if x["merged_captures"] == 0 and x.get("f005_merged", 0) == 0),
            "nonmerged_identical": sum(1 for x in rows if x["merged_captures"] == 0 and x.get("f005_merged", 0) == 0
                                       and x.get("identical")),
            "changed": [{k: x[k] for k in ("kind", "name", "seed", "f005_outcome", "outcome", "f005_makespan",
                                           "makespan", "f005_merged", "merged_captures", "f005_operator", "operator")}
                        for x in rows if not x.get("identical")],
            "b_c": [b, c], "mcnemar_p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0,
            "census": {"captures": caps, "merged_comps": len(comps), "merged_comps_occluded": len(allc) - len(comps),
                       "merged_comps_flagged": sum(1 for c in comps if c["flagged"]),
                       "occluded_captures": sum(r["camera"]["occluded_captures"] for r in runs.values() if r["f006"]),
                       "gaps_mm": [c["gap_mm"] for c in comps],
                       "parts": n, "parts_upright": fu,
                       "old_found": f0, "new_found": f1, "new_covered": c1,
                       "flagged_captures": sum(r["camera"]["flagged_captures"] for r in runs.values() if r["f006"]),
                       "changed_captures": sum(r["camera"]["changed_captures"] for r in runs.values() if r["f006"]),
                       "merged_noflag": sum(r["camera"]["merged_nomflag"] for r in runs.values() if r["f006"]),
                       "false_flags": ff,
                       "comps": [{"kind": r["kind"], "name": r["name"], "seed": r["seed"], "cls": cc["cls"],
                                  "occluded": cc["occluded"], "flagged": cc["flagged"], "gap_mm": cc["gap_mm"],
                                  "upright": cc["upright"], "old": [s["found"] for s in cc["old"]],
                                  "new": [s["found"] for s in cc["new"]],
                                  "cov": [s["covered"] for s in cc["new"]],
                                  "err": [s["err_mm"] for s in cc["new"]]}
                                 for r in runs.values() if r["f006"] for cc in r["camera"]["comps"]]},
        }
        shr = []
        for r in sorted((r for r in runs.values() if r["kind"] == "shift"), key=lambda r: r["seed"]):
            o = ref_sh.get(r["seed"], {})
            shr.append({"seed": r["seed"], "finished": r["finished"], "sorted": r["sorted"],
                        "operator": r["operator"], "downtime": r["downtime"], "availability": r["availability"],
                        "pick_fail": r["pick_fail"], "scrapped": r["scrapped"], "removed": r["removed"],
                        "audit_bad": r["audit_bad"], "abnormal_end": r["abnormal_end"],
                        "pretouch_stops": r["pretouch_stops"], "bans": len(r["bans"]),
                        "alarms": r.get("alarms"), "interventions": r.get("interventions"),
                        "f005_finished": o.get("finished"), "f005_sorted": o.get("sorted"),
                        "f005_operator": o.get("operator"),
                        "camera": {k: v for k, v in r["camera"].items() if k != "comps"},
                        "merged_parts": [{"cls": cc["cls"], "old": [s["found"] for s in cc["old"]],
                                          "new": [s["found"] for s in cc["new"]]} for cc in r["camera"]["comps"]],
                        "wall": r["wall"]})
        out["shift"] = shr
        ver = []
        for r in runs.values():
            if r["f006"]:
                continue
            o = ref[(r["kind"], r["name"], r["seed"])]
            st = [p for p in r.get("pretouch", []) if p.get("stopped")]
            ver.append({"kind": r["kind"], "name": r["name"], "seed": r["seed"], "outcome": r["outcome"],
                        "makespan": r["makespan"], "ref_outcome": o["outcome"], "ref_makespan": o["makespan"],
                        "identical": (o["outcome"] == r["outcome"] and o["makespan"] == r["makespan"]
                                      and o["stops"] == len(st) and o["operator"] == r["operator"]
                                      and o["camera"]["captures"] == r["camera"]["captures"]
                                      and o["camera"]["merged_captures"] == r["camera"]["merged_captures"])})
        out["verify"] = ver
    OUT.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print("wrote", OUT)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--only", default=None, help="只跑 key 前綴相符的回合（例如 t304_P7_s61）")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.control:
        run_control(a.procs)
    if a.cells:
        run_cells(a.procs, a.only)
    s = summarize()
    print(json.dumps({k: (v if k != "rows" else len(v)) for k, v in s.get("cells", {}).items()
                      if k not in ("rows", "census")}, ensure_ascii=False, default=float)[:3000])
