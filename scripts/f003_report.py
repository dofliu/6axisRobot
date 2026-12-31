"""F003 修正驗證：鬆爪時指墊–物件接觸鎖死（PyBullet 持久流形過期法向）與未張開原因判別。

(a) 受控試驗 `--bench`（`contactfix.release_trial`，無工作站、私有 URDF）：
    物件 4 種（cube／block60＝seed 51 藍柱 60 mm 方向／block40／cyl）× 持物轉角 Δψ 11 值 × 指墊–物件偏角 4 值
    × 鬆爪高度 3 值（下壓 2 mm／放到底／懸空 30 mm）× 修正開/關。量測：反向舊點（每指）、最大法向夾角、
    是否鎖死（張開 0.4 s 後行程 > 2 mm）、張開期間物件水平位移（拖走）。
(b) 工作站回合 `--cell`（逐筆快取 data/f003_runs/cell.jsonl）：
    階段 1（F003 開啟）：seed 51 兩臂、QA 新保留種子 45–66 推移（guard 開/關）、T208d 推移 1–11、標稱 1–4、
    drop/no_close_tr 1–2、no_open_tr 1–11（注入「驅動器無回應」）、T304 P1 nth 1 × 3＋P7 nth 1–2。
    階段 2（F003 關閉）：seed 51 兩臂＋「舊接觸＋新判別」臂，以及階段 1 有清除（purge）的回合配對重跑。
    所有回合裝只讀的鬆爪普查（每次張開指令：持物淨轉角 Δψ＝張開時夾爪世界偏航 − 上次閉合時、
    指墊內面接觸法向最大夾角、反向點數與是否兩指皆有），F003 開啟時在清除之前記錄。
(c) `--summary`：彙總寫 data/2026-12-09_F003.json；逐位元比對 F002 報告（data/2026-12-08_F002.json，f002=True 臂）
    與 QA 新保留種子（docs/qa/data/2026-12-08_T6_repro.json）。

用法：PYTHONPATH=.:scripts python3 scripts/f003_report.py --bench --cell --summary [--procs 3]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = "2026-12-09_F003"
DATA = Path("data")
RUNS = DATA / "f003_runs"
CELL_CACHE = RUNS / "cell.jsonl"
BENCH_CACHE = RUNS / "bench.json"
F002_JSON = DATA / "2026-12-08_F002.json"
QA_JSON = Path("docs/qa/data/2026-12-08_T6_repro.json")
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}

KINDS = ["block60", "cube", "block40", "cyl"]
DPSI = [0, 45, 85, 95, 110, 135, 150, 165, 180, -135, -180]
YAW_OFF = [0.0, 0.4, 0.8, 1.6]
Z_REL = [-0.002, 0.0, 0.03]
HELD = list(range(45, 67))
CMP_KEYS = ("outcome", "success", "n_correct", "n_items", "makespan", "tree_status", "pick_release", "final", "faults",
            "pretouch", "alarms", "operator", "recoveries", "skills")


# ---------------------------------------------------------------------- 受控試驗
def bench_job(a):
    from sixaxis.contactfix import release_trial

    kind, dpsi, yaw_off, z_rel, fix = a
    return release_trial(kind, dpsi, yaw_off_deg=yaw_off, z_rel=z_rel, fix=fix)


def run_bench(procs: int):
    grid = list(itertools.product(KINDS, DPSI, YAW_OFF, Z_REL, [False, True]))
    w = time.time()
    with Pool(procs) as p:
        rows = p.map(bench_job, grid, chunksize=4)
    RUNS.mkdir(parents=True, exist_ok=True)
    BENCH_CACHE.write_text(json.dumps({"rows": rows, "wall": time.time() - w}, default=float))
    print(f"bench {len(rows)} trials, {time.time() - w:.0f} s")


# ---------------------------------------------------------------------- 鬆爪普查（只讀）
CENSUS: list = []


def _census():
    """Gripper.close/open 類別層包裝：只讀夾爪偏航與指墊接觸（不改模擬）。F003 的 ReleaseFix 在原 open 內，
    所以普查記錄的是清除之前的狀態。"""
    from sixaxis import gripper as GR
    from sixaxis.contactfix import COS_STALE, pad_contacts, pad_frame, wrap_deg

    if getattr(GR.Gripper, "_f003_census", False):
        return
    oc, oo = GR.Gripper.close, GR.Gripper.open

    def yaw(g):
        R = pad_frame(g.cid, g.id, GR.BASE_LINK)[1]
        return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))

    def close(self, force):
        self._f003_yaw = yaw(self)
        return oc(self, force)

    def open_(self, force: float = 50.0):
        pc = pad_contacts(self.cid, self.id)
        if pc:
            st = [c for c in pc if c["cos"] <= COS_STALE]
            y0 = getattr(self, "_f003_yaw", None)
            CENSUS.append({"dpsi": None if y0 is None else wrap_deg(yaw(self) - y0),
                           "max_angle": max(c["angle_deg"] for c in pc), "n_pts": len(pc), "n_stale": len(st),
                           "stale_L": sum(1 for c in st if c["link"] == GR.FINGER_LINKS[0]),
                           "stale_R": sum(1 for c in st if c["link"] == GR.FINGER_LINKS[1]),
                           "force": float(force)})
        return oo(self, force)

    GR.Gripper.close, GR.Gripper.open = close, open_
    GR.Gripper._f003_census = True


def cell_job(a):
    import f002_report as F

    F._instrument()
    _census()
    CENSUS.clear()
    kind, name, seed, nth, guard, f003, rf = a
    w = time.time()
    if kind == "t304":
        from sixaxis.guard import CellFault
        from sixaxis.ordercell import run_order

        m = run_order(T304_PROGS[name], seed=seed, n_tray=3, T_m=15.0, faults=[CellFault("move", nth=nth)], f003=f003,
                      f004=False, f005=False, f006=False, f013=False)
    else:
        from sixaxis.guard import run_guard_cell

        m = run_guard_cell(seed, name, guard=guard, f003=f003, release_fix=rf, f004=False, f005=False, f006=False, f013=False)
    s = F._slim(m)
    s.update(kind=kind, name=name, seed=seed, nth=nth, guard=guard, f003=f003, release_fix=f003 if rf is None else rf,
             release_purges=m.get("release_purges", []), census=list(CENSUS), wall=time.time() - w,
             gripper_fault=m.get("gripper_fault"), operator_full=m.get("operator", []),
             alarms_full=m.get("alarms", []))
    return s


def _key(a):
    return json.dumps(list(a))


def _cached() -> dict:
    out = {}
    if CELL_CACHE.exists():
        for line in CELL_CACHE.read_text().splitlines():
            r = json.loads(line)
            out[r["job"]] = r["res"]
    return out


def _run_jobs(jobs, procs):
    done = _cached()
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if todo:
        with Pool(procs) as p, CELL_CACHE.open("a") as f:
            for j, r in zip(todo, p.imap(cell_job, todo)):
                f.write(json.dumps({"job": _key(j), "res": r}, default=float) + "\n")
                f.flush()
                print(f"  {j} → {r['outcome']} {r.get('n_correct')}/{r.get('n_items')} "
                      f"purges={len(r['release_purges'])} "
                      f"alarms={r['alarms']} op={r['operator']} {r['wall']:.0f}s", flush=True)
    return _cached()


def stage1():
    J = [("s51", "move", 51, None, g, True, None) for g in (True, False)]
    J += [("held", "move", s, None, g, True, None) for s in HELD for g in (True, False)]
    J += [("t208d", "move", s, None, True, True, None) for s in range(1, 12)]
    J += [("nominal", "nominal", s, None, True, True, None) for s in range(1, 5)]
    J += [("other", sc, s, None, True, True, None) for sc in ("drop", "no_close_tr") for s in (1, 2)]
    J += [("no_open", "no_open_tr", s, None, True, True, None) for s in range(1, 12)]
    J += [("t304", "P1", s, 1, True, True, None) for s in (1, 13, 25)] + [("t304", "P7", n, n, True, True, None)
                                                                         for n in (1, 2)]
    return J


def stage2(done):
    J = [("s51", "move", 51, None, g, False, None) for g in (True, False)]
    J += [("s51", "move", 51, None, True, True, False)]  # 舊接觸模型＋新判別
    J += [("held", "move", s, None, g, False, None) for s in (45, 46) for g in (True, False)]  # 無清除回合的對照
    J += [("no_open", "no_open_tr", s, None, True, False, None) for s in (3, 4)]
    for j in stage1():
        r = done.get(_key(j))
        if r is not None and r["release_purges"]:
            j2 = (*j[:5], False, None)
            if j2 not in J:
                J.append(j2)
    return J


def run_cell(procs: int):
    RUNS.mkdir(parents=True, exist_ok=True)
    done = _run_jobs(stage1(), procs)
    _run_jobs(stage2(done), procs)


# ---------------------------------------------------------------------- 彙總
def _same(a: dict, b: dict) -> dict:
    return {k: a.get(k) == b.get(k) for k in CMP_KEYS if k in a and k in b}


def summarize_bench() -> dict:
    B = json.loads(BENCH_CACHE.read_text())
    rows = B["rows"]
    out = {"n": len(rows), "wall": B["wall"]}
    off = [r for r in rows if not r["fix"]]
    on = [r for r in rows if r["fix"]]
    # 預測檢驗：反向舊點只在 |Δψ| > 90° 出現
    out["stale_only_beyond_90"] = all(abs(r["dpsi_deg"]) > 90 for r in off if r["n_stale"] > 0)
    tab = {}
    for d in DPSI:
        rs = [r for r in off if r["dpsi_deg"] == d]
        tab[str(d)] = {"n": len(rs), "stale": sum(r["n_stale"] > 0 for r in rs),
                       "both_pads": sum(r["both_pads"] for r in rs), "locked": sum(r["locked"] for r in rs),
                       "drag_gt1mm": sum((not r["locked"]) and r["obj_dxy_mm"] > 1.0 and r["z_rel_mm"] <= 0 for r in rs),
                       "max_dxy_table_mm": max((r["obj_dxy_mm"] for r in rs if r["z_rel_mm"] <= 0), default=0.0),
                       "max_angle_deg": max(r["max_angle_deg"] for r in rs)}
    out["by_dpsi_off"] = tab
    byk = {}
    for k in KINDS:
        rs = [r for r in off if r["kind"] == k]
        byk[k] = {"n": len(rs), "stale": sum(r["n_stale"] > 0 for r in rs), "locked": sum(r["locked"] for r in rs),
                  "max_dxy_table_mm": max(r["obj_dxy_mm"] for r in rs if r["z_rel_mm"] <= 0)}
    out["by_kind_off"] = byk
    byz = {}
    for z in Z_REL:
        rs = [r for r in off if abs(r["z_rel_mm"] - z * 1e3) < 1e-6]
        byz[f"{z * 1e3:+.0f}mm"] = {"n": len(rs), "locked": sum(r["locked"] for r in rs),
                                    "stale": sum(r["n_stale"] > 0 for r in rs)}
    out["by_z_off"] = byz
    lk = [r for r in off if r["locked"]]
    out["locked_all_both_pads"] = all(r["both_pads"] for r in lk)
    out["locked_min_angle_deg"] = min((r["max_angle_deg"] for r in lk), default=None)
    bp = [r for r in off if r["both_pads"]]
    out["both_pads_lock_vs_angle"] = sorted({(round(r["max_angle_deg"]), r["locked"]) for r in bp})
    out["off"] = {"locked": len(lk), "stale_trials": sum(r["n_stale"] > 0 for r in off),
                  "max_dxy_table_mm": max(r["obj_dxy_mm"] for r in off if r["z_rel_mm"] <= 0 and not r["locked"])}
    out["on"] = {"locked": sum(r["locked"] for r in on), "purged": sum(r["purges"] > 0 for r in on),
                 "max_dxy_table_mm": max(r["obj_dxy_mm"] for r in on if r["z_rel_mm"] <= 0),
                 "purge_iff_stale": all((r["purges"] > 0) == (r["n_stale"] > 0) for r in on)}
    # 無反向點的試驗：修正開/關逐位元相同
    idx = {(r["kind"], r["dpsi_deg"], r["yaw_off_deg"], r["z_rel_mm"]): r for r in off}
    same = [all(r[k] == idx[(r["kind"], r["dpsi_deg"], r["yaw_off_deg"], r["z_rel_mm"])][k]
                for k in ("stroke_open_mm", "obj_dxy_mm", "obj_shift_mm", "max_angle_deg"))
            for r in on if r["n_stale"] == 0]
    out["no_stale_identical"] = {"n": len(same), "identical": int(sum(same))}
    return out


def summarize_cell() -> dict:
    done = _cached()
    R = list(done.values())
    f2 = json.loads(F002_JSON.read_text())["results"]
    qa = {p["seed"]: p for p in json.loads(QA_JSON.read_text())["f002_new"]["pairs"]}

    def get(kind, name, seed, nth, guard, f003, rf=None):
        return done.get(_key((kind, name, seed, nth, guard, f003, rf)))

    out = {}
    # (1) seed 51
    s51 = {}
    for g in (True, False):
        for f in (False, True):
            r = get("s51", "move", 51, None, g, f)
            s51[f"guard={g},f003={f}"] = {k: r[k] for k in ("outcome", "n_correct", "n_items", "makespan", "alarms",
                                                            "operator", "release_purges", "gripper_fault")}
    r = get("s51", "move", 51, None, True, True, False)
    s51["guard=True,old_contact+jam_detect"] = {k: r[k] for k in ("outcome", "n_correct", "makespan", "alarms",
                                                                  "operator_full", "gripper_fault")}
    out["seed51"] = s51
    # (2) 逐位元重現：F003 開啟且無清除的回合 vs F002 報告（f002=True）
    ident = []
    for r in R:
        if not r["f003"] or r["release_purges"] or r["kind"] not in ("t208d", "nominal", "other", "no_open", "t304"):
            continue
        k = {"t208d": "t208d", "nominal": "nominal", "other": "other", "no_open": "other", "t304": "t304"}[r["kind"]]
        ref = next((x for x in f2 if x["kind"] == k and x["name"] == r["name"] and x["seed"] == r["seed"]
                    and x.get("nth") == r["nth"] and x["f002"]), None)
        if ref is None:
            continue
        sm = _same(r, ref)
        ident.append({"kind": r["kind"], "name": r["name"], "seed": r["seed"], "nth": r["nth"],
                      "identical": all(sm.values()), "diff": [k for k, v in sm.items() if not v]})
    out["vs_f002"] = {"n": len(ident), "identical": sum(x["identical"] for x in ident),
                      "rows": [x for x in ident if not x["identical"]]}
    # (3) QA 新保留種子 45–66（guard=True）：F003 開啟 vs QA（F002 臂）
    held = []
    for s in HELD:
        r1 = get("held", "move", s, None, True, True)
        r0 = get("held", "move", s, None, True, False)
        q = qa.get(s)
        held.append({"seed": s, "qa_outcome": q["new"], "qa_correct": q["new_correct"],
                     "f003_outcome": r1["outcome"], "f003_correct": r1["n_correct"], "purges": len(r1["release_purges"]),
                     "f003_off_outcome": None if r0 is None else r0["outcome"],
                     "f003_off_alarms": None if r0 is None else r0["alarms"],
                     "f003_off_operator": None if r0 is None else r0["operator"],
                     "f003_operator": r1["operator"], "f003_alarms": r1["alarms"]})
    out["held_guard"] = held
    from collections import Counter

    out["held_guard_counts"] = {"qa_f002": dict(Counter(h["qa_outcome"] for h in held)),
                                "f003": dict(Counter(h["f003_outcome"] for h in held)),
                                "qa_vs_f003_same_outcome": sum(h["qa_outcome"] == h["f003_outcome"] for h in held),
                                "with_purge": [h["seed"] for h in held if h["purges"]]}
    held_t208a = []
    for s in HELD:
        r1 = get("held", "move", s, None, False, True)
        r0 = get("held", "move", s, None, False, False)
        held_t208a.append({"seed": s, "f003": r1["outcome"], "f003_correct": r1["n_correct"],
                           "purges": len(r1["release_purges"]),
                           "f003_off": None if r0 is None else r0["outcome"],
                           "f003_off_correct": None if r0 is None else r0["n_correct"]})
    out["held_t208a"] = held_t208a
    out["held_t208a_counts"] = {"f003": dict(Counter(h["f003"] for h in held_t208a)),
                                "with_purge": [h["seed"] for h in held_t208a if h["purges"]]}
    # (4) 配對：有清除的回合，F003 關閉時的結果
    pairs = []
    for r in R:
        if r["f003"] and r["release_purges"] and r["release_fix"]:
            r0 = get(r["kind"], r["name"], r["seed"], r["nth"], r["guard"], False)
            pairs.append({"kind": r["kind"], "name": r["name"], "seed": r["seed"], "guard": r["guard"],
                          "purges": r["release_purges"], "on": [r["outcome"], r["n_correct"], r["alarms"], r["operator"]],
                          "off": None if r0 is None else [r0["outcome"], r0["n_correct"], r0["alarms"], r0["operator"]]})
    out["purge_pairs"] = pairs
    # (5) 無清除時 F003 開/關逐位元相同（同一回合兩臂）
    same_oo = []
    for r in R:
        if r["f003"] and not r["release_purges"] and r["release_fix"]:
            r0 = get(r["kind"], r["name"], r["seed"], r["nth"], r["guard"], False)
            if r0 is not None:
                sm = _same(r, r0)
                same_oo.append({"kind": r["kind"], "seed": r["seed"], "guard": r["guard"], "identical": all(sm.values()),
                                "diff": [k for k, v in sm.items() if not v]})
    out["on_off_no_purge"] = {"n": len(same_oo), "identical": sum(x["identical"] for x in same_oo),
                              "rows": [x for x in same_oo if not x["identical"]]}
    # (6) no_open 注入（驅動器無回應）：判別結果
    no = [r for r in R if r["kind"] == "no_open" and r["f003"]]
    out["no_open_inject"] = {"n": len(no), "jammed_alarms": sum("jammed" in r["alarms"] for r in no),
                             "no_open_alarms": sum("no_open" in r["alarms"] for r in no),
                             "outcomes": dict(Counter(r["outcome"] for r in no)),
                             "gripper_fault": dict(Counter(str(r["gripper_fault"]) for r in no))}
    # (7) 普查：每次張開（有指墊接觸）
    # seed 51 同時出現在 s51 與 held（同一回合）：普查只取 held，避免重複計數
    cen = [dict(c, kind=r["kind"], seed=r["seed"], guard=r["guard"], f003=r["f003"]) for r in R for c in r["census"]
           if (r["release_fix"] or not r["f003"]) and r["kind"] != "s51"]
    cen_on = [c for c in cen if c["f003"]]
    out["census"] = {
        "n_open_with_contact": len(cen_on),
        "dpsi_abs_gt90": sum(c["dpsi"] is not None and abs(c["dpsi"]) > 90 for c in cen_on),
        "stale": sum(c["n_stale"] > 0 for c in cen_on),
        "stale_both": sum(c["stale_L"] > 0 and c["stale_R"] > 0 for c in cen_on),
        "stale_only_if_dpsi_gt90": all(c["dpsi"] is not None and abs(c["dpsi"]) > 90 for c in cen_on if c["n_stale"] > 0),
        "dpsi_gt90_with_stale": [sum(c["n_stale"] > 0 for c in cen_on if c["dpsi"] is not None and abs(c["dpsi"]) > 90),
                                 sum(1 for c in cen_on if c["dpsi"] is not None and abs(c["dpsi"]) > 90)],
        "hist_dpsi": np.histogram([abs(c["dpsi"]) for c in cen_on if c["dpsi"] is not None],
                                  bins=[0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180])[0].tolist(),
        "rows": cen_on,
    }
    out["walls"] = {"n_runs": len(R), "total_s": float(sum(r["wall"] for r in R))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--cell", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    if a.bench:
        run_bench(a.procs)
    if a.cell:
        run_cell(a.procs)
    if a.summary:
        out = {"tag": TAG, "numpy": np.__version__, "bench": summarize_bench(), "cell": summarize_cell()}
        shift = sorted(RUNS.glob("t305a_*.json"))
        out["shift"] = [json.loads(p.read_text()) for p in shift]
        (DATA / f"{TAG}.json").write_text(json.dumps(out, default=float, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in out["bench"].items() if k not in ("by_dpsi_off",)}, default=float)[:3000])
        c = out["cell"]
        print(json.dumps({k: c[k] for k in ("seed51", "vs_f002", "held_guard_counts", "held_t208a_counts",
                                            "on_off_no_purge", "no_open_inject")}, default=float, ensure_ascii=False)[:4000])
        print({k: v for k, v in c["census"].items() if k != "rows"})


if __name__ == "__main__":
    main()
