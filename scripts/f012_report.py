"""F012 工作站的兩個既有缺口：`SortCell` 的鬆爪接觸修正、控制器力矩夾限。

設計與判準（正式評估前提交；看到結果後不修改，另外加做的分析在報告中標明）
--------------------------------------------------------------------------
(a) 鬆爪接觸修正 `SortConfig.release_fix`（F003 的 `ReleaseFix`；T111 的 `SortCell` 當初沒有套用）
  場景：
    t111  T111 報告的 54 個完整系統場景（seq_optimal／greedy／scan 各 12、post_plan 8、dense_full 10），原模型；
    new   40 個新場景 scatter(5000–5039)、預設設定，三種手臂模型：base（原模型）、rotor（轉子慣量）、
          full（轉子慣量＋手指 0.15 m/s）。
  每個場景先以 release_fix=False 執行，並以只讀的 `ReleaseProbe` 記錄每次鬆爪（持物淨轉角、反向舊點、物件位移）；
  出現過反向舊點的場景再以 release_fix=True 重跑。沒有反向舊點的場景，修正不會動作 → 只抽 12 個重跑，確認逐位元相同。
  「被帶走」＝鬆爪前到退離到搬運高度後，物件位移（三維）> 5 mm（料盤格單邊間隙 4 mm、料箱投放點離壁 10 mm；
     煙霧測試的已知失敗回合是圓柱黏在單一指墊上被提起，水平位移只有 0.2 mm，所以要看三維位移）；
  「場景失敗」＝T111 的 success 為否（任一件不在目的地）。
  A1 不變差：沒有任何場景由成功變成失敗。
  A2 有效：開啟後，被帶走的鬆爪數為 0（關閉時若為 0，則只能說沒有觀察到，不宣稱有效）。
  A3 抽查的 12 個無反向舊點場景逐位元相同（最終物件位姿、週期、每次鬆爪紀錄）。
(b) 力矩夾限 `tau_clip`（× 額定；1.0＝額定，預設 None）
  B1 受控停止（`drivetrain.stop_trial`；down／up 0.25、0.5、0.75 m/s 與 swing 45、90 deg/s × ahead／here × 有無轉子 ×
     夾限 None／1.0／0.75／0.5）。
     這部分在開發時已用煙霧測試看過一部分數值，判準不算事先訂定，只用來說明取捨：
     C1 ahead、down、v ≤ 0.75 m/s、有轉子：夾限 1.0 使停止行程增加 ≤ 1 mm（預觸餘裕 5 mm 的 20 %）；
     C2 here、v ≤ 0.5 m/s（工作站直線段的峰值速度 V_LIN）與 swing ≤ 90 deg/s、有轉子、夾限 1.0：
        偏離原路徑 ≤ 5 mm（規劃器對障礙物的最小餘裕 5 mm），且 0.2 s 後關節速度 ≤ 0.01 rad/s。
  B2 故障班次 T305b（T_a = 15 s、20 次/h、600 s）full × 夾限 None／1.0 × 種子 1–6
     （None 的種子 1–3 應與 F011a 相同）；
  B3 T208d 夾持滑脫 `drop` full × 夾限 None／1.0 × 種子 1–11（觸發序號分層，專門量 `lost` 急停）。
     C3 班次：每個種子的產出差 ≤ 1 件、合計差 ≤ 5 %、介入次數相同、警報種類沒有新增，
        且所有預觸停止都停在接觸之前（指墊真值間隙 > 0）；
     C4 T208d drop：每個種子的結果（outcome）與正確件數相同。
  C1–C4 都成立 → 建議 `rotor=1.0` 時一併使用 `tau_clip=1.0`；任一不成立 → 不建議，並說明原因。
(c) 描述項（沒有判準）：其他會鬆爪的模組是否也有反向舊點——randplace 的腳本與 3 個 RL 模型、place 的腳本與
    最佳 RL 模型，T207 的 200 情境（RL 環境沒有 F003 的修正）。

PYTHONPATH=. python3 scripts/f012_report.py --sort      # (a)，逐場景快取於 F012_CACHE，可中斷續跑
PYTHONPATH=. python3 scripts/f012_report.py --stop      # B1（約 1 分鐘）
PYTHONPATH=. python3 scripts/f012_report.py --cells     # B2、B3
PYTHONPATH=. python3 scripts/f012_report.py --rl        # (c)
PYTHONPATH=. python3 scripts/f012_report.py --trace     # 看到結果後加做：四次鬆爪在搬運中的手內傾斜與接觸法向
PYTHONPATH=. python3 scripts/f012_report.py --analyse   # 彙總與判定 → data/<TAG>.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sixaxis.drivetrain import V_FINGER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
CACHE = Path(os.environ.get("F012_CACHE", ROOT / "data" / "f012_runs"))
TAG, F011A = "2026-12-29_F012", "2026-12-29_F011a"
PROCS = int(os.environ.get("F012_PROCS", "4"))
MODEL = {"base": {}, "rotor": {"rotor": 1.0}, "full": {"rotor": 1.0, "finger_vmax": V_FINGER}}
MOVED_MM = 5.0
N_IDENT = 12  # A3 抽查場景數
T111_SET = ([(f"seq_{m}", s, "base") for m in ("optimal", "greedy", "scan") for s in range(12)]
            + [("post_plan", s, "base") for s in range(8)] + [("dense_full", 3000 + s, "base") for s in range(10)])
NEW_SET = [("new", 5000 + s, m) for m in MODEL for s in range(40)]
STOPS = ([(m, v, st, r, c) for m in ("down", "up") for v in (0.25, 0.5, 0.75) for st in ("ahead", "here")
          for r in (None, 1.0) for c in (None, 1.0, 0.75, 0.5)]
         + [("swing", float(np.radians(v)), st, r, c) for v in (45, 90) for st in ("ahead", "here")
            for r in (None, 1.0) for c in (None, 1.0, 0.75, 0.5)])
CELLS = [("t305b", c, s) for s in range(1, 7) for c in (None, 1.0)] + [("drop", c, s) for s in range(1, 12) for c in (None, 1.0)]
RL_SITES = {"place": ("scripted", "sac_place_demo_s1"),
            "randplace": ("scripted", "sac_rand_demo_s0", "sac_rand_demo_s1", "sac_rand_demo_s2")}


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=float))
    tmp.rename(path)


# ---------------------------------------------------------------- (a) 分類工作站
def make_sort(group: str, seed: int, model: str, fix: bool):
    """(SortCell, 物件清單)；立柱與間距同 scripts/t111_report.py 的 POST、DENSE_GAP。"""
    from sixaxis import sorting as SO
    from sixaxis.planning import Box

    kw = {"sequence": group[4:]} if group.startswith("seq_") else {}
    extra = [Box((0.60, -0.20, 0.15), (0.015, 0.04, 0.15), "post")] if group == "post_plan" else []
    parts = SO.scatter(seed, gap=0.004 if group == "dense_full" else SO.GAP)
    return SO.SortCell(parts, SO.SortConfig(release_fix=fix, **MODEL[model], **kw), extra=extra), parts


def sort_name(group, seed, model, fix) -> str:
    return f"sort_{group}_{seed}_{model}_{'on' if fix else 'off'}.json"


def _sort_job(a) -> str:
    group, seed, model, fix = a
    out = CACHE / sort_name(*a)
    if not out.exists():
        from sixaxis.contactfix import ReleaseProbe

        w = time.time()
        c, parts = make_sort(group, seed, model, fix)
        cls = {p.body: p.cls.name for p in parts}
        pr = ReleaseProbe(c.s.g, clock=lambda: c.s.t)
        lin = c.lin

        def lin_(z, tag):
            ok = lin(z, tag)
            if tag in ("retreat", "recover"):
                pr.settle()
            return ok

        c.lin = lin_
        r = c.run()
        pr.settle()
        rows = [{**x, "cls": cls.get(x["body"])} for x in pr.detach()]
        keep = ("n_parts", "n_correct", "n_seated", "success", "cycle_s", "pick_fail", "errors", "n_planned", "release_purges")
        res = {"group": group, "seed": seed, "model": model, "fix": fix, "wall": time.time() - w,
               **{k: r[k] for k in keep}, "releases": rows,
               "final": [{k: f.get(k) for k in ("cls", "dest", "where", "pos", "tilt_deg", "pocket_err_mm")} for f in r["final"]]}
        c.close()
        save(out, res)
    return out.stem


def load_sort(fix: bool) -> dict:
    out = {}
    for g, s, m in T111_SET + NEW_SET:
        f = CACHE / sort_name(g, s, m, fix)
        if f.exists():
            out[g, s, m] = json.loads(f.read_text())
    return out


def stale(r: dict) -> bool:
    return any(x["n_stale"] for x in r["releases"])


def run_sort() -> None:
    jobs = [(*k, False) for k in T111_SET + NEW_SET]
    pool(_sort_job, sorted(jobs, key=lambda j: j[0] != "post_plan"))
    off = load_sort(False)
    hit = [k for k, r in off.items() if stale(r)]
    clean = [k for k in off if k not in hit]
    pick = [clean[int(i)] for i in np.linspace(0, len(clean) - 1, min(N_IDENT, len(clean)))]
    print(f"反向舊點場景 {len(hit)}/{len(off)}；抽查無舊點場景 {pick}", flush=True)
    pool(_sort_job, [(*k, True) for k in hit + pick])


class _Done(Exception):
    pass


def _trace_job(a) -> dict:
    """看到結果後加做：從夾住到鬆爪逐 10 ms 記錄手內傾斜（物件 z 軸對工具 −z 軸的夾角）、工具傾斜（對鉛直）與
    接觸法向最大夾角。purge：法向夾角超過此值就清除接觸點（檢驗過期法向是不是手內傾斜的原因）。"""
    import pybullet as pb

    from sixaxis import scene as S
    from sixaxis.contactfix import pad_contacts, pad_frame, purge_pads
    from sixaxis.gripper import BASE_LINK

    group, seed, model, idx, purge = a
    c, _ = make_sort(group, seed, model, False)
    s, st, rows = c.s, {"n": -1, "k": 0, "body": None, "purges": 0}, []
    close, open_, ap = s.g.close, s.g.open, s.sim.apply_torques

    def on_close(f):
        st["n"] += 1
        st["body"] = s.g.obj if st["n"] == idx else None
        return close(f)

    def on_open(f=50.0):
        if st["body"] is not None:
            raise _Done
        return open_(f)

    def deg(u, v) -> float:
        return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))

    def apply(tau):
        ap(tau)
        st["k"] += 1
        if st["body"] is None or st["k"] % 10:
            return
        q = pb.getBasePositionAndOrientation(st["body"], physicsClientId=s.cid)[1]
        zo = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)[:, 2]
        up = -pad_frame(s.cid, s.g.id, BASE_LINK)[1][:, 2]
        an = max((x["angle_deg"] for x in pad_contacts(s.cid, s.g.id, st["body"])), default=0.0)
        if purge is not None and an > purge:
            purge_pads(s.cid, s.g.id, S.GROUPS["arm"], S.MASKS["arm"])
            st["purges"] += 1
        rows.append((s.t, deg(zo, up), deg(up, np.array([0.0, 0.0, 1.0])), an))

    s.g.close, s.g.open, s.sim.apply_torques = on_close, on_open, apply
    try:
        c.run()
    except _Done:
        pass
    c.close()
    r = np.array(rows)
    k = next((i for i, x in enumerate(r) if x[1] > 5.0), None)
    return {"group": group, "seed": seed, "model": model, "index": idx, "purge": purge, "purges": st["purges"],
            "inhand_max": float(r[:, 1].max()), "inhand_end": float(r[-1, 1]), "tool_max": float(r[:, 2].max()), "angle_end": float(r[-1, 3]),
            "onset": None if k is None else {"t": float(r[k, 0]), "t_after_grip": float(r[k, 0] - r[0, 0]), "tool": float(r[k, 2]), "angle": float(r[k, 3])},
            "trace": np.round(r[::5], 2).tolist()}


def run_trace() -> None:
    """沒有反向舊點卻移動的兩次（post_plan 4、new 5004 full）＋淨轉角小卻有反向舊點的一次（post_plan 3）。"""
    def index(g, s, m, cond) -> int:
        return next(i for i, x in enumerate(json.loads((CACHE / sort_name(g, s, m, False)).read_text())["releases"]) if cond(x))

    lone = lambda x: x["moved_mm"] > MOVED_MM and not x["n_stale"]  # noqa: E731
    a, b = index("post_plan", 4, "base", lone), index("new", 5004, "full", lone)
    c = index("post_plan", 3, "base", lambda x: x["n_stale"] > 0)
    with get_context("spawn").Pool(PROCS) as p:
        save(CACHE / "trace.json", p.map(_trace_job, [("post_plan", 4, "base", a, None), ("post_plan", 4, "base", a, 10.0),
                                                      ("new", 5004, "full", b, None), ("post_plan", 3, "base", c, None)]))


# ---------------------------------------------------------------- (b) 停止與工作站
class StopMeter:
    """只讀：記錄每次「運動中下達零速度設定點」的停止——當下 TCP 速度、之後 0.2 s 內 TCP 的最大位移、
    偏離原運動方向的最大距離、力矩需求峰值。包住 `scene._hold` 與 `scene.sim.apply_torques`。"""

    def __init__(self, scene):
        self.s, self.rows, self.cur = scene, [], None
        self._hold0, self._apply0 = scene._hold, scene.sim.apply_torques
        scene._hold, scene.sim.apply_torques = self._hold, self._apply
        self.p_prev, self.p = None, None

    def _hold(self, q, qd=None, qdd=None):
        if qd is not None:
            self.cur = None  # 新的運動指令
        elif self.p_prev is not None:
            v = (self.p - self.p_prev) / self.s.dt
            q0, qd0 = self.s.sim.get_state()
            if np.abs(qd0).max() > 0.05:
                self.cur = {"t": round(self.s.t, 3), "v": float(np.linalg.norm(v)), "qd": float(np.abs(qd0).max()),
                            "ahead": bool(np.abs(np.asarray(q) - q0).max() > 1e-6), "travel_mm": 0.0, "dev_mm": 0.0,
                            "need": 0.0, "over_ms": 0.0, "n": 0}
                self.p0, self.u = self.p.copy(), v / max(np.linalg.norm(v), 1e-9)
                self.rows.append(self.cur)
        return self._hold0(q, qd, qdd)

    def _apply(self, tau):
        s = self.s
        self.p_prev, self.p = self.p, s.g.tcp_pos()
        if self.cur is not None and self.cur["n"] < 200:
            need = np.abs(np.asarray(tau if s.tau_lim is None else s.tau_need, float) / s.r.tau_max).max()
            d = self.p - self.p0
            al = float(d @ self.u)
            c = self.cur
            c["need"], c["over_ms"] = max(c["need"], float(need)), c["over_ms"] + 1e3 * s.dt * bool(need > 1.0)
            c["travel_mm"] = max(c["travel_mm"], 1e3 * al)
            c["dev_mm"] = max(c["dev_mm"], 1e3 * float(np.linalg.norm(d - al * self.u)))
            c["n"] += 1
        return self._apply0(tau)

    def detach(self) -> list[dict]:
        self.s._hold, self.s.sim.apply_torques = self._hold0, self._apply0
        return self.rows


def _stop_job(a) -> dict:
    from sixaxis.drivetrain import stop_1dof, stop_trial

    motion, v, stop, rotor, clip = a
    r = stop_trial(motion, v, stop, rotor, clip)
    if motion == "swing":
        m = stop_1dof(v, r["J1"], None if clip is None else 150.0 * clip, ahead=stop == "ahead")
        r["model"] = {k: m[k] for k in ("travel", "need", "sat_ms")} | {"trace": m["x"][1:len(r["trace"]["along"]) + 1]}
    keep = clip in (None, 1.0) and rotor is not None and v in (0.5, float(np.radians(90)))
    r["trace"] = r["trace"] if keep else None
    if r.get("model") and not keep:
        r["model"].pop("trace")
    return r


def _cell_job(a) -> str:
    kind, clip, seed = a
    out = CACHE / f"cell_{kind}_{'none' if clip is None else clip}_{seed}.json"
    if out.exists():
        return out.stem
    from sixaxis.speedaudit import CellSpeedMeter

    w, kw = time.time(), {**MODEL["full"], "tau_clip": clip}
    if kind == "t305b":
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=600.0, contact_fix=False, **kw), fcfg=FaultConfig(rate_h=20.0))
    else:
        from sixaxis.guard import GuardCell, GuardConfig, scenarios
        from sixaxis.taskcell import CellConfig

        c = GuardCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, t_limit=300.0, contact_fix=False, **kw),
                      gcfg=GuardConfig(guard=True), inject=tuple(scenarios(seed)["drop"]))
    m, st = CellSpeedMeter(c.s), StopMeter(c.s)
    try:
        r = c.run()
    finally:
        stops = st.detach()
        sp = m.detach()
        pt = [{k: h.get(k) for k in ("t", "v_tcp", "travel_mm", "travel_pred_mm", "gap_true_mm")}
              for h in (x.get("hit") or x for x in getattr(c, "pretouch_log", [])) if h.get("travel_mm") is not None]
        c.close()
    keep = (("output", "finished", "sorted", "n_cycles", "machine_util", "n_interventions", "availability", "skill_fail")
            if kind == "t305b" else ("outcome", "success", "n_correct", "n_items", "makespan", "tree_status"))
    save(out, {"kind": kind, "clip": clip, "seed": seed, "wall": time.time() - w, "speed": sp, "stops": stops, "pretouch": pt,
               **{k: r.get(k) for k in keep}, "alarms": [x.get("kind") for x in r.get("alarms", [])],
               "alarm_t": [round(x["t"], 3) for x in r.get("alarms", [])],
               "operator": [x.get("why") for x in r.get("operator", [])]})
    return out.stem


# ---------------------------------------------------------------- (c) RL 環境的鬆爪普查
def _rl_job(a) -> str:
    task, name, i = a
    out = CACHE / f"rl_{task}_{name}_{i}.json"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        from sixaxis import compare as C
        from sixaxis.contactfix import ReleaseProbe

        env, pol = C.make(task, name)
        rows = []
        for s in C.SEEDS[i:i + 25]:
            pr = ReleaseProbe(env.g)
            r = C.run_compare_episode(task, env, pol, s)
            pr.settle()
            rows.append({"seed": s, "success": bool(r["success"]),
                         "releases": [{k: x[k] for k in ("dpsi", "n_stale", "max_angle", "moved_mm")} for x in pr.detach()]})
        env.close()
        save(out, rows)
    return out.stem


def pool(fn, jobs: list) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(PROCS) as p:
        for k, name in enumerate(p.imap_unordered(fn, jobs)):
            if k % 10 == 0 or k == len(jobs) - 1:
                print(f"{time.time() - t0:7.1f}s {k + 1}/{len(jobs)} {name}", flush=True)


def main() -> None:
    if "--sort" in sys.argv:
        run_sort()
    if "--trace" in sys.argv:
        run_trace()
    if "--stop" in sys.argv:
        CACHE.mkdir(parents=True, exist_ok=True)
        with get_context("spawn").Pool(PROCS) as p:
            save(CACHE / "stop.json", p.map(_stop_job, STOPS, chunksize=4))
    if "--cells" in sys.argv:
        pool(_cell_job, CELLS)
    if "--rl" in sys.argv:
        pool(_rl_job, [(t, n, i) for t, ns in RL_SITES.items() for n in ns for i in range(0, 200, 25)])
    if "--analyse" in sys.argv:
        from f012_analyse import analyse, show

        M, old = analyse(), DATA / f"{TAG}.json"
        if old.exists():  # 保留圖、動畫與測試紀錄
            M |= {k: v for k, v in json.loads(old.read_text()).items() if k in ("anim", "figures", "pytest")}
        old.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
        show(M)


if __name__ == "__main__":
    main()
