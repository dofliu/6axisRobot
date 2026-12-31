"""F011a 模型選項（轉子反射慣量、手指速度上限）的重新稽核。

設計（正式評估前提交；看到結果後不修改，另外加做的分析在報告中標明）
------------------------------------------------------------------
條件（`sixaxis/drivetrain.py`；RL 策略與傳統基準都不重新訓練、不重新調整）：
  base   原模型（RL 部分直接引用 F010 JSON 的 t207 組，不重跑）
  finger 只加手指速度上限 0.15 m/s（引用 F010 的 slow 組）
  rotor  只加文獻值的轉子慣量 ROTOR_UR5（倍率 1）
  full   兩者都加 ← 主要條件
  s0.05／s0.2／s0.5  轉子慣量倍率（腕部約 0.012／0.047／0.117 kg·m²）＋手指速度上限（敏感度）
RL：T207 的 200 情境（種子 1000–1199）、同一個 `run_audit_episode`；full 跑 5 任務 × 19 方法，
    rotor 與倍率組跑 pick／place／randplace 的 10 個方法（超限發生的任務；reach 若在 full 的 J2 不成立才補跑）。
工作站（原模型是否也有超限、開啟選項後任務是否受影響；`CellSpeedMeter` 逐 1 ms 子步）：
    T111 `SortCell(scatter(seed))`、T208a `TaskCell`（bt、T_m = 15 s）各 5 種子（1–5）× base／finger／rotor／full；
    T305b 故障班次（T_a = 15 s、20 次/h、600 s）3 種子（1–3）× base／full。皆用各模組目前的預設設定。
判準：
  K1 full 條件下，pick／place／randplace 的 7 個 RL 模型合併的超限回合比例 ≤ 10 %（F010 原模型 93.5 %）
     → 「F010 的超限主要是這兩個模型缺項造成」成立。
  K2 T207 結論 J1–J4（定義同 F010：原判定取 T207，嚴格判定取本條件、超限即失敗）在 full 是否維持；
     敏感度：各倍率下 J1、J3、J4 的判定是否與 full 相同，並列出 J4 的有效產能比。
  K3 工作站「受影響」：(a) base 有任何一次 > 180 deg/s；(b) full 相對 base：任一回合成敗不同、
     平均完成時間（班次為產出）變化 > 5 %、或馬達力矩需求 τ/τ_max > 1。(a)(b) 分開回答。
  K4 建議 F011b 採用 full：K1 成立，且 5 個傳統基準在 full 的成功率相對原模型配對差的 95 % 區間下界都 ≥ −0.05。
     任一不成立 → 不建議直接採用，說明原因。
另外描述（不列入判準）：力矩飽和的回合與控制步比例、不重新訓練時 RL 成功率的變化、
  受控偏心閉合（PyBullet 近似 vs MuJoCo 原生 armature）、接觸響應近似誤差。
評估前的煙霧測試：5 個方法 × 6 個驗證種子（7000–7005）× 5 條件，只用來確認程式可執行與估計時間；
  當時看到 full 沒有超限、RL 回合力矩多為飽和，因此加入力矩飽和的描述項。

PYTHONPATH=. python3 scripts/f011a_report.py --rl full rotor s0.05 s0.2 s0.5   # 每組完成即存快取，可中斷續跑
PYTHONPATH=. python3 scripts/f011a_report.py --cells                          # 工作站
PYTHONPATH=. python3 scripts/f011a_report.py --bench                          # 受控試驗與近似誤差（< 1 分鐘）
PYTHONPATH=. python3 scripts/f011a_report.py --extra                          # 看到結果後加做：T111 失敗回合的原因
PYTHONPATH=.:scripts python3 scripts/f011a_report.py --analyse                # 併入 F010 JSON → data/<TAG>.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
CACHE = Path(os.environ.get("F011_CACHE", ROOT / "data" / "f011a_runs"))
TAG, F010 = "2026-12-29_F011a", "2026-12-28_F010"
PROCS = int(os.environ.get("F011_PROCS", "4"))
CHUNK = 25
FULL = {"rotor": 1.0, "finger_vmax": DT.V_FINGER}
COND = {"full": FULL, "rotor": {"rotor": 1.0}, "finger": {"finger_vmax": DT.V_FINGER}, "base": {},
        **{f"s{s}": {"rotor": s, "finger_vmax": DT.V_FINGER} for s in (0.05, 0.2, 0.5)}}
SENS = ("s0.05", "s0.2", "s0.5", "full")
GRASP = ("pick", "place", "randplace")
CELL_JOBS = ([(k, c, s) for k in ("t111", "t208a") for c in ("base", "finger", "rotor", "full") for s in range(1, 6)]
             + [("t305b", c, s) for c in ("base", "full") for s in range(1, 4)])


def rl_tasks(group: str) -> dict:
    return {t: [C.TRAD[t], *C.RL_MODELS[t]] for t in (C.TASKS if group == "full" else GRASP)}


def _rl_job(a):
    group, task, name, i = a
    out = CACHE / f"rl_{group}_{task}_{name}_{i}.json"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        kw = {k: v for k, v in COND[group].items() if task != "reach" or k != "finger_vmax"}  # reach 沒有夾爪
        env, pol = C.make(task, name, **kw)
        rows = [A.run_audit_episode(task, env, pol, s) for s in C.SEEDS[i:i + CHUNK]]
        if hasattr(pol, "close"):
            pol.close()
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.rename(out)
    return f"{group} {task} {name} {i}"


def _cell_job(a) -> str:
    kind, cond, seed = a
    out = CACHE / f"cell_{kind}_{cond}_{seed}.json"
    if out.exists():
        return out.stem
    kw, w = COND[cond], time.time()
    if kind == "t111":
        from sixaxis import sorting as SO

        c = SO.SortCell(SO.scatter(seed), SO.SortConfig(release_fix=False, **kw))  # F012 之前的行為（重現報告）
    elif kind == "t208a":
        from sixaxis.taskcell import CellConfig, TaskCell

        c = TaskCell(ccfg=CellConfig(policy="bt", seed=seed, T_m=15.0, contact_fix=False, **kw))
    else:
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=600.0, contact_fix=False, **kw), fcfg=FaultConfig(rate_h=20.0))
    m = A.CellSpeedMeter(c.s)
    try:
        r = c.run()
    finally:
        sp = m.detach()
        c.close()
    keep = {"t111": ("success", "n_correct", "n_parts", "cycle_s", "pick_fail", "n_reobserve", "errors"),
            "t208a": ("success", "n_correct", "n_items", "makespan", "errors", "skill_n", "n_cycles"),
            "t305b": ("output", "finished", "sorted", "n_cycles", "machine_util", "n_interventions", "availability",
                      "skill_fail", "pallet_err_xy_max")}[kind]
    row = {"kind": kind, "cond": cond, "seed": seed, "wall": time.time() - w, "speed": sp, **{k: r.get(k) for k in keep}}
    if kind == "t305b":
        row["alarms"] = [x.get("kind") for x in r.get("alarms", [])]
        row["alarm_t"] = [round(x["t"], 3) for x in r.get("alarms", [])]
    out.write_text(json.dumps(row, default=float))
    return out.stem


def pool(fn, jobs: list) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(PROCS) as p:
        for k, name in enumerate(p.imap_unordered(fn, jobs)):
            if k % 10 == 0 or k == len(jobs) - 1:
                print(f"{time.time() - t0:7.1f}s {k + 1}/{len(jobs)} {name}", flush=True)


def eval_rl(groups: list[str]) -> None:
    jobs = [(g, t, n, i) for g in groups for t, names in rl_tasks(g).items() for n in names for i in range(0, 200, CHUNK)]
    jobs.sort(key=lambda j: (groups.index(j[0]), j[2] != "planned"))  # 規劃器最慢，先排
    pool(_rl_job, jobs)


def load_rl(group: str) -> dict:
    return {t: {n: [r for i in range(0, 200, CHUNK) for r in json.loads((CACHE / f"rl_{group}_{t}_{n}_{i}.json").read_text())]
                for n in names} for t, names in rl_tasks(group).items()}


# ---------------------------------------------------------------- 受控試驗
BENCH_Y = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
BENCH_S = (None, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def _bench_close(a) -> dict:
    """偏心閉合：`GraspScene`（1 ms、不限指速，衝擊最大）。engine＝pb（近似＋換算）或 mj（原生 armature）。"""
    engine, s, y = a
    D = DT.rotor_inertia(s)
    if engine == "pb":
        import pybullet as pb

        from sixaxis.graspsim import GraspScene

        td = tempfile.TemporaryDirectory()
        c = GraspScene(urdf_path=Path(td.name) / "a.urdf", rotor=s)
        p, q = pb.getBasePositionAndOrientation(c.g.obj, physicsClientId=c.cid)
        pb.resetBasePositionAndOrientation(c.g.obj, [p[0], p[1] + y * 1e-3, p[2]], q, physicsClientId=c.cid)
        state = c.sim.get_state
    else:
        import mujoco

        from sixaxis.mjgrasp import MJGraspScene

        c = MJGraspScene(contact=engine.split(":")[1])
        if D is not None:
            c.m.dof_armature[c.dof] = D
            q0, v0 = c.d.qpos.copy(), c.d.qvel.copy()
            mujoco.mj_setConst(c.m, c.d)  # 由新的質量矩陣重算接觸正則化用的 invweight0
            c.d.qpos[:], c.d.qvel[:] = q0, v0
            mujoco.mj_forward(c.m, c.d)
        p, q = c.g.obj_pose()
        c.g.set_obj_pose([p[0], p[1] + y * 1e-3, p[2]], q)
        state = c.get_state
    c.g.open()
    c.wait(0.1)
    c.g.close(40.0)
    pk = np.zeros(6)
    for _ in range(300):
        c.step()
        pk = np.maximum(pk, np.degrees(np.abs(state()[1])))
    fc = [round(float(f), 2) for f in c.g.contact_forces()]
    c.close()
    return {"engine": engine, "scale": s, "y_mm": y, "peak": round(float(pk.max()), 2), "peak_joint": np.round(pk, 2).tolist(), "fc": fc}


def approx_error(n: int = 200) -> dict:
    """取物工作區內工具朝下的 n 個姿態：TCP 單位衝量的關節速度峰值與可動度，近似受控體／精確模型 的比值。"""
    import pybullet as pb

    from sixaxis.gripper import T_TCP
    from sixaxis.rlpick import OBJ_HIGH, OBJ_LOW, PickEnv, tcp_pose

    env, rng, rows = PickEnv(), np.random.default_rng(0), {}
    for _ in range(n):
        q = env.robot.ik(tcp_pose([*rng.uniform(OBJ_LOW, OBJ_HIGH), rng.uniform(0.12, 0.30)]), env.q_home)[0].copy()
        q[5] += rng.uniform(-1.5, 1.5)
        M = np.array(pb.calculateMassMatrix(env.body, [*map(float, q), 0.0, 0.0], physicsClientId=env.cid))[:6, :6]
        J = env.robot.jacobian(q)
        Jv = J[:3] + np.cross(J[3:].T, env.robot.fk(q)[:3, :3] @ T_TCP[:3, 3]).T
        for s in SENS:
            e = DT.contact_error(M, q, Jv, COND[s]["rotor"])
            for ax in range(3):
                rows.setdefault(s, {}).setdefault("xyz"[ax], []).append(
                    [e["peak_plant"][ax] / e["peak_exact"][ax], e["mobility_plant"][ax] / e["mobility_exact"][ax],
                     e["peak_none"][ax], e["peak_exact"][ax], e["mobility_none"][ax] / e["mobility_exact"][ax]])
    env.close()
    keys = ("peak_ratio", "mobility_ratio", "peak_none", "peak_exact", "mobility_none_over_exact")
    return {s: {ax: {k: np.percentile(np.array(v)[:, i], [5, 50, 95]).tolist() for i, k in enumerate(keys)} for ax, v in by.items()}
            for s, by in rows.items()}


def _stop_job(a) -> dict:
    """看到班次結果後加做：F002 預觸停止（設定點＝前方 q̇/ω_n、零速度）的力矩需求，以及夾限在額定時的停止行程。

    TCP 以等速 v 鉛直下降，在離起點 130 mm 處下達停止；clip＝把馬達力矩夾限在 τ_max（工作站控制器目前沒有夾限）。"""
    v, rotor, clip = a
    from sixaxis.graspsim import PED_X, WN, GraspScene, tool_pose

    with tempfile.TemporaryDirectory() as td:
        s = GraspScene(urdf_path=Path(td) / "a.urdf", rotor=rotor)
        tm, need, arm = s.r.tau_max, [], s._arm_torque

        def torque():
            t = arm()
            need.append(np.abs(t) / tm)
            return np.clip(t, -tm, tm) if clip else t

        s._arm_torque = torque
        z = z0 = 0.36
        q, qd0, vz = s.r.ik(tool_pose([PED_X, 0.12, z]), s.q_grasp)[0], np.zeros(6), 0.0
        s.sim.set_state(q)
        s._hold(q)
        s.wait(0.05)
        while z > z0 - 0.13:
            vz = min(v, vz + 3.0 * s.dt)
            z -= vz * s.dt
            q1 = s.r.ik(tool_pose([PED_X, 0.12, z]), q)[0]
            qd = (q1 - q) / s.dt
            s._hold(q1, qd, (qd - qd0) / s.dt)
            q, qd0 = q1, qd
            s.step()
        n0, z1 = len(need), s.g.tcp_pos()[2]
        qa, qda = s.sim.get_state()
        s._hold(qa + qda / WN)
        zs = []
        for _ in range(150):
            s.step()
            zs.append(s.g.tcp_pos()[2])
        r = np.array(need[n0:])
        s.close()
    return {"v": v, "rotor": rotor, "clip": clip, "travel_mm": round(1e3 * float(z1 - min(zs)), 3), "pred_mm": 1e3 * v / WN,
            "need": round(float(r.max()), 3), "joint": int(np.unravel_index(r.argmax(), r.shape)[1]) + 1,
            "over_ms": round(1e3 * s.dt * int((r.max(axis=1) > 1.0).sum()), 1)}


def bench() -> dict:
    jobs = [(e, s, y) for e in ("pb", "mj:pyr", "mj:ell") for s in BENCH_S for y in BENCH_Y]
    with get_context("spawn").Pool(PROCS) as p:
        rows = p.map(_bench_close, jobs, chunksize=4)
        stop = p.map(_stop_job, [(v, r, c) for v in (0.25, 0.5, 0.75) for r in (None, 1.0) for c in (False, True)])
    v = np.concatenate([[s] for s in (0.02, 0.05, 0.1, 0.2)])
    rl = [{"scale": s, "v_max": vm, "y_mm": y, "peak": A.close_bench(y, vm, rotor=s)[0]["peak"]}
          for s in (None, *v.tolist(), 1.0) for vm in (None, DT.V_FINGER) for y in (2.0, 5.0, 8.0)]
    return {"close": rows, "rl_env_close": rl, "approx": approx_error(), "stop": stop}


def _f003_job(fix: bool) -> dict:
    """看到結果後加做：T111「只加轉子」seed 5 失敗的原因——`SortCell` 沒有 F003 鬆爪接觸修正；套用後同一情境重跑。"""
    from sixaxis import scene as S
    from sixaxis import sorting as SO
    from sixaxis.contactfix import ReleaseFix

    c = SO.SortCell(SO.scatter(5), SO.SortConfig(rotor=1.0, release_fix=False))
    rf = ReleaseFix(S.GROUPS["arm"], S.MASKS["arm"], clock=lambda: c.s.t)
    if fix:
        c.s.g.release_fix = rf
    r = c.run()
    c.close()
    return {"fix": fix, "success": r["success"], "n_correct": r["n_correct"],
            "lost": [(f["cls"], f["where"]) for f in r["final"] if not f["correct"]],
            "purges": [{k: p[k] for k in ("t", "n_stale", "max_angle_deg")} for p in rf.log]}


def main() -> None:
    if "--rl" in sys.argv:
        eval_rl([a for a in sys.argv[sys.argv.index("--rl") + 1:] if a in COND])
    if "--cells" in sys.argv:
        pool(_cell_job, sorted(CELL_JOBS, key=lambda j: j[0] != "t305b"))
    if "--bench" in sys.argv:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "bench.json").write_text(json.dumps(bench()))
    if "--extra" in sys.argv:
        with get_context("spawn").Pool(2) as p:
            (CACHE / "f003.json").write_text(json.dumps(p.map(_f003_job, [False, True]), default=float))
    if "--analyse" in sys.argv:
        from f011a_analyse import analyse, show

        M, old = analyse(), DATA / f"{TAG}.json"
        if old.exists():  # 保留圖、動畫與測試紀錄
            M |= {k: v for k, v in json.loads(old.read_text()).items() if k in ("anim", "figures", "pytest")}
        old.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
        show(M)


if __name__ == "__main__":
    main()
