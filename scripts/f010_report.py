"""F010 稽核：RL 回合的關節速度超限（T207 的 200 情境，種子 1000–1199）。

設計（評估前提交，看到結果後不修改；另外加做的分析在報告中標明）
------------------------------------------------------------------
對象：T207a 的 5 任務 × 19 方法（傳統基準 5、RL 最終模型 14），同一批情境、同一個 `run_compare_episode`；
      次要對象：T602 的 2× 預算點快照 last@2B（place／randplace 各 3 種子；問題最早在 T602 的策略上看到）。
量測：`sixaxis.speedaudit.SpeedMeter`，逐 2 ms 子步；上限 q̇_max = 180 deg/s（每軸）。
管線檢查：所有 T207a 方法的逐回合成敗、週期、能耗、力矩使用率、精度須與 T207a JSON 完全相同（證明量測只讀）。
主要判定：整回合任一子步任一關節超過上限 → 該回合視為失敗（實機的關節速度安全功能會停止機器人）。傳統與 RL 同樣套用。
T207 結論是否改變——下列任一項翻轉即為「改變」：
  J1 成功率排序：各任務每個 RL 模型對傳統的 McNemar 檢定，方向與是否顯著（p < 0.05）是否與原判定相同。
  J2 「簡單自由空間動作 RL 可用」：reach 的 4 個模型嚴格成功率與規劃器的配對差，區間下界 ≥ −0.05 為維持。
  J3 「RL 成功時週期較短」：兩方法皆嚴格成功的情境，週期配對差 < 0 且 t 檢定與 Wilcoxon 皆 p < 0.05 為維持
     （只看原判定下兩者皆成功 ≥ 20 個情境的模型；嚴格判定後 n < 20 記為「無法判定」）。
  J4 「把失敗時間計入後，reach／pick／place／randplace 的最佳 RL 有效產能高於傳統」（T207c §5.3，同一公式）是否維持。
敏感度（只描述）：只算首次成功以前；門檻 1.05–2.0 倍；連續超過 4／10／20 ms 才算；物理步長減半（1 ms）。
機制檢驗（煙霧測試 5 模型 × 6 個驗證種子後、評估 200 情境前寫下）：煙霧測試中多數 RL 回合在夾爪閉合瞬間超限。
  假說：手指馬達沒有速度上限（實際約 4 m/s，T601b1），RL 在物件偏心時閉合 → 單側撞擊使腕部關節瞬間加速。
  反事實：同策略、同 200 情境，只把手指速度限制在 URDF 標稱 0.15 m/s（`limit_finger_speed`；策略不重新訓練）。
  判定：pick／place／randplace 的 RL 模型合併，超限回合比例相對降低 ≥ 50 % → 假說成立（主因是夾爪模型）；
  反事實條件下另算嚴格成功率，J1／J4 以同樣方式重算一次（標明為反事實，不取代主要判定）。

PYTHONPATH=. python3 scripts/f010_report.py --eval      # 4 行程，約 20 分鐘；寫 data/<TAG>.json
PYTHONPATH=. python3 scripts/f010_report.py --repro     # 與 T207a 不同的回合：掛／不掛量測器各跑一次
PYTHONPATH=. python3 scripts/f010_report.py --explore   # 看到結果後加做：腕部慣量 × 手指限速（約 6 分鐘）
PYTHONPATH=. python3 scripts/f010_report.py --bench     # 受控試驗台：偏心量 × 手指速度（約 10 秒），併入 JSON
PYTHONPATH=. python3 scripts/f010_report.py --analyse   # 由逐回合資料重算彙總與判定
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

from sixaxis import compare as C  # noqa: E402
from sixaxis import cost  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-28_F010"
T207A = "2026-12-02_T207a"
CHUNK = 25
T602 = {"place": [f"t602:place_s{s}" for s in range(3)], "randplace": [f"t602:rand_s{s}" for s in range(3)]}
FINE = {"pick": ["scripted", "sac_pick_s0"], "place": ["scripted", "sac_place_demo_s1"],
        "randplace": ["scripted", "sac_rand_demo_s2"]}  # 步長減半的檢查對象（各任務的傳統基準與最佳 RL）
SLOW = {t: [*([C.TRAD[t]] if t != "obstplace" else []), *C.RL_MODELS[t]] for t in C.TASKS if t != "reach"}  # 反事實
DROP = ("ms_mean", "ms_max", "compute_s", "wall_s", "tau_max", "E_joint_ep", "E_joint_cycle", "E_ep_t206a", "clear_min_mm")
REPRO = ("success", "collision", "t_cycle", "acc_mm", "tau_max", "E_ep", "E_cycle", "steps")


def make(task: str, name: str, **kw):
    if not name.startswith("t602:"):
        return C.make(task, name, **kw)
    from sixaxis import budget as B
    from sixaxis.rltrain import SB3Policy

    env = B.make_env(task, {**B.TEST_ENV[task], **kw})
    return env, SB3Policy(B.load_actor(B.snapshot_path(B.T602_DIR, name[5:], 2, "last"), task, env))


def _job(a):
    group, task, name, seeds, kw = a
    import torch

    torch.set_num_threads(1)
    env, pol = make(task, name, **kw)
    if group in ("slow", "both"):
        A.limit_finger_speed(env)
    if group in ("inertia", "both"):
        A.add_wrist_inertia(env)
    out = [A.run_audit_episode(task, env, pol, s) for s in seeds]
    if hasattr(pol, "close"):
        pol.close()
    env.close()
    return group, task, name, out


def run_jobs(jobs: list) -> dict:
    t0 = time.time()
    res: dict = {}
    with get_context("spawn").Pool(4) as pool:
        for i, (g, task, name, out) in enumerate(pool.imap_unordered(_job, jobs)):
            res.setdefault(g, {}).setdefault(task, {}).setdefault(name, []).extend(out)
            if i % 20 == 0:
                print(f"{time.time() - t0:7.1f}s {i + 1}/{len(jobs)} {g} {task} {name}", flush=True)
    for g in res.values():
        for t in g.values():
            for v in t.values():
                v.sort(key=lambda r: r["seed"])
    return res


def slim(res: dict) -> dict:
    """縮小 JSON：去掉與本報告無關的欄位（牆鐘、關節分項能耗），每回合只留前 3 個（反事實等組別 1 個）事件與第一次閉合，數值取 6 位有效數字。"""
    for g, by in res.items():
        keep = 3 if g in ("t207", "t602") else 1
        for t in by.values():
            for v in t.values():
                for r in v:
                    for k in DROP:
                        r.pop(k, None)
                    for k, x in r.items():
                        if isinstance(x, float):
                            r[k] = float(f"{x:.6g}")
                    sp = r["speed"]
                    sp["closes"] = sp["closes"][:1]
                    sp["events"] = [{k: x for k, x in e.items() if k not in ("joint_peak", "mask_now")} for e in sp["events"][:keep]]
    return res


def evaluate() -> dict:
    t0 = time.time()
    jobs = []
    for task in C.TASKS:
        for name in (C.TRAD[task], *C.RL_MODELS[task]):
            jobs += [("t207", task, name, C.SEEDS[i:i + CHUNK], {}) for i in range(0, 200, CHUNK)]
    for task, names in T602.items():
        jobs += [("t602", task, n, C.SEEDS[i:i + CHUNK], {}) for n in names for i in range(0, 200, CHUNK)]
    for task, names in SLOW.items():
        jobs += [("slow", task, n, C.SEEDS[i:i + CHUNK], {}) for n in names for i in range(0, 200, CHUNK)]
    for task, names in FINE.items():
        jobs += [("fine", task, n, C.SEEDS[i:i + CHUNK], {"sim_hz": 1000.0}) for n in names for i in range(0, 200, CHUNK)]
    jobs.sort(key=lambda j: j[2] != "planned")  # 規劃器最慢，先排
    res = run_jobs(jobs)
    import torch

    M = {"tag": TAG, "numpy": np.__version__, "torch": torch.__version__, "limit_deg_s": 180.0,
         "eval_wall_s": time.time() - t0, "repro": repro(res["t207"])}
    M["results"] = slim(res)
    return M


EXPLORE = {t: [C.TRAD[t], *C.RL_MODELS[t]] for t in ("pick", "place", "randplace")}


def explore() -> dict:
    """看到主要結果後加做的 2×2 分解：腕部慣量（連桿 6 加薄圓盤 0.1 kg·m²）× 手指限速。"inertia" 只加慣量、"both" 兩者。"""
    return slim(run_jobs([(g, t, n, C.SEEDS[i:i + CHUNK], {}) for g in ("inertia", "both") for t, names in EXPLORE.items()
                          for n in names for i in range(0, 200, CHUNK)]))


def _repro_job(a) -> dict:
    """同一情境在全新環境各跑一次：不掛量測器、掛量測器。"""
    task, name, seed = a
    import torch

    torch.set_num_threads(1)
    out = []
    for f in (C.run_compare_episode, A.run_audit_episode):
        env, pol = make(task, name)
        out.append(f(task, env, pol, seed))
        if hasattr(pol, "close"):
            pol.close()
        env.close()
    a, b = out
    return {"task": task, "name": name, "seed": seed, "meter_identical": all(a[k] == b[k] for k in REPRO),
            "row": {k: a[k] for k in REPRO}}


def repro_check(M: dict) -> list[dict]:
    """與 T207a 不同的回合：差異是否由量測器造成，以及差異大小。"""
    old = json.loads((DATA / f"{T207A}.json").read_text())["results"]
    keep = [k for k in REPRO if k not in DROP]

    def same(a, b):  # JSON 內為 6 位有效數字
        return all(a[k] == b[k] or (isinstance(b[k], float) and a[k] is not None and float(f"{a[k]:.6g}") == b[k]) for k in keep)

    jobs = [(t, n, b["seed"]) for t, by in M["results"]["t207"].items() for n, v in by.items()
            for a, b in zip(old[t][n], v, strict=True) if not same(a, b)]
    with get_context("spawn").Pool(4) as pool:
        out = pool.map(_repro_job, jobs, chunksize=1)
    for r in out:
        a = old[r["task"]][r["name"]][r["seed"] - C.SEEDS[0]]
        b = M["results"]["t207"][r["task"]][r["name"]][r["seed"] - C.SEEDS[0]]
        r["same_as_audit"] = same(r["row"], b)
        r["success"] = [a["success"], b["success"]]
        r["rel_E"] = abs(a["E_ep"] - b["E_ep"]) / a["E_ep"]
        r.pop("row")
    return out


def repro(res: dict) -> dict:
    """與 T207a JSON 逐回合比對（量測只讀的證明）。"""
    old = json.loads((DATA / f"{T207A}.json").read_text())["results"]
    out = {}
    for task, by in res.items():
        for name, rows in by.items():
            same = [all(a[k] == b[k] for k in REPRO) for a, b in zip(old[task][name], rows, strict=True)]
            succ = [a["success"] == b["success"] for a, b in zip(old[task][name], rows, strict=True)]
            out[f"{task}/{name}"] = {"n": len(same), "identical": int(sum(same)), "same_success": int(sum(succ))}
    return out


# ---------------------------------------------------------------- 彙總與判定
def sensitivity(rows: list[dict]) -> dict:
    n = len(rows)

    def k(**kw):
        return A.rate(sum(r["success"] for r in A.strict(rows, **kw)), n)["rate"]

    return {"cycle": k(scope="cycle"), "alpha": {str(a): k(alpha=a) for a in A.ALPHAS},
            "min_ms": {str(m): k(min_ms=m) for m in (4.0, 10.0, 20.0)},
            "over_alpha": {str(a): float(np.mean([r["speed"]["longest_ms"][str(a)] > 0 for r in rows])) for a in A.ALPHAS}}


def paired_and_rate(R: dict, g: str) -> tuple[dict, dict]:
    """組別 g 內：各 RL 方法對同組傳統基準的配對比較，與 T207c 的有效產能（原判定／嚴格判定）。"""
    P, T = {}, {}
    for t in C.TASKS:
        rows = dict(R[g].get(t, {}))
        if g == "t207":
            rows |= R["t602"].get(t, {})
        if C.TRAD[t] not in rows:
            continue
        tr = rows[C.TRAD[t]]
        P[t] = {n: {s: A.compare_strict(tr, v, s) for s in ("episode", "cycle")}
                for n, v in rows.items() if n != C.TRAD[t]}
        T[t] = {n: {"orig": cost.effective_throughput(v), "strict": cost.effective_throughput(A.strict(v))}
                for n, v in rows.items()}
    return P, T


def analyse(M: dict) -> dict:
    R = M["results"]
    M["summary"] = {g: {t: {n: A.summarize_speed(v) for n, v in by.items()} for t, by in R[g].items()} for g in R}
    M["sensitivity"] = {g: {t: {n: sensitivity(v) for n, v in by.items()} for t, by in R[g].items()} for g in R}
    M["paired"], M["throughput"], M["judge"] = {}, {}, {}
    for g in ("t207", "slow", "inertia", "both"):
        M["paired"][g], M["throughput"][g] = paired_and_rate(R, g)
        M["judge"][g] = judge(M, g)
    M["mechanism"] = mechanism(R)
    M["j4_sensitivity"] = j4_sensitivity(R)
    return M


CRITERIA = {"any": {}, "4": {"min_ms": 4.0}, "10": {"min_ms": 10.0}, "20": {"min_ms": 20.0}}


def j4_sensitivity(R: dict) -> dict:
    """J4 對持續時間門檻的敏感度：最佳 RL／傳統 的有效產能比（連續超限 > min_ms 才算失敗）。"""
    out: dict = {}
    for t in ("pick", "place", "randplace"):
        by = R["t207"][t]
        T = {k: {n: cost.effective_throughput(A.strict(v, **kw)) for n, v in by.items()} for k, kw in CRITERIA.items()}
        out[t] = {k: max(x[n] for n in C.RL_MODELS[t]) / x[C.TRAD[t]] for k, x in T.items()}
    return out


def judge(M: dict, g: str) -> dict:
    """事先訂定的 J1–J4（只用 T207a 的模型）。原判定一律取標稱條件（T207），嚴格判定取組別 g。"""
    P0, P1, T0, T1 = M["paired"]["t207"], M["paired"][g], M["throughput"]["t207"], M["throughput"][g]
    J: dict = {"J1": {}, "J2": {}, "J3": {}, "J4": {}}

    def sig(c):
        m = c["mcnemar"]
        return 0 if m["p"] >= 0.05 else int(np.sign(m["n01"] - m["n10"]))

    for t in P1:
        for n in C.RL_MODELS[t]:
            a, b = P0[t][n]["episode"]["orig"], P1[t][n]["episode"]["strict"]
            J["J1"][f"{t}/{n}"] = {"orig": sig(a), "strict": sig(b), "hold": sig(a) == sig(b)}
            if t == "reach":
                J["J2"][n] = {k: b[k] for k in ("diff", "lo", "hi")} | {"hold": b["lo"] >= -0.05}
            if a["n_both"] >= 20:
                c = b["t_cycle"]
                ok = bool(c["diff_mean"] < 0 and max(c["p_t"], c["p_wilcoxon"]) < 0.05) if b["n_both"] >= 20 else None
                J["J3"][f"{t}/{n}"] = {"n": b["n_both"], "diff": c["diff_mean"], "ratio": c["ratio_of_means"],
                                       "ratio_orig": a["t_cycle"]["ratio_of_means"], "hold": ok}
        if t != "obstplace":
            x = {}
            for k, T in (("orig", T0[t]), ("strict", T1[t])):
                best = max(C.RL_MODELS[t], key=lambda n: T[n][k])
                x[k] = (best, T[best][k] / T[C.TRAD[t]][k])
            J["J4"][t] = {"best_orig": x["orig"][0], "best_strict": x["strict"][0], "ratio_orig": x["orig"][1],
                          "ratio_strict": x["strict"][1], "hold": (x["orig"][1] > 1) == (x["strict"][1] > 1)}
    J["hold"] = {k: all(v["hold"] is not False for v in J[k].values()) for k in ("J1", "J2", "J3", "J4")}
    J["undecided"] = [f"{k}:{n}" for k in ("J1", "J2", "J3", "J4") for n, v in J[k].items() if v["hold"] is None]
    J["changed"] = not all(J["hold"].values())
    return J


def mechanism(R: dict) -> dict:
    """反事實（手指 ≤ 0.15 m/s）：pick／place／randplace 的 RL 模型合併，超限回合比例的相對變化。"""
    keys = [(t, n) for t in ("pick", "place", "randplace") for n in C.RL_MODELS[t]]
    gs = [g for g in ("t207", "slow", "inertia", "both") if g in R]
    rows = {g: [r for t, n in keys for r in R[g][t][n]] for g in gs}
    out = {}
    for g, v in rows.items():
        first = [r["speed"]["events"][0]["joint"] for r in v if r["speed"]["over"]]
        out[g] = {"over": A.rate(len(first), len(v)), "success": A.rate(sum(r["success"] for r in v), len(v)),
                  "strict": A.rate(sum(r["success"] for r in A.strict(v)), len(v)),
                  "first_joint": {str(j): first.count(j) for j in range(1, 7)}, "peak_median": float(np.median([r["speed"]["peak"] for r in v]))}
    red = {g: 1.0 - out[g]["over"]["rate"] / out["t207"]["over"]["rate"] for g in gs[1:]}
    return {"n_models": len(keys), "groups": out, "reduction": red, "hold": bool(red["slow"] >= 0.5)}


BENCH_Y = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)  # 偏心量 [mm]（開口餘隙單側 15 mm）
BENCH_V = (None, 1.0, 0.75, 0.5, 0.3, 0.15, 0.05)  # 手指速度上限 [m/s]；None＝原模型


def bench() -> dict:
    """受控試驗台與剛體衝量預測（手臂靜止、方塊 0.2 kg、夾持力 40 N）。"""
    from sixaxis.gripper import FINGER_MASS
    from sixaxis.rlpick import PickEnv, tcp_pose

    rows = []
    for v in BENCH_V:
        for y in BENCH_Y:
            s, fc = A.close_bench(y, v)
            rows.append({"v_max": v, "y_mm": y, "peak": s["peak"], "peak_joint": s["peak_joint"], "over": s["over"],
                         "v_finger": s["closes"][0]["v"], "ms": s["longest_ms"]["1.0"], "fc": [round(f, 2) for f in fc]})
    env = PickEnv(q0_noise=0.0)
    q = env.robot.ik(tcp_pose([0.45, 0.0, env.z_obj0]), env.q_home)[0]
    h = A.impulse_response(env, q)
    env.close()
    v = max(r["v_finger"] for r in rows)
    return {"rows": rows, "unit_impulse_deg_s": h.tolist(), "finger_mass": FINGER_MASS, "v_finger": v,
            "impulse_Ns": 2 * FINGER_MASS * v, "predicted_peak": float(2 * FINGER_MASS * v * np.abs(h).max())}


def bench_cell() -> list[dict]:
    """同樣的偏心閉合，改用工作站共用的 `GraspScene`（T005–T305 的夾爪、1 ms 計算力矩控制器）：問題不限於 RL 環境。"""
    from types import SimpleNamespace

    import pybullet as pb

    from sixaxis.graspsim import GraspScene

    out = []
    for v in (None, A.V_FINGER):
        for y in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            s = GraspScene()
            if v is not None:
                A.limit_finger_speed(SimpleNamespace(g=s.g), v)
            p, q = pb.getBasePositionAndOrientation(s.g.obj, physicsClientId=s.cid)
            pb.resetBasePositionAndOrientation(s.g.obj, [p[0], p[1] + y * 1e-3, p[2]], q, physicsClientId=s.cid)
            s.g.open()
            s.wait(0.1)
            s.g.close(40.0)
            pk = 0.0
            for _ in range(int(round(0.3 / s.dt))):
                s.step()
                pk = max(pk, float(np.degrees(np.abs(s.sim.get_state()[1]).max())))
            out.append({"v_max": v, "y_mm": y, "peak": round(pk, 1), "fc": [round(f, 2) for f in s.g.contact_forces()]})
            s.close()
    return out


def show(M: dict) -> None:
    print("repro", {k: v["identical"] for k, v in M["repro"].items()})
    for g in M["summary"]:
        for t, by in M["summary"][g].items():
            for n, s in by.items():
                print(f"{g:5s} {t:10s} {n:20s} succ {s['success']['rate']:.3f} strict {s['strict']['rate']:.3f} cyc {s['strict_cycle']['rate']:.3f} "
                      f"over {s['over']['k']:3d} peak {s['peak_median']:.0f}/{s['peak_p95']:.0f}/{s['peak_max']:.0f} ref {s['ref_peak_max']:.0f} "
                      f"first {s['first']}")
    print(json.dumps(M["mechanism"]))
    for g, J in M["judge"].items():
        print(g, json.dumps({k: J[k] for k in ("hold", "undecided", "changed")}))


def main() -> None:
    p = DATA / f"{TAG}.json"
    if "--eval" in sys.argv:
        M = evaluate()
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    else:
        M = json.loads(p.read_text())
    if "--repro" in sys.argv:
        M["repro_check"] = repro_check(M)
        print(json.dumps(M["repro_check"]))
    if "--explore" in sys.argv:
        M["results"].update(explore())
    if "--bench" in sys.argv:
        M["bench"], M["bench_cell"] = bench(), bench_cell()
    slim(M["results"])
    analyse(M)
    M.setdefault("pytest", "")
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    show(M)


if __name__ == "__main__":
    main()
