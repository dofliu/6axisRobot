"""F011a 彙總與判定：快取（f011a_report.py 的 --rl／--cells／--bench）＋F010／T207a JSON → 報告 JSON。

判準 K1–K4 與條件的定義見 f011a_report.py 檔頭（正式評估前提交）。J1–J4 直接呼叫 F010 的 `judge`，定義不變。
"""

from __future__ import annotations

import json

import f010_report as F10
import f011a_report as F
import numpy as np

from sixaxis import compare as C
from sixaxis import drivetrain as DT
from sixaxis import speedaudit as A
from sixaxis.stats import paired_diff_ci

NEW = ("full", "rotor", "s0.05", "s0.2", "s0.5")
POOL = [(t, n) for t in F.GRASP for n in C.RL_MODELS[t]]  # K1 的 7 個 RL 模型


def slim(res: dict) -> dict:
    """同 F010 的精簡，但保留整回合力矩使用率（飽和分析用）。"""
    for t in res.values():
        for v in t.values():
            for r in v:
                r["speed"]["tau_max"] = float(f"{r['tau_max']:.6g}")
    return F10.slim({"x": res})["x"]


def paired_change(a: list[dict], b: list[dict]) -> dict:
    """同方法、同情境：原模型 a → 新條件 b 的成敗差，以及兩者皆成功情境的週期比。"""
    m = C.mcnemar_exact([r["success"] for r in a], [r["success"] for r in b])
    both = [(x["t_cycle"], y["t_cycle"]) for x, y in zip(a, b, strict=True) if x["success"] and y["success"]]
    return {"mcnemar": m, **paired_diff_ci(m["n10"], m["n01"], len(a)), "n_both": len(both),
            "t_ratio": float(np.mean([y for _, y in both]) / np.mean([x for x, _ in both])) if both else None}


def pooled(rows: list[dict]) -> dict:
    first = [r["speed"]["events"][0]["joint"] for r in rows if r["speed"]["over"]]
    out = {"n": len(rows), "over": A.rate(len(first), len(rows)), "success": A.rate(sum(r["success"] for r in rows), len(rows)),
           "strict": A.rate(sum(r["success"] for r in A.strict(rows)), len(rows)),
           "first_joint": {str(j): first.count(j) for j in range(1, 7)},
           "peak": np.percentile([r["speed"]["peak"] for r in rows], [50, 95, 100]).tolist()}
    if "sat_steps" in rows[0]["speed"]:
        out["sat_ep"] = A.rate(sum(r["speed"]["sat_steps"] > 0 for r in rows), len(rows))
        out["sat_step_frac"] = sum(r["speed"]["sat_steps"] for r in rows) / sum(r["steps"] for r in rows)
    return out


def saturation(base207a: dict, R: dict) -> dict:
    """整回合力矩使用率：飽和（≥ 1）的回合比例與中位數；原模型取 T207a JSON（F010 JSON 沒有存這一欄）。"""
    out: dict = {}
    for t, by in base207a.items():
        for n, v in by.items():
            x = {"base": [r["tau_max"] for r in v]}
            x |= {g: [r["speed"]["tau_max"] for r in R[g][t][n]] for g in NEW if n in R[g].get(t, {})}
            out[f"{t}/{n}"] = {g: {"median": float(np.median(y)), "sat": int(np.sum(np.array(y) >= 1.0 - 1e-6))} for g, y in x.items()}
    return out


def saturation_limits() -> dict:
    """計算力矩內環 τ ≈ (M_jj + D_j)(ω_n² e + 2ω_n ė)（忽略重力與耦合）達到 τ_max 的位置誤差與速度指令階躍。"""
    import pybullet as pb

    from sixaxis.rlpick import PickEnv

    env = PickEnv()
    M = np.diag(np.array(pb.calculateMassMatrix(env.body, [*env.q_home.tolist(), 0.0, 0.0], physicsClientId=env.cid)))[:6]
    wn, tm = float(np.sqrt(env.kp)), env.robot.tau_max
    out = {"M_jj": M.tolist(), "wn": wn, "e_max": env.e_max, "omega_max": env.omega_max}
    for g, D in (("base", np.zeros(6)), ("full", DT.ROTOR_UR5)):
        out[g] = {"e_sat": (tm / ((M + D) * wn**2)).tolist(), "du_sat": (tm / ((M + D) * 2 * wn)).tolist()}
    env.close()
    return out


def residual(rows: list[dict]) -> dict:
    """新條件下仍超限的回合：第一個事件的原因、力矩是否飽和、是否為參考速度造成。"""
    ov = [r for r in rows if r["speed"]["over"]]
    f = [r["speed"]["events"][0] for r in ov]
    return {**A.count_first(f), "ms_median": float(np.median([e["ms"] for e in f])) if f else None,
            "in_success": sum(r["success"] for r in ov)}


# ---------------------------------------------------------------- 工作站
def cells() -> dict:
    rows = [json.loads((F.CACHE / f"cell_{k}_{c}_{s}.json").read_text()) for k, c, s in F.CELL_JOBS]
    S: dict = {}
    for r in rows:
        x = S.setdefault(r["kind"], {}).setdefault(r["cond"], {"seeds": [], "peak": [], "events": [], "tau": [], "v_finger": 0.0,
                                                               "ok": [], "time": [], "tau_over_ms": 0.0, "n_close": 0, "sim_s": 0.0})
        sp = r["speed"]
        x["seeds"].append(r["seed"])
        x["peak"].append(sp["peak"])
        x["events"] += [{**e, "seed": r["seed"]} for e in sp["events"]]
        x.setdefault("tau_events", []).extend({**e, "seed": r["seed"]} for e in sp.get("tau_events", []))
        x["tau"].append(sp["tau_max"])
        x["v_finger"] = max(x["v_finger"], sp["v_finger"])
        x["tau_over_ms"] += sp["tau_over_ms"]
        x["n_close"] += sp["n_close"]
        x["sim_s"] += sp["sim_s"]
        # 「完成」：T111／T208a 為回合成功；班次沒有成敗，記產出件數
        x["ok"].append(r["output"] if r["kind"] == "t305b" else bool(r["success"]))
        x["time"].append(r.get("cycle_s") or r.get("makespan") or r.get("output"))
        x.setdefault("n_event_runs", 0)
        x["n_event_runs"] += int(sp["n_events"] > 0)
    K = {}
    for kind, by in S.items():
        b, f = by["base"], by["full"]
        if kind == "t305b":
            same = None
        else:
            same = b["ok"] == f["ok"]
        change = float(np.mean(f["time"]) / np.mean(b["time"]) - 1.0)
        K[kind] = {"a_base_over": bool(b["events"]), "same_outcome": same, "time_change": change,
                   "tau_over": bool(max(f["tau"]) > 1.0),
                   "b_affected": bool(same is False or abs(change) > 0.05 or max(f["tau"]) > 1.0)}
    return {"rows": rows, "summary": S, "K3": K}


def analyse() -> dict:
    base = json.loads((F.DATA / f"{F.F010}.json").read_text())
    t207a = json.loads((F.DATA / "2026-12-02_T207a.json").read_text())["results"]
    R = {"t207": base["results"]["t207"], "t602": {}, "slow": base["results"]["slow"]}
    new = {g: slim(F.load_rl(g)) for g in NEW}
    R |= new
    import torch

    M: dict = {"tag": F.TAG, "numpy": np.__version__, "torch": torch.__version__,
               "rotor_ur5": DT.ROTOR_UR5.tolist(), "rotor_ur5e": DT.ROTOR_UR5E.tolist()}
    M["summary"] = {g: {t: {n: A.summarize_speed(v) for n, v in by.items()} for t, by in R[g].items()} for g in ("t207", *NEW)}
    J = {"paired": {}, "throughput": {}}
    for g in ("t207", "slow", *NEW):
        J["paired"][g], J["throughput"][g] = F10.paired_and_rate(R, g)
    M["judge"] = {g: F10.judge(J, g) for g in ("t207", "slow", *NEW)}
    M["paired"] = {g: J["paired"][g] for g in ("full",)}
    # 只看原判定（不計超限）時，新模型上的有效產能比：與嚴格判定相同表示結論不再受速度上限影響
    M["ratio_orig_rule"] = {g: {t: max(T[n]["orig"] for n in C.RL_MODELS[t]) / T[C.TRAD[t]]["orig"]
                                for t, T in J["throughput"][g].items() if t != "obstplace"} for g in ("t207", "slow", *NEW)}
    M["pooled"] = {g: pooled([r for t, n in POOL for r in R[g][t][n]]) for g in ("t207", "slow", *NEW)}
    M["pooled_trad"] = {g: pooled([r for t in F.GRASP for r in R[g][t][C.TRAD[t]]]) for g in ("t207", "slow", *NEW)}
    M["change"] = {g: {f"{t}/{n}": paired_change(R["t207"][t][n], v) for t, by in R[g].items() for n, v in by.items()}
                   for g in ("slow", *NEW)}
    M["saturation"] = saturation(t207a, R)
    M["sat_limits"] = saturation_limits()
    M["residual"] = {g: {**residual([r for t, n in POOL for r in R[g][t][n]]), "by_model": {f"{t}/{n}": sum(r["speed"]["over"] for r in R[g][t][n]) for t, n in POOL}}
                     for g in NEW}
    M["cells"] = cells()
    M["bench"] = json.loads((F.CACHE / "bench.json").read_text())
    M["f003_check"] = json.loads((F.CACHE / "f003.json").read_text())
    k1 = M["pooled"]["full"]["over"]["rate"]
    trad = {f"{t}/{C.TRAD[t]}": M["change"]["full"][f"{t}/{C.TRAD[t]}"] for t in C.TASKS}
    hold = {"K1": bool(k1 <= 0.10), "trad": bool(all(v["lo"] >= -0.05 for v in trad.values()))}

    def verdicts(g):
        J = M["judge"][g]
        j3 = {k: v["hold"] for k, v in J["J3"].items() if k.split("/")[0] in F.GRASP}
        return {"J1": all(v["hold"] for k, v in J["J1"].items() if k.split("/")[0] in F.GRASP), "J3": j3,
                "J4": {t: J["J4"][t]["hold"] for t in F.GRASP}}

    M["K"] = {"K1": {"rate": k1, "hold": hold["K1"]}, "K2": {**M["judge"]["full"]["hold"], "undecided": M["judge"]["full"]["undecided"],
                                                            "changed": M["judge"]["full"]["changed"]},
              "K2_sens": {g: verdicts(g) for g in F.SENS}, "K3": M["cells"]["K3"],
              "K4": {"trad": trad, "trad_hold": hold["trad"], "recommend": hold["K1"] and hold["trad"]}}
    M["results"] = new
    M.setdefault("pytest", "")
    return M


def show(M: dict) -> None:
    for g, p in M["pooled"].items():
        print(f"{g:6s} over {p['over']['k']}/{p['n']} succ {p['success']['rate']:.3f} strict {p['strict']['rate']:.3f} peak {np.round(p['peak'])} "
              f"first {p['first_joint']} sat_ep {p.get('sat_ep', {}).get('k')} sat_frac {p.get('sat_step_frac')}")
    for g, p in M["pooled_trad"].items():
        print(f"trad {g:6s} over {p['over']['k']}/{p['n']} succ {p['success']['rate']:.3f}")
    for g, J in M["judge"].items():
        print(g, json.dumps({"hold": J["hold"], "und": J["undecided"]}), {t: (round(v["ratio_orig"], 3), round(v["ratio_strict"], 3)) for t, v in J["J4"].items()})
        print("   orig-rule", {t: round(v, 3) for t, v in M["ratio_orig_rule"][g].items()})
    for k, v in M["change"]["full"].items():
        s = M["saturation"][k]
        print(f"{k:32s} {v['diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}] p {v['mcnemar']['p']:.3g} t× {v['t_ratio'] and round(v['t_ratio'], 3)} "
              f"tau {s['base']['median']:.2f}/{s['base']['sat']} → {s['full']['median']:.2f}/{s['full']['sat']}")
    for k, by in M["cells"]["summary"].items():
        for c, x in by.items():
            print(k, c, "peak", x["peak"], "ev", len(x["events"]), "tau", max(x["tau"]), "ok", x["ok"], "time", np.round(x["time"], 1).tolist())
    print(json.dumps(M["K"]["K1"]), json.dumps(M["K"]["K2"]), json.dumps(M["K"]["K3"]), M["K"]["K4"]["recommend"])
    print(json.dumps(M["K"]["K2_sens"]))
