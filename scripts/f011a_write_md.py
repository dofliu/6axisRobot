"""F011a 測試報告（JSON → Markdown）。數值由 JSON 產生；全文在 f011a_text.py。

PYTHONPATH=.:scripts python3 scripts/f011a_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f010_write_md as W
import f011a_report as F

from sixaxis import compare as C
from sixaxis import drivetrain as DT

NL, MD = "\n", F.DATA.parent / f"{F.TAG}.md"
GN = {"t207": "原模型", "slow": "只限手指", "rotor": "只加轉子（× 1）", "s0.05": "轉子 × 0.05＋限手指", "s0.2": "轉子 × 0.2＋限手指",
      "s0.5": "轉子 × 0.5＋限手指", "full": "**轉子 × 1＋限手指（full）**"}
ORDER = ("t207", "slow", "rotor", "s0.05", "s0.2", "s0.5", "full")
CELL = {"t111": "T111 分類揀選", "t208a": "T208a 行為樹工作站", "t305b": "T305b 故障班次"}
CN = {"base": "原模型", "finger": "只限手指", "rotor": "只加轉子", "full": "full"}
sg, r3, pv, ci, tag = W.sg, W.r3, W.pv, W.ci, W.tag


def pooled_table(M: dict) -> str:
    rows = ["| 條件 | 超限回合 [Wilson 95 %] | 峰值中位／p95／最大 [deg/s] | 第一個事件的關節 q4／q5／q6 | 力矩曾飽和的回合 | 飽和的控制步 | 成功率 | 超限即失敗的成功率 |",
            "|---|---|---|---|---:|---:|---:|---:|"]
    for g in ORDER:
        p = M["pooled"][g]
        j = p["first_joint"]
        sat = p.get("sat_ep")
        if g == "t207":  # 原模型的整回合力矩使用率取自 T207a JSON
            k = sum(M["saturation"][f"{t}/{n}"]["base"]["sat"] for t in F.GRASP for n in C.RL_MODELS[t])
            s = f"{k}/{p['n']:,}"
        else:
            s = "—" if sat is None else f"{sat['k']:,}/{sat['n']:,}"
        fr = "—" if p.get("sat_step_frac") is None else f"{100 * p['sat_step_frac']:.1f} %"
        rows.append(f"| {GN[g]} | {p['over']['k']:,}/{p['n']:,}　{r3(p['over'])} | {p['peak'][0]:.0f}／{p['peak'][1]:.0f}／{p['peak'][2]:.0f} | "
                    f"{j['4']}／{j['5']}／{j['6']} | {s} | {fr} | {p['success']['rate']:.3f} | {p['strict']['rate']:.3f} |")
    return NL.join(rows)


def method_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 超限回合：原模型 → full | 峰值中位 [deg/s] | 整回合最大力矩使用率（中位） | 力矩曾飽和的回合 | 成功率：原模型 → full | 差 [95 %]（McNemar p） | 週期比（皆成功的情境） |",
            "|---|---|---|---|---|---|---|---|---:|"]
    for t in C.TASKS:
        for n in (C.TRAD[t], *C.RL_MODELS[t]):
            a, b = M["summary"]["t207"][t][n], M["summary"]["full"][t][n]
            c, s = M["change"]["full"][f"{t}/{n}"], M["saturation"][f"{t}/{n}"]
            tr = "—" if c["t_ratio"] is None else f"{c['t_ratio']:.3f}（n = {c['n_both']}）"
            rows.append(f"| {t} | {tag(t, n)} | {a['over']['k']} → {b['over']['k']} | {a['peak_median']:.0f} → {b['peak_median']:.0f} | "
                        f"{s['base']['median']:.2f} → {s['full']['median']:.2f} | {s['base']['sat']} → {s['full']['sat']} | "
                        f"{a['success']['rate']:.3f} → {b['success']['rate']:.3f} | {ci(c)}（{pv(c['mcnemar']['p'])}） | {tr} |")
    return NL.join(rows)


def judge_table(M: dict) -> str:
    return W.judge_table({"judge": M["judge"]}, "full")


def sens_table(M: dict) -> str:
    rows = ["| 條件 | 腕部慣量 [kg·m²] | J1 排序 | J3 週期較短 | J4 產能比 pick | place | randplace |", "|---|---:|---|---|---:|---:|---:|"]
    for g in ORDER:
        J = M["judge"][g]
        s = {"t207": 0.0, "slow": 0.0, "rotor": 1.0, "full": 1.0}.get(g) if g in ("t207", "slow", "rotor", "full") else float(g[1:])
        j1 = [v["hold"] for k, v in J["J1"].items() if k.split("/")[0] in F.GRASP]
        j3 = [v["hold"] for k, v in J["J3"].items() if k.split("/")[0] in F.GRASP]
        rows.append(f"| {GN[g]} | {s * DT.ROTOR_UR5[5]:.3f} | {sum(j1)}/{len(j1)} | 維持 {j3.count(True)}、翻轉 {j3.count(False)}、無法判定 {j3.count(None)} | "
                    + " | ".join(f"{'**' if J['J4'][t]['ratio_strict'] > 1 else ''}{J['J4'][t]['ratio_strict']:.2f}{'**' if J['J4'][t]['ratio_strict'] > 1 else ''}"
                                 for t in F.GRASP) + " |")
    return NL.join(rows)


def change_table(M: dict) -> str:
    gs = [g for g in ORDER if g != "t207"]
    rows = ["| 任務 | 方法 | 原模型 | " + " | ".join(GN[g].replace("**", "") for g in gs) + " |", "|---|---|---:|" + "---:|" * len(gs)]
    for t in F.GRASP:
        for n in (C.TRAD[t], *C.RL_MODELS[t]):
            base = M["summary"]["t207"][t][n]["success"]["rate"]
            cs = []
            for g in gs:
                c = M["change"][g][f"{t}/{n}"]
                star = "＊" if c["mcnemar"]["p"] < 0.05 else ""
                cs.append(f"{base + c['diff']:.3f}{star}")
            rows.append(f"| {t} | {tag(t, n)} | {base:.3f} | " + " | ".join(cs) + " |")
    return NL.join(rows)


def cell_table(M: dict) -> str:
    rows = ["| 工作 | 條件 | 種子數／模擬時間 [s] | 關節速度峰值（各種子最小–最大）[deg/s] | 超限事件（回合數） | 手指最高速 [m/s] | 馬達力矩需求 τ/τ_max 最大 | 結果 | 平均時間或產出 |",
            "|---|---|---|---|---:|---:|---:|---|---:|"]
    for k, by in M["cells"]["summary"].items():
        for c, x in by.items():
            ok = f"產出 {'／'.join(str(v) for v in x['ok'])} 件" if k == "t305b" else f"成功 {sum(x['ok'])}/{len(x['ok'])}"
            m = sum(x["time"]) / len(x["time"])
            rows.append(f"| {CELL[k]} | {CN[c]} | {len(x['seeds'])}／{x['sim_s']:.0f} | {min(x['peak']):.0f}–{max(x['peak']):.0f} | "
                        f"{len(x['events'])}（{x['n_event_runs']}） | {x['v_finger']:.2f} | {max(x['tau']):.2f} | {ok} | "
                        f"{m:.1f}{' 件' if k == 't305b' else ' s'} |")
    return NL.join(rows)


def bench_table(M: dict) -> str:
    B = M["bench"]["close"]
    ys = (2.0, 4.0, 8.0, 12.0)
    rows = ["| 轉子慣量倍率 | " + " | ".join(f"PyBullet y = {y:g}" for y in ys) + " | " + " | ".join(f"MuJoCo y = {y:g}" for y in ys) + " |",
            "|---|" + "---:|" * (2 * len(ys))]
    for s in F.BENCH_S:
        v = [next(x["peak"] for x in B if x["engine"] == e and x["scale"] == s and x["y_mm"] == y) for e in ("pb", "mj:ell") for y in ys]
        rows.append(f"| {'無（原模型）' if s is None else f'{s:g}'} | " + " | ".join(f"{'**' if x > 180 else ''}{x:.0f}{'**' if x > 180 else ''}" for x in v) + " |")
    return NL.join(rows)


def approx_table(M: dict) -> str:
    rows = ["| 倍率 | 衝量方向 | 無轉子的峰值 [deg/s per N·s] | 精確模型的峰值 | 近似／精確 的峰值比：中位 [5 %, 95 %] | 可動度比：近似／精確 | 可動度比：無轉子／精確 |",
            "|---|---|---:|---:|---|---:|---:|"]
    ax = {"x": "水平 x", "y": "水平 y（閉合方向）", "z": "垂直 z"}
    for s in ("s0.05", "s0.2", "full"):
        for a, zh in ax.items():
            e = M["bench"]["approx"][s][a]
            p = e["peak_ratio"]
            rows.append(f"| {1 if s == 'full' else s[1:]} | {zh} | {e['peak_none'][1]:.0f} | {e['peak_exact'][1]:.0f} | {p[1]:.2f} [{p[0]:.2f}, {p[2]:.2f}] | "
                        f"{e['mobility_ratio'][1]:.2f} | {e['mobility_none_over_exact'][1]:.1f} |")
    return NL.join(rows)


def rotor_table() -> str:
    rows = ["| 關節 | Raviola 2023（UR5，N = 101）：J_M／J_WG [kg·m²] | D ＝ N²(J_M + J_WG) | Clochiatti 2024（UR5e，N = 100）：J_m＋J_r [kg·m²] | D | 本模型的連桿慣量 M_ii（含夾爪，取物起始姿態） |", "|---|---|---:|---|---:|---:|"]
    import numpy as np
    import pybullet as pb

    from sixaxis.rlpick import PickEnv

    env = PickEnv()
    M = np.diag(np.array(pb.calculateMassMatrix(env.body, [*env.q_home.tolist(), 0.0, 0.0], physicsClientId=env.cid)))
    env.close()
    for i in range(6):
        rows.append(f"| {i + 1} | {DT.J_MOTOR[i]:.3e}／{DT.J_WG[i]:.2e} | **{DT.ROTOR_UR5[i]:.3f}** | {DT.ROTOR_UR5E[i] / 1e4:.3e} | {DT.ROTOR_UR5E[i]:.3f} | {M[i]:.2g} |")
    return NL.join(rows)


if __name__ == "__main__":
    import f011a_text

    M = json.loads((F.DATA / f"{F.TAG}.json").read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        (F.DATA / f"{F.TAG}.json").write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(f011a_text.render(M), encoding="utf-8")
    print(MD, len(MD.read_text()))
