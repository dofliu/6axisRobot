"""T305b 報告表格：讀 data/2026-12-09_T305b.json，印出 Markdown 表格（報告 §5 的數字來源）。

用法：PYTHONPATH=.:scripts python3 scripts/t305b_write_md.py
"""

from __future__ import annotations

import json
from pathlib import Path

TAG = "2026-12-09_T305b"
LAB = {"nominal": "標稱", "r10": "λ_f = 10/h", "r20": "λ_f = 20/h"}


def ms(a, f="{:.1f}"):
    if a is None:
        return "—"
    return (f + " ± " + f).format(a["mean"], a["sd"])


def main():
    res = json.loads(Path(f"data/{TAG}.json").read_text())
    S = res["summary"]
    runs = {(r["cond"], r["seed"]): r for r in res["runs"]}
    print(f"T_c（標稱元件模型）= {S['T_c']:.2f} s；標稱技能平均 "
          + "、".join(f"{k} {v:.2f} s" for k, v in S["t_arm_nominal"].items() if v))
    print("\n### 逐班次\n")
    print("| 條件 | seed | 故障（排程/發作） | 自動恢復 | 人員介入 | 停機 [s] | 可用率 A | 成品 | 分類 | 報廢 | "
          "Δ成品 | 完工間隔 [s] | 機台稼動 | 警報 | 稽核異常 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cond in ("nominal", "r10", "r20"):
        for p in S["conds"].get(cond, {}).get("per_seed", []):
            print(f"| {LAB[cond]} | {p['seed']} | {p['n_sched_faults']}/{p['n_fired']} | {p['n_auto']} | "
                  f"{p['n_interventions']} | {p['downtime']:.1f} | {p['availability']:.3f} | {p['finished']} | "
                  f"{p['sorted']} | {p['scrapped']} | {p.get('d_finished', 0):+d} | {p['fin_interval']:.2f} | "
                  f"{p['machine_util']:.3f} | {p['n_alarms']} | {p['audit_bad'] + p['final_abnormal']} |")
    print("\n### 條件彙總（3 種子平均 ± 標準差）\n")
    print("| 條件 | 發作故障 | 人員介入 | 停機 [s] | 可用率 A | 成品 | 分類 | Δ成品（配對） | Δ機台加工時間 [s] | "
          "完工間隔 [s] | 自動恢復率 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for cond in ("nominal", "r10", "r20"):
        c = S["conds"].get(cond)
        if c is None:
            continue
        a = c["agg"]
        ar = f"{c['auto_total']}/{c['faults_total']}" if c["faults_total"] else "—"
        print(f"| {LAB[cond]} | {ms(a['n_fired'])} | {ms(a['n_interventions'])} | {ms(a['downtime'])} | "
              f"{ms(a['availability'], '{:.3f}')} | {ms(a['finished'])} | {ms(a['sorted'])} | "
              f"{ms(a['d_finished'])} | {ms(a['d_idle'])} | {ms(a['fin_interval'], '{:.2f}')} | {ar} |")
    print("\n### 依故障種類（兩故障率合計）\n")
    tot = {}
    for cond in ("r10", "r20"):
        for k, v in S["conds"].get(cond, {}).get("by_kind", {}).items():
            t = tot.setdefault(k, {"n": 0, "auto": 0, "operator": 0, "absorbed": 0})
            for kk in t:
                t[kk] += v[kk]
    print("| 種類 | 發作 | 自動恢復 | 人員介入 | 無影響 |")
    print("|---|---|---|---|---|")
    for k, v in tot.items():
        print(f"| {k} | {v['n']} | {v['auto']} | {v['operator']} | {v['absorbed']} |")
    print("\n### 故障明細\n")
    print("| 條件 | seed | t_fire [s] | 種類 | 技能 | 結果 | 警報 | 恢復 | 人員呼叫 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for cond in ("r10", "r20"):
        for p in S["conds"].get(cond, {}).get("per_seed", []):
            for a in p["attrib"]:
                al = ",".join(sorted(set(a["alarms"])))
                print(f"| {LAB[cond]} | {p['seed']} | {a['t_fire']:.1f} | {a['label']} | {a['skill']} | {a['result']} | "
                      f"{al} | {','.join(a['recoveries'])} | {','.join(a['operator'])} |")
    print("\n### 人員介入明細\n")
    print("| 條件 | seed | t0 [s] | D [s] | 原因 | 機台（剩餘 r） | 移除 | 損失 max(0, D − r) [s] |")
    print("|---|---|---|---|---|---|---|---|")
    for cond in ("r10", "r20"):
        for p in S["conds"].get(cond, {}).get("per_seed", []):
            r = runs[(cond, p["seed"])]
            for iv, x in zip(r["interventions"], p["loss_model"]["per"], strict=False):
                rm = ",".join(f"{y['cls']}:{y['why']}" for y in iv["removed"]) or "—"
                print(f"| {LAB[cond]} | {p['seed']} | {iv['t0']:.1f} | {iv['D']:.0f} | {','.join(iv['causes'])} | "
                      f"{iv['machine']} ({iv['t_rem']:.1f}) | {rm} | {x:.1f} |")
    print("\n### 損失分解\n")
    print("| 條件 | seed | Δ成品 量測 | 停機損失 Σmax(0,D−r) [s] | 上下料恢復額外 [s] | Δ加工時間/T_m（損失循環） | "
          "預測 ΔN（停機） | 預測 ΔN（停機＋恢復） |")
    print("|---|---|---|---|---|---|---|---|")
    for cond in ("r10", "r20"):
        for p in S["conds"].get(cond, {}).get("per_seed", []):
            lm = p["loss_model"]
            print(f"| {LAB[cond]} | {p['seed']} | {p['d_finished']} | {lm['t_lost']:.1f} | {p['crit_extra']:.1f} | "
                  f"{p['d_idle'] / 30.0:.2f} | {lm['dN_pred']:.2f} | {p['dN_pred_total']:.2f} |")
    # 自動恢復率（Wilson 95 % 區間）與可用率分解（期望值）
    from sixaxis.stats import wilson

    print("\n### 自動恢復率（Wilson 95 %）\n")
    print("| 範圍 | 自動恢復/發作 | 比例 | 95 % 區間 |")
    print("|---|---|---|---|")
    allk = {}
    for cond in ("r10", "r20"):
        for p in S["conds"][cond]["per_seed"]:
            for a in p["attrib"]:
                allk.setdefault(a["label"], []).append(a["result"])
    rows = [("λ_f = 10/h", S["conds"]["r10"]["auto_total"], S["conds"]["r10"]["faults_total"]),
            ("λ_f = 20/h", S["conds"]["r20"]["auto_total"], S["conds"]["r20"]["faults_total"])]
    n_all = sum(len(v) for v in allk.values())
    a_all = sum(v.count("auto") for v in allk.values())
    rows.append(("合計", a_all, n_all))
    n_np = sum(len(v) for k, v in allk.items() if k != "no_close_perm")
    a_np = sum(v.count("auto") for k, v in allk.items() if k != "no_close_perm")
    rows.append(("合計（不含設計上需人員的永久故障）", a_np, n_np))
    for k, v in sorted(allk.items()):
        rows.append((k, v.count("auto"), len(v)))
    for nm, a, n in rows:
        lo, hi = wilson(a, n)
        print(f"| {nm} | {a}/{n} | {a / n:.3f} | [{lo:.3f}, {hi:.3f}] |")
    # 可用率分解：每次故障的期望停機 = Σ_k p_k · P(人員|k) · D̄_k（D̄_k：該種類引起的介入平均長度，未截斷）
    from sixaxis.shiftfault import FAULT_MIX

    Dk = {}
    for cond in ("r10", "r20"):
        for p in S["conds"][cond]["per_seed"]:
            r = runs[(cond, p["seed"])]
            for a in p["attrib"]:
                if a["result"] != "operator":
                    continue
                iv = min((x for x in r["interventions"] if x["t0"] >= a["t_fire"] - 0.5), key=lambda x: x["t0"],
                         default=None)
                if iv is not None:
                    Dk.setdefault(a["label"], []).append(iv["t1"] - iv["t0"])
    print("\n### 可用率分解（期望值；以本評估的條件機率與介入長度）\n")
    print("| 種類 | p_k | P(人員｜k) | D̄_k [s] | 每次故障期望停機 [s] |")
    print("|---|---|---|---|---|")
    e_tot = 0.0
    for k, pk in FAULT_MIX:
        v = allk.get(k, [])
        po = v.count("operator") / len(v) if v else 0.0
        d = sum(Dk.get(k, [])) / len(Dk[k]) if Dk.get(k) else 0.0
        e = pk * po * d
        e_tot += e
        print(f"| {k} | {pk:.2f} | {v.count('operator')}/{len(v)} | {d:.1f} | {e:.2f} |")
    print(f"| 合計 | | | | {e_tot:.2f} |")
    for cond, lam in (("r10", 10.0), ("r20", 20.0)):
        a = S["conds"][cond]["agg"]
        print(f"\n{cond}: 期望 A = 1 − λ_f·E[停機] = {1 - lam / 3600 * e_tot:.3f}；量測 A {a['availability']['mean']:.3f} ± "
              f"{a['availability']['sd']:.3f}；每次發作故障的量測停機 "
              f"{sum(p['downtime'] for p in S['conds'][cond]['per_seed']) / S['conds'][cond]['faults_total']:.1f} s")
    # T208d 恢復模型在班次中的驗證：暫態 no_close 失敗閉合次數 = reclose_needed(D)、no_open 等待 = open_wait(D)
    from sixaxis.guard import open_wait, reclose_needed

    okc = nc = oko = no = 0
    for r in res["runs"]:
        for f in r.get("faults", []):
            if not f["fired"]:
                continue
            if f["label"] == "no_close_tr":
                n_al = sum(1 for a in r["alarms"] if a["kind"] == "no_close"
                           and f["t_fire"] - 0.2 <= a["t"] <= f["t_fire"] + 6)
                nc += 1
                okc += n_al == reclose_needed(f["duration"])
            if f["label"] == "no_open_tr":
                rec = [x for x in r["recoveries"] if x["kind"] == "wait_open" and f["t_fire"] <= x["t"] <= f["t_fire"] + 6]
                no += 1
                oko += bool(rec) and abs(rec[0]["waited"] - open_wait(f["duration"])) < 1e-3
    print(f"\nT208d 恢復模型：reclose_needed {okc}/{nc}、open_wait {oko}/{no}")
    tot_m = sum(p["d_finished"] for c in ("r10", "r20") for p in S["conds"][c]["per_seed"])
    tot_p = sum(p["dN_pred_total"] for c in ("r10", "r20") for p in S["conds"][c]["per_seed"])
    tot_p0 = sum(p["loss_model"]["dN_pred"] for c in ("r10", "r20") for p in S["conds"][c]["per_seed"])
    print(f"\n損失合計：量測 {tot_m}、預測（停機）{tot_p0:.2f}、預測（停機＋恢復）{tot_p:.2f}")
    for cond in ("r10", "r20"):
        c = S["conds"].get(cond)
        if c:
            print(f"\n{cond}: extra_by_kind {c['extra_by_kind']}\n auto_extra {c['auto_extra']}, unattributed {c['unattributed_total']}, "
                  f"audit_bad {c['audit_bad_total']}, final_abnormal {c['final_abnormal_total']}")
            for p in c["per_seed"]:
                print("  seed", p["seed"], "errors", p["errors"], "skill_fail", p["skill_fail"], "move_skips",
                      p["move_skips"], "unattributed", p["unattributed_calls"], "tree", p["tree_status"],
                      "wall", round(p["wall"]))


if __name__ == "__main__":
    main()
