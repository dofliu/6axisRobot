"""T603b 測試報告（JSON → Markdown）。敘述在 t603b_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/t603b_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import numpy as np
import t603_report as S
from t603_write_md import ci

NL, MD = "\n", S.DATA.parent / f"{S.TAG_B}.md"
ARM = {"aug": "加新觀測", "base": "對照"}


def tci(b: dict) -> str:
    """以對為單位的 t 區間（平均值同左欄，不重複列）。"""
    return f"[{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}]"


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def chain(M, s) -> int:
    return M["pairs"][str(s)]


def late_mean(M, c, arm, s) -> float:
    return float(np.mean(M["trained"]["rate"][c][arm][str(s)]))


def pair_table(M: dict) -> str:
    """逐對：起點、兩組的四個時間點與後段平均、差。"""
    T = M["trained"]
    rows = ["| 條件 | 訓練種子（起點鏈） | 組 | 起點 | " + " | ".join(f"{t // 1000}k" for t in M["late"]) + " | 後段平均 | 加新觀測 − 對照 [95 % 區間] |",
            "|---|---|---|---:|" + "---:|" * (len(M["late"]) + 2)]
    for c, nm in (("cam", "相機"), ("clean", "無感知誤差")):
        for j, s in enumerate(M["now"]):
            for arm in ("aug", "base"):
                y = T["rate"][c][arm][str(s)]
                rows.append(f"| {nm} | {s}（{chain(M, s)}） | {ARM[arm]} | {M['base']['rate'][c]['values'][chain(M, s)]:.3f} | " + " | ".join(f"{v:.3f}" for v in y)
                            + f" | **{np.mean(y):.3f}** | " + (ci(T["diff"][c]["pair"][j]) if arm == "aug" else "") + " |")
    return NL.join(rows)


def effect_table(M: dict) -> str:
    """四對合併：同一個量的兩種區間。"""
    T, P = M["trained"], M["posthoc"]
    rows = ["| 量（驗證集，後段四點平均） | 只含情境抽樣的 95 % 區間 | 含種子間差異的 95 % 區間（4 對） | 逐對（種子 0／1／2／11） |", "|---|---:|---:|---:|"]
    for nm, d in (("**相機條件：加新觀測 − 對照（A1）**", T["diff"]["cam"]), ("無感知誤差條件：加新觀測 − 對照", T["diff"]["clean"]),
                  ("A2 原定義：相機的差 − 無感知誤差的差", T["did"]), ("**A2 修正版**：同上，無感知誤差條件的時效取自相機", P["did_age"]),
                  ("相機條件：加新觀測 − 起點", T["start"]["cam"]["aug"]), ("相機條件：對照 − 起點", T["start"]["cam"]["base"])):
        rows.append(f"| {nm} | {ci(d['pooled'])} | {tci(d['between'])} | " + "／".join(f"{p['diff']:+.3f}" for p in d["pair"]) + " |")
    return NL.join(rows)


def blank_table(M: dict) -> str:
    B, P = M["trained"]["blank"], M["posthoc"]
    rows = ["| 改動（加新觀測的策略） | 成功率變化 [95 % 區間] | 逐對（種子 0／1／2／11） |", "|---|---:|---:|"]
    for nm, d in (("時效固定為 0.05 s", B["age"]), ("動作歷史固定為 0", B["act"]), ("時效換成「回合經過的時間」（事後對照）", P["clock-model0"]),
                  ("無感知誤差條件：時效由恆為 0 改成相機的時效（事後對照）", P["clean_age-clean"])):
        rows.append(f"| {nm} | {ci(d['pooled'])} | " + "／".join(f"{p['diff']:+.3f}" for p in d["pair"]) + " |")
    return NL.join(rows)


def test_table(M: dict) -> str:
    E = M["test_set"]
    rows = ["| 訓練種子（起點鏈） | 起點 | 對照（最佳存檔） | 加新觀測（最佳存檔） | 加新觀測 − 對照 | 加新觀測 − 起點 | 對照 − 起點 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for j, s in enumerate(M["now"]):
        r = E["rate"]
        rows.append(f"| {s}（{chain(M, s)}） | {r['start'][str(chain(M, s))]:.3f} | {r['base'][str(s)]:.3f} | {r['aug'][str(s)]:.3f} | "
                    + " | ".join(ci(E[k]["pair"][j]) for k in ("aug-base", "aug-start", "base-start")) + " |")
    mean = [np.mean([E["rate"]["start"][str(chain(M, s))] for s in M["now"]])] + [np.mean(list(E["rate"][a].values())) for a in ("base", "aug")]
    rows.append("| **平均**（區間只含情境抽樣） | " + " | ".join(f"**{v:.3f}**" for v in mean) + " | " + " | ".join(f"**{ci(E[k]['pooled'])}**" for k in ("aug-base", "aug-start", "base-start")) + " |")
    rows.append("| 平均（區間含種子間差異） | | | | " + " | ".join(tci(E[k]["between"]) for k in ("aug-base", "aug-start", "base-start")) + " |")
    return NL.join(rows)


def fail_table(M: dict) -> str:
    rows = ["| 資料 | 策略 | 回合 | 成功 | 閉合時估測已失準而失敗 | 從未閉合 | 估測正常但失敗 | 估測失準的比例 | 失準時的成功率 | 沒失準時的成功率 |", "|---|---|" + "---:|" * 8]
    V, E = M["trained"]["failure"], M["test_set"]["failure"]
    for nm, k, f in (("驗證集後段", "起點", M["base"]["failure"]["cam"]), ("驗證集後段", "對照", V["base"]), ("驗證集後段", "加新觀測", V["aug"]),
                     ("測試集", "起點", E["start"]), ("測試集", "對照（最佳）", E["base"]), ("測試集", "加新觀測（最佳）", E["aug"])):
        rows.append(f"| {nm} | {k} | {f['n']:,} | " + " | ".join(pct(f[q]) for q in ("success", "fail_frozen", "fail_noclose", "fail_other", "frozen", "succ_frozen", "succ_ok_est")) + " |")
    return NL.join(rows)


def pooled_keep(M: dict) -> list[tuple[str, dict]]:
    """測試集：各組跨種子平均的比值與保留率（逐種子先算再平均會受小分母影響，這裡合併回合計算）。"""
    rows = json.loads((S.DATA / f"{S.TAG_B}.json").read_text())["rows"]
    bit = lambda k: [int(c) for c in rows[k]["success"]]  # noqa: E731
    G = {"起點": [("clean", "start", s) for s in range(3)], "對照（最佳）": [("clean", "base_best", s) for s in M["now"]], "加新觀測（最佳）": [("clean_age", "aug_best", s) for s in M["now"]]}
    return [(nm, S.retention([bit(f"test/{c}/{r}_s{s}") for c, r, s in g], [bit(f"test/cam/{r}_s{s}") for _, r, s in g])) for nm, g in G.items()]


def keep_table(M: dict) -> str:
    rows = ["| 策略（測試集） | 無感知誤差 | 相機 | 落差 | 比值 | 保留率 P(相機成 \\| 無誤差成) | 救回率 P(相機成 \\| 無誤差敗) |", "|---|" + "---:|" * 6]
    for nm, r in pooled_keep(M):
        rows.append(f"| {nm} | {r['a']:.3f} | {r['b']:.3f} | {r['gap']:+.3f} | {r['ratio']:.3f} | {r['keep']:.3f} | {r['rescue']:.3f} |")
    return NL.join(rows)


def train_table(M: dict) -> str:
    rows = ["| 訓練種子（起點鏈） | 組 | 時間 [分] | 每步 [ms] | 固定評估集最佳（步數） | 段末 |", "|---|---|---:|---:|---:|---:|"]
    for s in M["now"]:
        for arm in ("aug", "base"):
            t = M["train"][f"{arm}/s{s}"]
            rows.append(f"| {s}（{chain(M, s)}） | {ARM[arm]} | {t['wall_s'] / 60:.1f} | {t['step_ms']:.1f} | {t['best']['success_rate']:.2f}（{t['best']['timesteps']:,}） | {t['curve'][-1][1]:.2f} |")
    return NL.join(rows)


def main() -> None:
    from t603b_text import body

    p = S.DATA / f"{S.TAG_B}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
