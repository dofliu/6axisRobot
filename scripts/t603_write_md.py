"""T603a 測試報告（JSON → Markdown）。敘述在 t603_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/t603_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import t603_report as S

NL, MD = "\n", S.DATA.parent / f"{S.TAG}.md"
COND = {"clean": "clean：真值，無誤差", "gt": "gt：真值＋2 mm／2° 獨立雜訊（T205 訓練時的觀測）", "noocc": "noocc：誤差模型相機，不判遮擋",
        "model0": "model0：誤差模型相機，有遮擋", "cam": "cam：渲染 RGB-D 相機（主要條件）", "model10": "model10：model0＋每回合 0–10 mm 標定偏差（訓練環境）"}
ARM = {"aug": "加時效與動作歷史", "base": "對照"}


def ci(e: dict) -> str:
    return f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]"


def pair(x: dict) -> str:
    return "／".join(f"{p['diff']:+.3f}" for p in x["pair"])


def base_table(M: dict) -> str:
    rows = ["| 觀測條件 | 鏈 0 | 鏈 1 | 鏈 2 | 平均 |", "|---|---:|---:|---:|---:|"]
    for c, nm in COND.items():
        r = M["base"]["rate"][c]
        rows.append(f"| {nm} | " + " | ".join(f"{v:.3f}" for v in r["values"]) + f" | **{r['mean']:.3f}** |")
    return NL.join(rows)


def loss_table(M: dict) -> str:
    L = M["base"]["loss"]
    lab = {"clean-cam": "全部感知誤差：clean − cam", "noocc-model0": "**遮擋**：noocc − model0", "gt-cam": "gt − cam（T302 的落差定義）", "model0-model10": "標定偏差：model0 − model10",
           "cam-model0": "誤差模型的保真度：cam − model0"}
    return NL.join(["| 比較 | 三鏈平均 [95 % 區間] | 逐鏈 |", "|---|---:|---:|"] + [f"| {nm} | {ci(L[k]['pooled'])} | {pair(L[k])} |" for k, nm in lab.items()])


def info_table(M: dict) -> str:
    Q = M["info"]
    lab = {"step": "只看經過的時間（不是觀測，當對照）", "age": "只看估測時效", "base": "原觀測 42 維", "base+age": "原觀測＋時效", "base+act": "原觀測＋過去 4 步動作", "all": "全部 63 維"}
    rows = ["| 使用的資料 | AUC [95 % 區間] | 比原觀測多 [95 % 區間] | 誤報 5 % 時命中 |", "|---|---:|---:|---:|"]
    for k, nm in lab.items():
        a, g = Q["auc"][k], Q["gain"].get(k)
        rows.append(f"| {nm} | {a['auc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] | " + (f"{g['d']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]" if g else "—") + f" | {100 * Q['hit_at_5pct'][k]:.0f} % |")
    return NL.join(rows)


def train_table(M: dict) -> str:
    rows = ["| 組 | 種子 | 起點鏈 | 時間 [分] | 每步 [ms] | 固定評估集最佳（步數） | 段末 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in M["now"]:
        for arm in ("aug", "base"):
            t = M["train"][f"{arm}/s{s}"]
            rows.append(f"| {ARM[arm]} | {s} | {M['pairs'][str(s)]} | {t['wall_s'] / 60:.1f} | {t['step_ms']:.1f} | {t['best']['success_rate']:.2f}（{t['best']['timesteps']:,}） | {t['curve'][-1][1]:.2f} |")
    return NL.join(rows)


def late_table(M: dict) -> str:
    T = M["trained"]
    rows = ["| 條件 | 種子 | 組 | 起點 | " + " | ".join(f"{t // 1000}k" for t in M["late"]) + " | 後段平均 | aug − base [95 % 區間] |", "|---|---:|---|---:|" + "---:|" * (len(M["late"]) + 2)]
    for c, nm in (("cam", "相機"), ("clean", "無感知誤差")):
        for j, s in enumerate(M["now"]):
            st = M["base"]["rate"][c]["values"][M["pairs"][str(s)]]
            for arm in ("aug", "base"):
                y = T["rate"][c][arm][str(s)]
                rows.append(f"| {nm} | {s} | {ARM[arm]} | {st:.3f} | " + " | ".join(f"{v:.3f}" for v in y) + f" | **{sum(y) / len(y):.3f}** | " + (ci(T["diff"][c]["pair"][j]) if arm == "aug" else "") + " |")
    return NL.join(rows)


def fail_table(M: dict) -> str:
    rows = ["| 策略 | 回合 | 成功 | 閉合時估測已失準而失敗 | 從未閉合而失敗 | 估測正常但失敗 | 估測失準的比例 | 失準時的成功率 | 沒失準時的成功率 |", "|---|" + "---:|" * 8]
    for nm, f in (("起點（三鏈）", M["base"]["failure"]["cam"]), (f"{ARM['aug']}（後段四點）", M["trained"]["failure"]["aug"]), (f"{ARM['base']}（後段四點）", M["trained"]["failure"]["base"])):
        rows.append(f"| {nm} | {f['n']} | " + " | ".join(f"{100 * f[k]:.1f} %" for k in ("success", "fail_frozen", "fail_noclose", "fail_other", "frozen", "succ_frozen", "succ_ok_est")) + " |")
    return NL.join(rows)


def keep_table(M: dict) -> str:
    rows = ["| 組 | 種子 | clean | cam | 落差 | 比值 cam/clean | 保留率 P(cam 成 \\| clean 成) | 救回率 P(cam 成 \\| clean 敗) |", "|---|---:|" + "---:|" * 6]
    for arm in ("aug", "base"):
        for s in M["now"]:
            r = M["trained"]["retention"][arm][str(s)]
            rows.append(f"| {ARM[arm]} | {s} | {r['a']:.3f} | {r['b']:.3f} | {r['gap']:+.3f} | {r['ratio']:.3f} | {r['keep']:.3f} | {r['rescue']:.3f} |")
    return NL.join(rows)


def main() -> None:
    from t603_text import body

    p = S.DATA / f"{S.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
