"""T602 收尾報告（JSON → Markdown）。敘述在 t602_final_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/t602_final_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import t602_final as F

NL, MD = "\n", F.DATA.parent / f"{F.TAG}.md"
TASKS = ("place", "randplace")
TN = {"place": "place", "randplace": "randplace"}
EN = {"base": "訓練環境", "train": "修正後環境"}
KN = {"plateau": "持平", "exp": "指數飽和", "power": "冪律", "power_floor": "冪律＋下限"}
VN = {"up": "上升", "down": "下降", "flat": "持平", "open": "無法判定"}


def ci(e: dict) -> str:
    return f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]"


def num(x, d: int = 2) -> str:
    return "∞" if x is None else f"{x:.{d}f}"


def ks(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def table(head: list[str], rows: list[list[str]], align: str) -> str:
    sep = {"l": "---", "r": "---:"}
    return NL.join(["| " + " | ".join(r) + " |" for r in [head]] + ["|" + "|".join(sep[a] for a in align) + "|"]
                   + ["| " + " | ".join(r) + " |" for r in rows])


def ends(M: dict, task: str) -> dict[int, list[str]]:
    """段末步數 → 該步數的存檔 key（依鏈排序）。"""
    out: dict[int, list[str]] = {}
    for k, v in sorted(M["policies"].items(), key=lambda x: (x[1]["t"], x[0])):
        if v["set"] == "end" and v["task"] == task:
            out.setdefault(v["t"], []).append(k)
    return out


def mean(x) -> float:
    x = list(x)
    return sum(x) / len(x)


def curve_table(M: dict, task: str) -> str:
    """縮放曲線：每個段末步數的成功率（兩環境、逐鏈與平均）、超速比例、核·時。"""
    G, rows = M["groups"], []
    for t, keys in ends(M, task).items():
        g = {e: [G[f"{e}/{k}"] for k in keys] for e in F.ENVS}
        per = "／".join(f"{x['success']['rate']:.3f}" for x in g["base"])
        pt = "／".join(f"{x['success']['rate']:.3f}" for x in g["train"])
        rows.append([ks(t), f"{t / M['B1'][task]:.2f}", f"{mean(M['policies'][k]['core_h'] for k in keys):.2f}", per,
                     f"**{mean(x['success']['rate'] for x in g['base']):.3f}**", f"{100 * mean(x['over']['rate'] for x in g['base']):.0f} %",
                     f"{mean(x['strict']['rate'] for x in g['base']):.3f}", pt, f"**{mean(x['success']['rate'] for x in g['train']):.3f}**",
                     f"{100 * mean(x['over']['rate'] for x in g['train']):.1f} %"])
    return table(["步數", "倍數", "核·時／鏈", "訓練環境：種子 0／1／2", "平均", "超速回合", "扣掉超速", "修正後環境：種子 0／1／2", "平均", "超速回合"], rows, "r" * 10)


def s1_table(M: dict) -> str:
    rows = []
    for task in TASKS:
        for e in F.ENVS:
            for d in M["S1"][task][f"{e}/raw"]:
                rows.append([TN[task], EN[e], f"{ks(d['t0'])} → {ks(d['t1'])}", f"{d['a']:.3f} → {d['b']:.3f}", ci(d),
                             "／".join(f"{x:+.3f}" for x in d["chain"]), f"[{d['seed_ci'][0]:+.2f}, {d['seed_ci'][1]:+.2f}]",
                             VN[d["verdict"]] + ("" if d["verdict"] in ("flat", "open") or d["same_sign"] else "（三鏈方向不一致）")])
    return table(["任務", "環境", "步數", "三鏈平均成功率", "配對差 [95 % 區間]", "逐鏈差", "種子間 t 區間", "讀法"], rows, "lllrrrrl")


def par_text(k: str, p: dict) -> str:
    return {"plateau": lambda: f"s∞ = {p['s_inf']:.3f}", "exp": lambda: f"s∞ = {p['s_inf']:.3f}、τ = {p['tau']:.2f}",
            "power": lambda: f"a = {p['a']:.3f}、b = {p['b']:.2f}", "power_floor": lambda: f"c = {p['c']:.3f}、a = {p['a']:.3f}、b = {p['b']:.2f}"}[k]()


def s2_table(M: dict, key: str) -> str:
    rows = []
    for task in TASKS:
        s = M["S2"][task][key]
        for k, m in s["fit"]["models"].items():
            h = s["hindcast"]["models"].get(k)
            a = m["asymptote"]
            rows.append([TN[task], KN[k] + ("（最佳）" if k == s["fit"]["best"] else ""), par_text(k, m["par"]), f"{m['d_aicc']:.1f}",
                         "不上升" if a is None else f"{a:.3f}", num(m["budget"], 1), f"[{num(m['budget_ci'][0], 1)}, {num(m['budget_ci'][2], 1)}]",
                         f"{100 * m['p_reach']:.0f} %", "—" if h is None else f"{h['mean_err']:+.3f}"])
    return table(["任務", "曲線", "參數", "ΔAICc", "漸近值", "達到 99 % 的預算（× B₁）", "95 % 重抽區間", "重抽中到得了 99 % 的比例", "回溯檢驗的平均誤差"], rows, "lllrrrrrr")


def s3_table(M: dict, task: str) -> str:
    rows = []
    for e in F.ENVS:
        S = M["S3"][task][e]
        for lab in sorted((k for k in S if k.startswith("end@")), key=lambda k: S[k]["m"]) + sorted((k for k in S if k.startswith("best@")), key=lambda k: S[k]["m"]):
            v = S[lab]
            kind, p = lab.split("@")
            nm = f"段末 {v['m']:.2f}×" if kind == "end" else {"now": "最佳，全部訓練"}.get(p, f"最佳 ≤ {p.replace('x', '×')}")
            n = v["n_chain"]
            hs = [x for x in v["handling_s"] if x is not None]
            rows.append([EN[e], nm, f"{v['core_h']:.2f}", f"{v['success']:.3f}", f"{v['J1']}/{n}", f"{v['acc_ratio']:.1f}", f"{v['JA']}/{n}", f"{v['t_ratio']:.2f}", f"{v['J3']}/{n}",
                         f"{v['E_ratio']:.2f}", f"{v['thr']['ratio']:.2f} [{v['thr']['lo']:.2f}, {v['thr']['hi']:.2f}]", "／".join(f"{x:.2f}" for x in v["thr_chain"]), "／".join(f"{x:.1f}" for x in hs)])
    return table(["環境", "存檔", "核·時", "成功率", "J1 成功率較低", "誤差比", "JA 誤差較大", "週期比", "J3 週期較短", "能耗比", "產能比（J4）[95 % 區間]", "逐鏈產能比", "打平的失敗處理時間 [s]"], rows, "llrrrrrrrrrrr")


def s4_table(M: dict) -> str:
    rows = [[TN[t], EN[e], f"{d['a']:.3f} → {d['b']:.3f}", ci(d), "／".join(f"{x:+.3f}" for x in d["chain"]), VN[d["verdict"]], f"{d['J1']}/3"]
            for t in TASKS for e, d in M["S4"][t].items()]
    return table(["任務", "環境", "v1 → v3 的段末成功率", "配對差 [95 % 區間]", "逐鏈差", "讀法", "v3 仍顯著低於腳本"], rows, "llrrrlr")


def main() -> None:
    from t602_final_text import body

    p = F.DATA / f"{F.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
