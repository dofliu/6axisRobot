"""T602 階段報告 Markdown（由 scripts/t602_report.py 的 JSON 產生，數字全部來自 JSON）。

PYTHONPATH=.:scripts python3 scripts/t602_write_md.py 2026-12-21_T602 1
（第二個參數＝輪次；同一天第二輪用 TAG 2026-12-21_T602_r2 之類）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sixaxis.stats import paired_diff_ci  # noqa: E402

DATA = ROOT / "docs" / "test-reports" / "data"
REP = ROOT / "docs" / "test-reports"
TASK_LAB = {"randplace": "T205 randplace（DR、SAC＋示範）", "place": "T204 place（SAC＋示範）"}


def f(x, n=1):
    return "—" if x is None else f"{x:,.{n}f}"


def ss(d: dict, n: int = 3, pct: bool = False) -> str:
    """種子彙總：平均 ± 標準差 [t 區間]。"""
    k = 100 if pct else 1
    if d["std"] is None:
        return f"{k * d['mean']:.{n}f}"
    return (f"{k * d['mean']:.{n}f} ± {k * d['std']:.{n}f} "
            f"[{k * d['ci'][0]:.{n}f}, {k * d['ci'][1]:.{n}f}]")


def wil(r: dict) -> str:
    return f"{r['k']}/{r['n']} = {r['success_rate']:.3f} [{r['wilson'][0]:.3f}, {r['wilson'][1]:.3f}]"


def boundary_section(C: dict, w) -> None:
    rows = []
    for n, ch in C.items():
        for b in ch.get("boundaries", []):
            rows.append((n, "T602（Adam／目標網路重設、緩衝只剩示範、σ 換新）", b))
        o = ch.get("old")
        if o:
            for b in o.get("old_boundaries", []):
                rows.append((n, f"舊 `{o['old_model']}`（保留 Adam／目標網路、緩衝只剩示範、同一種子）", b))
    if not rows:
        return
    w("### 5.3 段邊界：續訓前後的評估集成功率\n")
    w("續訓時回放緩衝只剩示範（兩種協定皆然）；本協定另把 Adam 動差歸零、critic_target ← critic。"
      "下表比較續訓前最後一次評估與續訓後前兩次評估（評估集 50 回合，單次評估的二項標準誤約 ±0.07）。\n")
    w("| 鏈 | 協定 | 邊界步數 | 續訓前 | 續訓後第 1 次（+步數） | 續訓後第 2 次（+步數） |")
    w("|---|---|---:|---:|---|---|")
    for n, lab, b in rows:
        aft = [f"{a[1]:.2f}（+{a[0]:,d}）" for a in b["after"]] + ["—"] * (2 - len(b["after"]))
        w(f"| {n} | {lab} | {b['t0']:,d} | {b['before']:.2f} | {aft[0]} | {aft[1]} |")
    w("")


def bfx_section(M: dict, w) -> dict | None:
    """段邊界效應追蹤（第 3 輪起；`budget.boundary_effects`、t602_report 的 boundary_track）。"""
    BT = M.get("boundary_track")
    if not BT or not any(D.get("new", {}).get("rows") for D in BT["dt0"].values()):
        return None
    w("#### 5.3.1 段邊界效應追蹤（窗口統計與段內對照）\n")
    w("單點比較受評估雜訊支配（50 回合評估的二項標準誤約 ±0.07），改用窗口統計（`budget.boundary_effects`）："
      "d ＝ 續訓後 2 次評估平均 − 續訓前（含邊界）最後 2 次評估平均；對照＝同任務、同協定各鏈「前後 4 次評估都在同一段內」"
      "的所有位置的同一統計（前窗平均 ≥ 0.10 者；含學習趨勢，故對照平均為正），百分位＝對照中 ≤ d 的比例。"
      "本協定的評估在全域 10 000 的倍數，續訓後第一次評估離邊界只有 2 000／4 000 步，舊協定為 +10 000 步，"
      "故另列只取 t − t0 ≥ 10 000 的後窗（d₁₀，兩協定偏移相近）。\n")
    B10 = BT["dt10"]
    for task in ("randplace", "place"):
        D0 = BT["dt0"].get(task, {})
        rows = [(proto, r) for proto in ("new", "old") for r in D0.get(proto, {}).get("rows", [])]
        if not any(p == "new" for p, _ in rows):
            continue
        w(f"**{TASK_LAB[task]}**\n")
        w("| 鏈 | 協定 | 邊界 t0 | 續訓前 2 次 | 續訓後 2 次（+步數） | d | 百分位 | 後窗 ≥ +10 000（+步數） | d₁₀ | 百分位 | "
          "恢復到前窗平均（+步數） |")
        w("|---|---|---:|---|---|---:|---:|---|---:|---:|---:|")
        for proto, r in rows:
            r10 = next((x for x in B10[task][proto]["rows"] if x["chain"] == r["chain"] and x["t0"] == r["t0"]), None)
            lab = "T602" if proto == "new" else f"舊 `{r['model']}`"

            def win(x):
                return "／".join(f"{v:.2f}（+{dt:,d}）" for v, dt in zip(x["after"], x["after_dt"]))

            w(f"| {r['chain']} | {lab} | {r['t0']:,d} | {'／'.join(f'{v:.2f}' for v in r['before'])} | {win(r)} | "
              f"{r['d']:+.3f} | {r['pct_pooled']:.3f} | {win(r10) if r10 else '—'} | "
              f"{'—' if not r10 else format(r10['d'], '+.3f')} | {'—' if not r10 else format(r10['pct_pooled'], '.3f')} | "
              f"{'段內未恢復' if r.get('recover_dt') is None else format(r['recover_dt'], ',d')} |")
        w("")
        for proto, lab in (("new", "T602"), ("old", "舊協定")):
            D, D10 = D0.get(proto), B10[task].get(proto)
            if not D:
                continue
            w(f"* {lab}：段內對照 n = {D['control_n']}，平均 {D['control_mean']:+.3f} ± {D['control_sd']:.3f}、"
              f"5 百分位 {D['control_p05']:+.3f}；{D['n_boundaries']} 個邊界的 d 平均 "
              + ("—" if D["d_mean"] is None else f"{D['d_mean']:+.3f}")
              + "（d₁₀ " + ("—" if D10["d_mean"] is None else f"{D10['d_mean']:+.3f}")
              + f"），落在對照 5 百分位以下 {D['n_below_p05']}／{D['n_boundaries']}（d₁₀ {D10['n_below_p05']}／"
              f"{D10['n_boundaries']}）。")
        w("")
    return BT


def bfx_conclusion(BT: dict) -> str | None:
    D = BT["dt0"].get("randplace", {})
    N, O = D.get("new"), D.get("old")
    N10 = BT["dt10"].get("randplace", {}).get("new")
    if not N or not N["rows"]:
        return None
    by_t0 = {}
    for r in N["rows"]:
        by_t0.setdefault(r["t0"], []).append(r["d"])
    per = "；".join(f"t0 = {t:,d}：" + "／".join(f"{d:+.2f}" for d in ds) + f"（平均 {sum(ds) / len(ds):+.3f}）"
                   for t, ds in sorted(by_t0.items()))
    txt = (f"* **段邊界效應追蹤**（§5.3.1，randplace）：本協定 {N['n_boundaries']} 個邊界的窗口差 d（續訓後 − 續訓前 2 次評估平均）"
           f"{per}；全部平均 {N['d_mean']:+.3f}（偏移相近的 d₁₀ {N10['d_mean']:+.3f}），"
           f"落在段內對照（平均 {N['control_mean']:+.3f}）5 百分位以下 {N['n_below_p05']}／{N['n_boundaries']}")
    if O and O["rows"]:
        txt += (f"；舊協定 {O['n_boundaries']} 個邊界平均 {O['d_mean']:+.3f}、5 百分位以下 {O['n_below_p05']}／"
                f"{O['n_boundaries']}")
    rec = [r["recover_dt"] for r in N["rows"]]
    done = [x for x in rec if x is not None]
    txt += (f"。恢復到續訓前水準：{len(done)}／{len(rec)} 個邊界在同一段內恢復"
            + (f"（+{min(done):,d}–{max(done):,d} 步）" if done else "") + "。")
    many = N["n_below_p05"] * 2 > N["n_boundaries"] and (not O or N["d_mean"] < O["d_mean"])
    txt += (("續訓後的下降在本協定反覆出現。" + old_comparable(N, O) + boundary2x2_text())
            if many else "邊界效應在目前的邊界上不明顯；")
    txt += "預算點仍以 200 情境測試判定（§5.4）。"
    return txt


def place_bfx_conclusion(M: dict) -> str | None:
    """place 的段邊界效應（第 8 輪起）：依續訓前水準分組——第 6 輪以前只有低水準（< 0.5）的邊界。"""
    N = ((M.get("boundary_track") or {}).get("dt0", {}).get("place") or {}).get("new")
    if not N or not N["rows"]:
        return None

    def pre(r):
        return sum(r["before"]) / len(r["before"])

    def desc(rows):
        ds = [r["d"] for r in rows]
        lv = [pre(r) for r in rows]
        each = "、".join(f"{r['chain']}@{r['t0'] // 1000}k {r['d']:+.2f}" for r in rows)
        return (f"{len(rows)} 個（續訓前平均 {min(lv):.2f}–{max(lv):.2f}）的 d 平均 {sum(ds) / len(ds):+.3f}"
                f"（{each}），低於段內對照 5 百分位 "
                f"{sum(r['pct_pooled'] <= 0.05 for r in rows)}／{len(rows)}")

    lo, hi = [r for r in N["rows"] if pre(r) < 0.5], [r for r in N["rows"] if pre(r) >= 0.5]
    if not lo or not hi:
        return None
    pr = M["protocol"]["place"]
    dts = [b - max(a for a, _ in pr["session_bounds"] if a < b) for b in pr["budget_points"]]
    rec = [r["recover_dt"] for r in hi]
    done = [x for x in rec if x is not None]
    fall = sum(r["d"] < 0 for r in hi)
    K = M.get("bfx_level") or {}
    k = K.get("place") or {}
    match = "" if not k.get("n") else (
        f"續訓前水準相同（前窗 ≥ {K['level']:.1f}）的段內對照 {k['n']} 個位置：平均 {k['mean']:+.3f}、5 百分位 {k['p05']:+.3f}、"
        f"最小 {k['min']:+.3f}；{sum(r['d'] <= k['p05'] for r in hi)}／{len(hi)} 個邊界低於這組對照的 5 百分位、"
        f"{sum(r['d'] < k['min'] for r in hi)}／{len(hi)} 個低於最小值。")
    return (f"* **place 的段邊界效應（§5.3.1）**：續訓前水準低的邊界 {desc(lo)}；水準高的邊界 {desc(hi)}。{match}"
            + (f"第 6 輪以前「place 沒有段邊界下降」只來自低水準的邊界；水準高時 {fall}／{len(hi)} 個邊界下降，方向與 randplace 相同，"
               "因此 place 的縮放也付出續訓代價（依續訓前水準分組是看到資料後才做的，邊界數少，只作描述）。"
               "F008 的受控試驗與協定建議只測了 randplace，place 是否改用 v3 沒有直接證據。"
               f"這會影響縮放曲線的讀法：place 的預算點離段起點 {'／'.join(f'{d:,d}' for d in dts)} 步"
               f"（{'／'.join(f'{m}×' for m in M['defaults']['mults'])}），而高水準邊界恢復到續訓前水準用了 "
               + ("／".join("段內未恢復" if x is None else f"{x:,d}" for x in rec)) + " 步"
               + (f"；8× 的 last@B 只在段起點後 {dts[-1]:,d} 步，{sum(x is None or x > dts[-1] for x in rec)}／{len(rec)} 個"
                  "高水準邊界此時還沒恢復，v1 會低估這一點。" if done else "。")
               if fall * 2 > len(hi) else "水準高時沒有一致的下降。"))


def old_comparable(N: dict, O: dict | None) -> str:
    """舊協定的邊界能否當對照：兩協定的前窗平均（續訓前水準）要重疊；且兩者續訓時都清空回放緩衝（QA 2026-12-23）。"""
    if not O or not O["rows"]:
        return "舊協定沒有邊界資料可對照。"
    bo = [sum(r["before"]) / len(r["before"]) for r in O["rows"]]
    hi = [r for r in N["rows"] if sum(r["before"]) / len(r["before"]) > max(bo)]
    if not hi:
        return "舊協定在相近的續訓前水準下沒有這種下降。"
    return (f"舊協定的 {len(bo)} 個邊界續訓前水準只有 {min(bo):.2f}–{max(bo):.2f}，本協定有 {len(hi)} 個邊界高於此範圍、"
            "沒有舊協定對照，且兩協定續訓時都清空回放緩衝，故不能由「舊協定沒有下降」歸因於 Adam／目標網路重設。")


def boundary2x2_text() -> str:
    """段邊界 2×2 受控分解（scripts/qa_t9_boundary.py；最佳化器與目標網路 × 回放緩衝）。"""
    p = ROOT / "docs" / "qa" / "data" / "2026-12-23_T602_boundary2x2.json"
    if not p.exists():
        return ""
    Q = json.loads(p.read_text())
    m, C = Q["mean"], Q["chains"]

    def per(k):
        return "／".join(f"{c['D'][k]:+.2f}" for c in C.values())

    def eff(k):
        return "／".join(f"{c[k]:+.2f}" for c in C.values())

    return (f"受控分解（[QA 2026-12-23](../qa/2026-12-23.md) §3.3：由 {Q['t0']:,d} 步的同一狀態各續訓 {Q['n_steps']:,d} 步，"
            f"{len(C)} 條鏈，續訓後 6 次評估平均 − 續訓前 2 次平均）：v1（選項 A）{per('v1')}、v2（選項 B，保留 Adam／目標網路）"
            f"{per('v2')}、只保留緩衝 {per('reset_buf')}、全部保留 {per('continuous')}；主效應：保留最佳化器 {eff('opt_effect')}"
            f"（平均 {m['opt_effect']:+.3f}）、保留緩衝 {eff('buf_effect')}（平均 {m['buf_effect']:+.3f}）→ "
            + ("選項 B 達到事先訂定的門檻（v2 − v1 在 3 條鏈都 ≥ +0.10）。" if Q["option_B_supported"] else
               "選項 B 未達事先訂定的門檻（v2 − v1 在 3 條鏈都 ≥ +0.10）"
               + ("，**下降來自清空回放緩衝，不是 Adam／目標網路重設**。" if min(c["buf_effect"] for c in C.values()) >= 0.10
                  else "。")))


def option_d_text() -> str:
    """選項 D（跨段另存最近 N 筆轉移）的受控試驗結果（scripts/qa_t9_boundary.py partial）。"""
    p = ROOT / "docs" / "qa" / "data" / "2026-12-23_T602_partial_buffer.json"
    if not p.exists():
        return ""
    Q = json.loads(p.read_text())
    return ("D v3＝v1＋跨段另存最近 N 筆線上轉移（float16；QA 受控試驗，相對 v1 的續訓後平均差 "
            + "、".join(f"N = {n:,d}：" + "／".join(f"{c['gain_vs_v1'][k]:+.2f}" for c in Q["chains"].values())
                       + f"（平均 {Q['mean_gain_vs_v1'][k]:+.3f}，{'達' if Q['effective'][k] else '未達'}門檻 +0.10）"
                       for k, n in Q["keep_last"].items()) + "，實作與採用見 ROADMAP F008）")


R8 = "2026-12-27"  # 第 8 輪起的報告文字（之前各輪的報告重新產生時逐字不變）


def f008c_text() -> str:
    """F008c 完成後的協定狀態（第 8 輪起）：v3 vs v1 整段比較的結果與待決事項。數字取自 F008c2 的 JSON。"""
    D = json.loads((DATA / "2026-12-26_F008c2.json").read_text())
    c, e, d = D["compare"]["segment"]["pooled"], D["compare"]["end"]["pooled"], D["compare"]["dip"]
    return (f"F008 已完成：由 {D['t0']:,d} 步起的整段比較（[F008c2](2026-12-26_F008c2.md)，3 條鏈、驗證集 200 情境），"
            f"v3（跨段另存最近 40 000 筆線上轉移）− v1 的段內平均差 {_dci(c)}、段末差 {_dci(e)}，續訓後的下降 v3 "
            f"{d['v3']['pooled']['diff']:+.3f}、v1 {d['v1']['pooled']['diff']:+.3f}；依訓練前訂定的門檻**建議 randplace 改用 v3，"
            f"由 Dof 決定**（剩 {D['remaining_rand']} 個 rand 段）。未收到指示，本輪維持 v1，先推進 place 三條鏈"
            "（F008 只比較了 randplace）；改用 v3 時 randplace 由 `models/f008c/` 的 966 000 步接續，本輪 v1 的 rand 段不列入 v3 的曲線，"
            "只作為 v1 的 4× 紀錄。")


def f008_text(tag: str) -> str:
    """F008a／F008b 之後的協定狀態（2026-12-25 起的報告；之前的報告重新產生時不變）。數字取自 F008b 的 JSON。"""
    if tag[:10] >= R8:
        return f008c_text()
    p = DATA / "2026-12-25_F008b.json"
    if tag[:10] < "2026-12-25" or not p.exists():
        return ""
    return ("選項 B（另存 Adam 動差與目標網路）與 C（Adam 暖機）處理的不是原因，已排除（QA 2026-12-23）；重新收集轉移（v3r）"
            "只補回部分下降、未達事先門檻（[F008a](2026-12-24_F008a.md)、[F008b](2026-12-25_F008b.md)）。"
            "剩下的候選是 v3（跨段另存最近 40 000 筆線上轉移），由 F008c 以一整段與 v1 比較後再向 Dof 提出建議；"
            "在那之前不需要決定，縮放曲線一律註明「每段續訓都付出邊界代價」。"
            "本輪已在段末另存三條 randplace 鏈的轉移，供 F008c 由同一起點開始。")


def protocol_decision(M: dict) -> str | None:
    """邊界效應反覆出現時，列出協定選項與 repo 大小（第 3 輪提出、決策交 Dof；未收到指示前依預設 A 維持 v1）。"""
    D = M.get("boundary_track", {}).get("dt0", {}).get("randplace", {})
    N, O = D.get("new"), D.get("old")
    co = M.get("ckpt_options")
    if not N or not co or N["n_below_p05"] * 2 <= N["n_boundaries"]:
        return None
    by = {}
    for r in N["rows"]:
        by.setdefault(r["t0"], []).append(r)
    per = "、".join(f"{t:,d}：d 平均 {sum(x['d'] for x in v) / len(v):+.3f}（前窗平均 "
                   f"{sum(sum(x['before']) / len(x['before']) for x in v) / len(v):.2f}）" for t, v in sorted(by.items()))
    rc = [ch["curve"] for n, ch in M["chains"].items() if n.startswith("rand") and "curve" in ch]
    b1 = M["protocol"]["randplace"]["B1"]
    at_b1 = [next(c["success_rate"] for c in cv if c["timesteps"] == b1) for cv in rc]
    last = [cv[-1] for cv in rc]
    P2 = (((M.get("budget_eval") or {}).get("tasks", {}).get("randplace") or {}).get("points") or {}).get("2")
    t2 = ""
    if P2 and P2.get("vs_prev"):
        pl = P2["vs_prev"]["last"]["pooled"]
        t2 = (f"200 情境的配對檢定（§5.4）：2× last@B 合併 {pl['rate_now']:.3f} vs 1× {pl['rate_prev']:.3f}"
              f"（McNemar p = {pl['p']:.3g}）。")
    mb = 1e6
    if f008_text(M["tag"]):
        ts = sorted({c["timesteps"] for c in last})
        return (f"* **協定**：本輪維持 v1（清空緩衝）。本協定 {N['n_below_p05']}／{N['n_boundaries']} 個邊界低於段內對照 5 百分位；"
                f"各邊界 {per}。rand 三鏈最後一次評估（{'／'.join(f'{t:,d}' for t in ts)} 步）平均 "
                f"{sum(c['success_rate'] for c in last) / len(last):.3f}、1×（{b1:,d} 步）{sum(at_b1) / len(at_b1):.3f}"
                "（評估集單次標準誤約 ±0.07，未檢定）。" + f008_text(M["tag"]))
    return (f"* **協定決策（第 3 輪提出，待 Dof；未收到指示，本輪依預設 A）**：本協定 {N['n_below_p05']}／{N['n_boundaries']} "
            f"個邊界低於段內對照 5 百分位（舊協定 {O['n_below_p05'] if O else 0}／{O['n_boundaries'] if O else 0}）；"
            f"各邊界 {per}。rand 三鏈最後一次評估（{last[0]['timesteps']:,d} 步）平均 "
            f"{sum(c['success_rate'] for c in last) / len(last):.3f}、1×（{b1:,d} 步）{sum(at_b1) / len(at_b1):.3f}"
            "（評估集單次標準誤約 ±0.07，未檢定）；" + t2 +
            "若每段都付出續訓代價，2×–8× 的縮放會低估連續訓練。選項："
            "A 維持 v1（預設；縮放曲線註明每段續訓的代價）；"
            f"B v2＝checkpoint 另存 Adam 動差與 critic_target（每段 {co['v2_est_bytes'] / mb:.2f} MB vs 目前 "
            f"{co['v1_file_bytes'] / mb:.2f} MB，剩 {co['remaining_sessions']} 段 git 歷史約 "
            f"{co['v2_remaining_est_bytes'] / mb:.0f} MB vs {co['v1_remaining_bytes'] / mb:.0f} MB），自下一段起切換"
            "（已到的預算點不受影響，但之後的點與之前的點不再是同一協定）；"
            "C v1＋Adam 暖機 2 000 步（大小不變；第 2 輪診斷只在 1／2 條鏈有效）"
            + (f"；{option_d_text()}。QA 2026-12-23 的 2×2 分解顯示 B 只保留最佳化器與目標網路、不能消除下降（§8 段邊界效應追蹤）。"
               if option_d_text() else "。"))


def budget_section(M: dict, w) -> None:
    E = M.get("budget_eval")
    if not E or not E["tasks"]:
        return
    w("### 5.4 預算點的 200 情境測試評估（T207 測試情境）\n")
    w(f"評估情境＝T207 的 200 個測試種子 {E['test_seeds']}（randplace 開 DR，同 `compare.make`），指標同 T207a"
      "（`compare.run_compare_episode`：週期＝首次成功時間、精度＝最終物件中心與目標水平距離、能耗＝成功前 ∫|τ·q̇|dt，"
      "皆只計成功回合；力矩使用率＝回合最大 |τ|/τ_max 的平均）。舊 1× 模型與腳本基準取 T207a JSON 的逐回合紀錄，"
      f"同情境配對（McNemar 精確檢定）。numpy {E['numpy']}；每個模型 200 回合評估約 "
      f"{sum(j['episode_wall_s'] for j in E['jobs'].values()) / len(E['jobs']):.0f} s（單核，逐回合 wall 加總，"
      f"{len(E['jobs'])} 個模型 4 行程平行；逐回合結果快取於 data/t602_eval/，不入庫）。\n")
    pc = E.get("pipeline_check") or {}
    if pc:
        same = sum(v["same"] for v in pc.values())
        tot = sum(v["n"] for v in pc.values())
        each = ", ".join(f"`{k}` {v['same']}/{v['n']}" for k, v in pc.items())
        w(f"**管線檢查**：舊 1× 模型只取 actor 權重、經本評估管線（`budget.eval_actor`）重評，與 T207a 逐回合紀錄"
          f"（牆鐘欄位除外）{same}/{tot} 回合完全相同（{each}）"
          "→ 新舊差異只來自訓練，不來自評估。\n")
    pv = E.get("prev_check")
    if pv and pv["n"]:
        each = "、".join(f"`{k}` {v['same']}/{v['n']}" for k, v in pv["items"].items())
        w(f"**跨容器重評**：同一批快照在本輪新容器重評（逐回合快取不入庫，本容器從空快取重算），與前一輪 "
          f"[{pv['prev_tag']}](data/{pv['prev_tag']}.json)（numpy {pv['prev_numpy']}）逐回合成敗 {pv['same']}/{pv['n']} 相同"
          f"（{each}）。\n")
    for task in ("randplace", "place"):
        T = E["tasks"].get(task)
        if not T:
            continue
        sc = T["scripted"]
        for m, P in T["points"].items():
            w(f"#### {TASK_LAB[task]}，{m}× 預算點\n")
            w("| 鏈 | 模型 | 訓練步數（選到） | 累計核·時 | 成功（Wilson 95 %） | vs 舊同種子 McNemar：舊成新敗／舊敗新成，p | "
              "週期均值（s） | 精度均值（mm） | 能耗均值（J） | 力矩使用率 |")
            w("|---|---|---:|---:|---|---|---:|---:|---:|---:|")
            for n, ch in P["chains"].items():
                o = T["old"].get(n)
                if o:
                    st = (f"{o['best_steps']:,d}（共 {o['train_steps']:,d}）" if "train_steps" in o else "—")
                    w(f"| {n} | 舊 1× `{o['model']}`（T207a） | {st} | — | {wil(o)} | — | {f(o['t_cycle_mean'], 3)} | "
                      f"{f(o['acc_mm_mean'], 2)} | {f(o['E_cycle_mean'], 2)} | {f(o['tau_max_mean'], 3)} |")
                for kind, lab in (("best", "best≤B"), ("last", "last@B")):
                    r = ch[kind]
                    vo = r.get("vs_old")
                    vs = "—" if not vo else f"{vo['n10']}／{vo['n01']}，p = {vo['p']:.3g}"
                    w(f"| {n} | T602 {lab} | {r['timesteps']:,d} | {ch['core_h']:.2f} | {wil(r)} | {vs} | "
                      f"{f(r['t_cycle_mean'], 3)} | {f(r['acc_mm_mean'], 2)} | {f(r['E_cycle_mean'], 2)} | "
                      f"{f(r['tau_max_mean'], 3)} |")
            w(f"| — | 腳本基準（T207a） | — | — | {wil(sc)} | — | {f(sc['t_cycle_mean'], 3)} | "
              f"{f(sc['acc_mm_mean'], 2)} | {f(sc['E_cycle_mean'], 2)} | {f(sc['tau_max_mean'], 3)} |")
            w("")
            names = list(P["chains"])
            olds = [T["old"][n] for n in names if n in T["old"]]
            w(f"種子間（{len(names)} 種子：平均 ± 標準差 [t 95 % 區間]）：\n")
            n_old = [n for n in names if n in T["old"]]
            w("| 指標 | T602 best≤B | T602 last@B | 舊 1×（T207a，"
              + ("同種子" if len(n_old) == len(names) else f"只有 {'、'.join(n_old)}") + "） | 腳本基準 |")
            w("|---|---|---|---|---:|")
            from sixaxis.stats import seed_summary

            labs = {"success_rate": ("成功率", 3), "collision_rate": ("碰撞率", 3), "t_cycle_mean": ("週期均值（s）", 3),
                    "acc_mm_mean": ("精度均值（mm）", 2), "E_cycle_mean": ("能耗均值（J）", 2),
                    "tau_max_mean": ("力矩使用率", 3)}
            for key, (lab, nd) in labs.items():
                ov = "—" if not olds else ss(seed_summary([o[key] for o in olds]), nd)
                w(f"| {lab} | {ss(P['group']['best'][key], nd)} | {ss(P['group']['last'][key], nd)} | {ov} | "
                  f"{f(sc[key], nd)} |")
            w("")
            for kind, lab in (("best", "best≤B"), ("last", "last@B")):
                pl = P["pooled"][kind]
                line = (f"* {lab}：合併 {pl['n']} 回合成功率 {pl['rate']:.3f}（Wilson [{pl['wilson'][0]:.3f}, "
                        f"{pl['wilson'][1]:.3f}]）")
                vo = P["vs_old"].get(kind)
                if vo:
                    pm = vo["pooled_mcnemar"]
                    line += (f"；與舊 1× 同種子同情境配對（{len(vo['chains'])} 種子 × 200）：舊 {vo['old_rate']:.3f} → 新 "
                             f"{vo['new_rate']:.3f}，舊成新敗 {pm['n10']}、舊敗新成 {pm['n01']}，McNemar p = {pm['p']:.3g}；"
                             f"逐種子差 {ss(vo['diff'], 3)}")
                vs = [P["chains"][n][kind]["vs_scripted"] for n in names]
                line += ("；vs 腳本 McNemar p "
                         + "／".join(f"{v['mcnemar']['p']:.2g}" for v in vs)
                         + "，兩者皆成功情境的週期比（RL／腳本）"
                         + "／".join(f(v["t_cycle"]["ratio_of_means"], 2) for v in vs)
                         + "、能耗比 " + "／".join(f(v["E_cycle"]["ratio_of_means"], 2) for v in vs) + "。")
                w(line)
            bl = P.get("best_vs_last")
            if bl:
                w(f"* best≤B vs last@B（同情境配對，合併）：best 成 last 敗 {bl['n10']}、best 敗 last 成 {bl['n01']}，"
                  f"McNemar p = {bl['p']:.3g}——以 50 回合評估集挑選的 best 在 200 個測試情境上沒有優勢。"
                  if bl["n01"] >= bl["n10"] else
                  f"* best≤B vs last@B（同情境配對，合併）：best 成 last 敗 {bl['n10']}、best 敗 last 成 {bl['n01']}，"
                  f"McNemar p = {bl['p']:.3g}。")
            w("")
            vp = P.get("vs_prev")
            if vp:
                pm_ = vp["prev_mult"]
                w(f"**縮放的配對檢定**：與同鏈 {pm_}× 快照在同一批 200 情境的逐回合配對（`budget.scaling_pairs`；"
                  f"前成後敗＝{pm_}× 成功、{m}× 失敗）。\n")
                w(f"| 鏈 | 快照 | {pm_}× 成功率 | {m}× 成功率 | 前成後敗 | 前敗後成 | McNemar p |")
                w("|---|---|---:|---:|---:|---:|---:|")
                for kind, lab in (("best", "best≤B"), ("last", "last@B")):
                    sp = vp[kind]
                    for n, v in sp["per_chain"].items():
                        w(f"| {n} | {lab} | {v['rate_prev']:.3f} | {v['rate_now']:.3f} | {v['n10']} | {v['n01']} | "
                          f"{v['p']:.3g} |")
                    pl = sp["pooled"]
                    w(f"| 合併（{pl['n']} 回合） | {lab} | {pl['rate_prev']:.3f} | {pl['rate_now']:.3f} | {pl['n10']} | "
                      f"{pl['n01']} | {pl['p']:.3g} |")
                w("")
                sb = same_best(P, T)
                if sb:
                    w(f"{'、'.join(f'{n}（{t:,d} 步）' for n, t in sb)} 的 best≤{m}× 與 best≤{pm_}× 是同一個快照"
                      "（評估集最佳仍在前一個預算點以前），配對差異為 0。\n")
                labs2 = {"success_rate": ("成功率", 3), "collision_rate": ("碰撞率", 3),
                         "t_cycle_mean": ("週期均值（s）", 3), "acc_mm_mean": ("精度均值（mm）", 2),
                         "E_cycle_mean": ("能耗均值（J）", 2), "tau_max_mean": ("力矩使用率", 3)}
                w(f"逐種子差（{m}× − {pm_}×；平均 ± 標準差 [t 95 % 區間]，週期／精度／能耗只計各自的成功回合）：\n")
                w("| 指標 | best≤B | last@B |")
                w("|---|---|---|")
                for key, (lab, nd) in labs2.items():
                    a = vp["best"]["metric_diff"].get(key)
                    b = vp["last"]["metric_diff"].get(key)
                    w(f"| {lab} | {'—' if a is None else ss(a, nd)} | {'—' if b is None else ss(b, nd)} |")
                w("")
    eq_section(E, M, w)
    seg_section(E, M, w)
    scaling_section(M, w)


def eq_section(E: dict, M: dict, w) -> None:
    """等步數對照（第 5 輪起）：T207 舊模型的訓練步數不在預算點上時，以 checkpoint 步數 ≈ 舊模型訓練步數的快照比較。"""
    Q = E.get("equal_step") or {}
    if not Q:
        return
    w("#### 等步數對照（T207 舊模型的訓練步數不在預算點上）\n")
    w("預算點以 B₁＝舊模型訓練步數的平均定義，但個別舊模型不一定在 1×：checkpoint 步數與同種子舊模型訓練步數相差 ≤ 2 % 時"
      "（`budget.save_eqold`，checkpoint 下一段會被覆寫，故當輪另存只含 actor 的快照 `models/t602/<鏈>_eqold_{last,best}.pt`），"
      "以 last@t（checkpoint）與 best≤t（與舊模型的 `_best.zip` 同一選法）和舊模型同情境配對——同種子、同步數，只差訓練協定。\n")
    w("| 鏈 | 模型 | 訓練步數（選到） | 成功（Wilson 95 %） | vs 舊模型：舊成新敗／舊敗新成，p | vs 同鏈 1× 快照：前成後敗／前敗後成，p | "
      "週期均值（s） | 精度均值（mm） | 能耗均值（J） | 力矩使用率 |")
    w("|---|---|---:|---|---|---|---:|---:|---:|---:|")
    for n, r in Q.items():
        o, mt = r["old"], r["meta"]
        w(f"| {n} | 舊 `{o['model']}`（T207a） | {o['best_steps']:,d}（共 {o['train_steps']:,d}） | {wil(o)} | — | — | "
          f"{f(o['t_cycle_mean'], 3)} | {f(o['acc_mm_mean'], 2)} | {f(o['E_cycle_mean'], 2)} | {f(o['tau_max_mean'], 3)} |")
        for kind, lab in (("best", "best≤t"), ("last", "last@t")):
            c = r[kind]
            vo, vb = c["vs_old"], c.get("vs_b1")
            sb = "—" if not vb else f"{vb['n10']}／{vb['n01']}，p = {vb['p']:.3g}（1× {vb['rate_b1']:.3f}）"
            st = f"{c['timesteps']:,d}" + (f"（共 {mt['timesteps']:,d}）" if kind == "best" else "")
            w(f"| {n} | T602 {lab} | {st} | {wil(c)} | {vo['n10']}／{vo['n01']}，p = {vo['p']:.3g} | {sb} | "
              f"{f(c['t_cycle_mean'], 3)} | {f(c['acc_mm_mean'], 2)} | {f(c['E_cycle_mean'], 2)} | "
              f"{f(c['tau_max_mean'], 3)} |")
    w("")
    for n, r in Q.items():
        for kind, lab in (("best", "best≤t"), ("last", "last@t")):
            v = r[kind]["vs_scripted"]
            w(f"* {n} {lab}：vs 腳本 McNemar p = {v['mcnemar']['p']:.2g}，兩者皆成功情境（{v['n_both']}）的週期比（RL／腳本）"
              f"{f(v['t_cycle']['ratio_of_means'], 2)}、放置誤差比 {f(v['acc_mm']['ratio_of_means'], 1)}、"
              f"能耗比 {f(v['E_cycle']['ratio_of_means'], 2)}。")
    w("")


NEAR = 30_000  # 段末點與前一預算點相差 ≤ NEAR 步：短距離波動，不當成縮放點


def seg_groups(E: dict, task: str | None = None, t: int | None = None) -> list[dict]:
    """≥ 2 條鏈的段末評估組（`t602_report.seg_end`）；可限定任務與步數。"""
    return [g for g in (E.get("seg_end") or {}).values() if len(g["chains"]) > 1
            and task in (None, g["task"]) and t in (None, g["t"])]


def seg_section(E: dict, M: dict, w) -> None:
    """段末評估（第 6 輪起）：checkpoint 的 last@t 對同鏈最高預算點 last@B。"""
    S = E.get("seg_end") or {}
    pc = M.get("prev_ckpt")
    if not S:
        return
    w("#### 段末評估：checkpoint 對同鏈最高預算點（同情境配對）\n")
    w("預算點之間相隔數段，段末的 checkpoint（last@t）可先在同一批 200 情境評估，並與同鏈最高預算點的 last@B 逐回合配對"
      "（`t602_report.seg_end`）。比較方式在看到本輪結果前訂定：主要量＝各任務合併的 McNemar 與配對差 95 % 區間，"
      f"{len(S)} 個比較做 Holm 校正；只看 last，不看 best（best 是 50 回合評估集的挑選結果）。"
      "checkpoint 會被下一段覆寫，資料檔記錄其 SHA-256，可由本報告的 commit 取回。"
      + ("本輪的主要比較只有 1 個（place 1× → 2× 的 last@B，見上），段末評估是次要比較；"
         + "、".join(f"{n}（{x['timesteps']:,d} 步）" for n, x in pc["chains"].items()) + " 的 checkpoint 已被本輪覆寫，"
         + f"由 commit `{pc['rev']}` 取回（`t602_report.prev_ckpts`）。" if pc else "") + "\n")
    adj = holm([g["vs_prev"]["pooled"]["p"] for g in S.values()])
    for g, pa in zip(S.values(), adj):
        b1 = M["protocol"][g["task"]]["B1"]
        w(f"**{TASK_LAB[g['task']]}：{g['t']:,d} 步（{g['t'] / b1:.2f}×）vs {g['prev_mult']}×（{g['prev_t']:,d} 步）**\n")
        w(f"| 鏈 | 累計核·時 | {g['prev_mult']}× last@B | last@t（Wilson 95 %） | 前成後敗 | 前敗後成 | McNemar p | "
          "週期均值（s） | 精度均值（mm） | 能耗均值（J） | 力矩使用率 |")
        w("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for n, r in g["chains"].items():
            v = g["vs_prev"]["per_chain"][n]
            w(f"| {n} | {r['core_h']:.2f} | {v['rate_prev']:.3f} | {wil(r)} | {v['n10']} | {v['n01']} | {v['p']:.3g} | "
              f"{f(r['t_cycle_mean'], 3)} | {f(r['acc_mm_mean'], 2)} | {f(r['E_cycle_mean'], 2)} | "
              f"{f(r['tau_max_mean'], 3)} |")
        pl = g["vs_prev"]["pooled"]
        w(f"| 合併（{pl['n']} 回合） | — | {pl['rate_prev']:.3f} | {pl['rate_now']:.3f} | {pl['n10']} | {pl['n01']} | "
          f"{pl['p']:.3g}（Holm {pa:.3g}） | — | — | — | — |")
        w("")
        w(f"* 合併配對差 {_dci(paired_diff_ci(pl['n10'], pl['n01'], pl['n']))}（95 % 區間只含情境抽樣誤差）；"
          f"逐種子差 {ss(g['vs_prev']['diff'], 3)}。")
        sb = M["protocol"][g["task"]]["session_bounds"]
        da, db = (x - max(a for a, b in sb if a < x) for x in (g["prev_t"], g["t"]))
        w(f"* 兩點離各自最近的段邊界 {da:,d} 與 {db:,d} 步"
          + ("（同為段末，邊界效應的位置相同）。" if da == db else
             "（位置不同；v1 每段開始清空緩衝，差異含段內位置的影響，不全是總步數的作用）。"))
        if g["t"] - g["prev_t"] <= NEAR:
            w(f"* 兩點只差 {g['t'] - g['prev_t']:,d} 步、在同一段內：這一組量的是短距離的波動，不當成新的縮放點。")
        vs = [r["vs_scripted"] for r in g["chains"].values()]
        w("* vs 腳本：McNemar p " + "／".join(f"{v['mcnemar']['p']:.2g}" for v in vs)
          + "；兩者皆成功情境的週期比（RL／腳本）" + "／".join(f(v["t_cycle"]["ratio_of_means"], 2) for v in vs)
          + "、放置誤差比 " + "／".join(f(v["acc_mm"]["ratio_of_means"], 1) for v in vs) + "。")
        w("")


def scaling_section(M: dict, w) -> None:
    """縮放曲線（第 8 輪起）：各輪量過的 last 策略依步數彙整（`t602_report.scaling_curve`）。"""
    S = M.get("scaling")
    if not S:
        return
    w("#### 縮放曲線（累計：預算點 last@B＋段末 last@t）\n")
    w("同一批 200 情境、同一評估管線；段末 checkpoint 已被覆寫的較早點取自當輪 JSON。成功率與其他指標為各鏈平均 ± 標準差；"
      "「離段邊界」＝距該段開始的步數（v1 每段開始清空緩衝，段內位置影響成功率，不同位置的點不能只用總步數解釋）。"
      "鏈數 < 3 的點只供參考，圖中粗線只連 3 條鏈齊全的點。\n")
    for task in ("randplace", "place"):
        if task not in S:
            continue
        sc = M["budget_eval"]["tasks"][task]["scripted"]
        w(f"**{TASK_LAB[task]}**（腳本：成功率 {sc['success_rate']:.3f}、放置誤差 {sc['acc_mm_mean']:.2f} mm、"
          f"週期 {sc['t_cycle_mean']:.3f} s、能耗 {sc['E_cycle_mean']:.2f} J）\n")
        w("| 步數 | B₁ 倍數 | 點 | 離段邊界 | 鏈數 | 核·時／鏈 | 成功率 | t 95 % 區間 | 放置誤差（mm） | 週期（s） | 能耗（J） |")
        w("|---:|---:|---|---:|---:|---:|---|---|---:|---:|---:|")
        for r in S[task]:
            g = r["group"]
            ci = g["success_rate"]["ci"]
            w(f"| {r['t']:,d} | {r['mult']:.2f} | {r['kind']}"
              + (f"（[{r['src']}]({r['src']}.md)）" if r["src"] != M["tag"] else "")
              + f" | {r['dt']:,d} | {len(r['chains'])} | {g['core_h']['mean']:.2f} | {_pm(g['success_rate'])} | "
              + ("—" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]")
              + f" | {_pm(g['acc_mm_mean'], 2)} | {_pm(g['t_cycle_mean'])} | {_pm(g['E_cycle_mean'], 2)} |")
        w("")


def seed_ci_text(d: dict) -> str:
    """逐種子差的 t 區間：McNemar 只含情境抽樣誤差，推論到其他訓練種子要看這個區間。"""
    if d.get("ci") is None:
        return ""
    if d["std"] < 1e-9:  # 各鏈的差恰好相同：t 區間寬度為 0，沒有推論意義
        return f"；{d['n_seeds']} 條鏈的差恰好相同，種子間 t 區間退化為一點，不能據此推論到其他訓練種子"
    lo, hi = d["ci"]
    return (f"；種子間 t 95 % 區間 [{lo:+.3f}, {hi:+.3f}]"
            + ("，含 0：結論限於這幾條鏈，推論到其他訓練種子的證據不足" if lo <= 0 <= hi else "，不含 0"))


def seg_conclusion(E: dict, M: dict) -> list[str]:
    S = E.get("seg_end") or {}
    out = []
    adj = holm([g["vs_prev"]["pooled"]["p"] for g in S.values()])
    for g, pa in zip(S.values(), adj):
        b1 = M["protocol"][g["task"]]["B1"]
        pl, sc = g["vs_prev"]["pooled"], E["tasks"][g["task"]]["scripted"]
        up = pl["rate_now"] > pl["rate_prev"]
        vs = [r["vs_scripted"] for r in g["chains"].values()]
        pmax = max(v["mcnemar"]["p"] for v in vs)
        acc = [v["acc_mm"]["ratio_of_means"] for v in vs]
        rates = [r["success_rate"] for r in g["chains"].values()]
        dif = [v["rate_now"] - v["rate_prev"] for v in g["vs_prev"]["per_chain"].values()]
        same_dir = all(d > 0 for d in dif) or all(d < 0 for d in dif)
        out.append(
            f"* **{TASK_LAB[g['task']]} {g['t'] / b1:.2f}×（段末 {g['t']:,d} 步，{len(g['chains'])} 種子）**：last@t "
            f"{_pm(g['group']['success_rate'])}；與同鏈 {g['prev_mult']}× last@B 同情境配對 {pl['rate_prev']:.3f} → "
            f"{pl['rate_now']:.3f}（前成後敗 {pl['n10']}、前敗後成 {pl['n01']}，McNemar p = {pl['p']:.3g}、"
            f"Holm 校正後 {pa:.3g}，{_sig(pa, up)}；配對差 {_dci(paired_diff_ci(pl['n10'], pl['n01'], pl['n']))}；逐鏈差 "
            + "／".join(f"{d:+.3f}" for d in dif) + ("，三條鏈方向一致" if same_dir and len(dif) == 3 else
                                                     "" if same_dir else "，方向不一致")
            + seed_ci_text(g["vs_prev"]["diff"]) + f"）。對腳本（{sc['k']}/{sc['n']}）"
            + (f"仍皆顯著較低（{min(rates):.3f}–{max(rates):.3f}，McNemar p ≤ {pmax:.2g}）"
               if pmax < 0.05 and max(rates) < sc["success_rate"] else
               f"並非皆顯著較低（{min(rates):.3f}–{max(rates):.3f}，McNemar p 最大 {pmax:.2g}）")
            + f"，兩者皆成功情境的放置誤差為腳本的 {min(acc):.1f}–{max(acc):.1f} 倍。"
            + (f"兩點在同一段內、只差 {g['t'] - g['prev_t']:,d} 步，是短距離波動的參考，不是縮放點。"
               if g["t"] - g["prev_t"] <= NEAR else "")
            + (f"只有 {len(g['chains'])} 條鏈，暫定。" if len(g["chains"]) < 3 else ""))
    return out


def prediction_section(M: dict, w) -> None:
    """QA 2026-12-23 的 v1 分支對本鏈第 5 段的預測檢查。"""
    Q = M.get("prediction_check")
    if not Q or not Q["n"]:
        return
    w("#### 5.3.2 預測檢查：QA 的續訓分支 vs 第 5 段\n")
    w(f"[QA 2026-12-23](../qa/2026-12-23.md) 由 {Q['t0']:,d} 步的 checkpoint 以 v1 續訓 20,000 步；本輪第 5 段由同一 checkpoint、"
      "同一種子 σ 開始，共同評估步數上的成功率與平均回報應逐位元相同（預測值在本輪執行前已記於 PROGRESS）。\n")
    w("| 鏈 | 步數 | 預測成功率 | 本輪成功率 | 預測平均回報 | 本輪平均回報 | 相同 |")
    w("|---|---:|---:|---:|---:|---:|---|")
    for r in Q["rows"]:
        w(f"| {r['chain']} | {r['t']:,d} | {r['pred_succ']:.2f} | {r['now_succ']:.2f} | {r['pred_ret']:.3f} | "
          f"{r['now_ret']:.3f} | {'是' if r['same'] else '**否**'} |")
    w("")
    w(f"{Q['same']}/{Q['n']} 點完全相同" + ("：QA 的 2×2 分解與 F008a／F008b 的 v1 對照就是 T602 實際走過的軌跡。\n"
                                    if Q["same"] == Q["n"] else "，有差異的點須查明原因。\n"))


VAR_LAB = {"reset": "reset（v1：動差歸零後立即以 lr 3e-4 更新）",
           "adam_warm": "adam_warm（前 2 000 步 lr = 0，只累積動差）",
           "lr_warmup": "lr_warmup（前 5 000 步 lr 由 0 線性升到 3e-4）",
           "critic_first": "critic_first（前 5 000 步只更新 critic）"}


def diagnostic_section(tag: str, w) -> dict | None:
    """段邊界受控診斷（scripts/t602_boundary.py 的 JSON 存在時）。"""
    p = DATA / f"{tag}_boundary.json"
    if not p.exists():
        return None
    D = json.loads(p.read_text())
    w("### 5.5 段邊界受控診斷（`scripts/t602_boundary.py`）\n")
    w(f"由第 0 段結束的 checkpoint（git {D['src_commit']}，t = {D['t0']:,d}）接續 {D['n_steps']:,d} 步，"
      "只改續訓後的學習率時程，其餘與 `budget.run_session` 第 1 段（v1）相同（σ、示範重填、權重載入）。"
      "評估集 5000–5049（50 回合）。\n")
    for name, Cc in D["chains"].items():
        rep = Cc["repro_reset_vs_round2"]
        ok = all(r["same"] for r in rep)
        w(f"**{name}**（續訓前最後一次評估 t = {Cc['before_t']:,d}：{Cc['before']:.2f}；舊協定 `{Cc['old_model']}` "
          + (f"在 t = {Cc['old_boundary']['t0']:,d} 續訓前 {Cc['old_boundary']['before']:.2f}，+10 000 步 "
             f"{Cc['old_boundary']['after'][0][1]:.2f}、+20 000 步 {Cc['old_boundary']['after'][1][1]:.2f}"
             if Cc.get("old_boundary") and len(Cc["old_boundary"]["after"]) > 1 else "")
          + f"）；reset 變體與第 2 輪紀錄在 {', '.join(format(r['t'], ',d') for r in rep)} 的評估"
          + ("逐位元相同" if ok else "**不同**") + "。\n")
        w("| 變體 | " + " | ".join(f"+{t:,d}" for t in D["eval_at"]) + " | 平均（+4,000 起） | 最低 |")
        w("|---|" + "---:|" * (len(D["eval_at"]) + 2))
        for v in D["variants"]:
            if v not in Cc["runs"]:
                continue
            cv = {c["dt"]: c["success_rate"] for c in Cc["runs"][v]["curve"]}
            w(f"| {VAR_LAB.get(v, v)} | " + " | ".join(f"{cv[t]:.2f}" for t in D["eval_at"])
              + f" | {diag_means(D, name, v):.3f} | {Cc['min_after'][v]:.2f} |")
        w("")
    w(f"![{D['figure']}](../media/{D['figure']})\n")
    return D


DIAG_MARGIN = 0.10  # 採用門檻：暖機變體在兩條鏈的續訓後平均（+4 000 起）都須高出 reset 至少此值（rand_s2 跑完前訂定）


def diag_means(D: dict, name: str, v: str) -> float:
    """續訓後 +4 000 步起的評估平均（adam_warm 在 +2 000 時權重尚未改變，不計）。"""
    return float(sum(c["success_rate"] for c in D["chains"][name]["runs"][v]["curve"] if c["dt"] >= 4000)
                 / sum(1 for c in D["chains"][name]["runs"][v]["curve"] if c["dt"] >= 4000))


def boundary_limit(C: dict, D: dict) -> str:
    drops = []
    for n, ch in C.items():
        for b in ch.get("boundaries", []):
            if b["after"] and min(a[1] for a in b["after"]) <= b["before"] - 0.2:
                drops.append(f"{n} {b['before']:.2f} → {'／'.join(f'{a[1]:.2f}' for a in b['after'])}")
    gaps = {n: diag_means(D, n, "adam_warm") - diag_means(D, n, "reset") for n in D["chains"]
            if {"adam_warm", "reset"} <= set(D["chains"][n]["runs"])}
    adopt = bool(gaps) and all(g >= DIAG_MARGIN for g in gaps.values())
    vol = []
    for n, ch in C.items():
        o = ch.get("old")
        if o:
            first = [c for c in o["old_curve"] if c[0] <= o["old_first_session_end"]]
            if len(first) >= 2 and first[-2][1] - first[-1][1] >= 0.2:
                vol.append(f"`{o['old_model']}` 在第一段內 {first[-1][0] - first[-2][0]:,d} 步由 "
                           f"{first[-2][1]:.2f} 掉到 {first[-1][1]:.2f}")
    txt = ("* **段邊界的暫時崩落**：本協定續訓後（評估集成功率，續訓前 → +2,000／+12,000 步）"
           + ("、".join(drops) if drops else "無明顯崩落")
           + "（§5.3），之後在同一段內恢復。受控診斷（§5.5）："
           + "；".join(f"{n} 暖機（adam_warm）− reset 的續訓後平均（+4 000 步起）= {g:+.3f}" for n, g in gaps.items())
           + f"。採用門檻是兩條鏈都 ≥ {DIAG_MARGIN:.2f}（在 rand_s2 跑完前訂定，當時已看到 rand_s0 全部與 rand_s2 前 3–4 次評估，"
           "非完全預先登錄），"
           + ("達到 → 改協定。" if adopt else
              "未達到 → **不改協定**（暖機只在其中一條鏈有效，可能只是個案；續訓前後的差異無法與單點評估的波動區分）。"))
    if vol:
        txt += "單點評估本身極不穩定：" + "；".join(vol) + "（同一段內、無任何重設）。"
    txt += ("之後各段的邊界效應以段內評估平均追蹤；最終比較以預算點的 200 情境測試為準"
            "（1× 已顯示與舊協定無顯著差異，§5.4）。")
    return txt


def speed_limit(C: dict, r: dict) -> str:
    """randplace 段的牆鐘與硬體：本輪（最近一次執行）vs 之前各輪（每步時間不含評估）。"""
    ss = [s for n, ch in C.items() if n.startswith("rand") for s in ch.get("sessions", [])]
    starts = sorted({s["started_utc"] for s in ss})
    if not starts:
        return ""
    now = [s for s in ss if s["started_utc"][:13] >= starts[-1][:13]]
    prev = [s for s in ss if s not in now]

    def rng(xs, k=1.0, nd=1):
        lo, hi = f"{min(xs) * k:.{nd}f}", f"{max(xs) * k:.{nd}f}"
        return lo if lo == hi else f"{lo}–{hi}"

    txt = (f"* randplace 一段（{ss[0]['t1'] - ss[0]['t0']:,d} 步，另含 13–14 次評估與示範收集）全部段平均 "
           f"{r['session_wall_mean_s'] / 60:.1f} 分鐘（不含評估每步 {r['step_ms_mean']:.2f} ms）。")
    if prev:
        cn, cp = sorted({s["cpu"] for s in now}), sorted({s["cpu"] for s in prev})
        ratio = (sum(s["step_ms"] for s in now) / len(now)) / (sum(s["step_ms"] for s in prev) / len(prev))
        txt += (f"本輪容器（{'、'.join(cn)}）每步 {rng([s['step_ms'] for s in now], nd=2)} ms、一段 "
                f"{rng([s['wall_s'] for s in now], 1 / 60)} 分鐘，為之前各輪（{'、'.join(cp)}；"
                f"{rng([s['step_ms'] for s in prev], nd=2)} ms、{rng([s['wall_s'] for s in prev], 1 / 60)} 分鐘）"
                f"的 {ratio:.2f} 倍")
    over = max(s["wall_s"] for s in now) / 60 > 40
    txt += ("，超過 40 分鐘的單次訓練上限" if over else "") + "；段長以步數定義、是協定的一部分（中途切段會改變結果），" \
        "故維持不變並如實記錄（結果與硬體速度無關：第 0 段跨容器逐點重現）。"
    return txt


def _pm(d: dict, n: int = 3) -> str:
    """種子彙總的「平均 ± 標準差」（單一種子只有平均；標準差 0＝各種子相同）。"""
    if d["std"] is None:
        return f"{d['mean']:.{n}f}"
    if d["std"] < 1e-9:
        return f"{d['mean']:.{n}f}（{d['n_seeds']} 種子相同）"
    return f"{d['mean']:.{n}f} ± {d['std']:.{n}f}"


def _dci(ci: dict) -> str:
    """配對成功率差與 95 % 區間（`stats.paired_diff_ci`）。"""
    return f"{ci['diff']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}]"


def _sig(p: float, up: bool) -> str:
    return ("顯著提升" if up else "顯著下降") if p < 0.05 else "統計上無法區分"


def pooled_ci(v: dict, P: dict) -> dict:
    """`vs_old` 合併配對（各鏈情境串接）的成功率差區間。"""
    pm = v["pooled_mcnemar"]
    return paired_diff_ci(pm["n10"], pm["n01"], sum(P["chains"][c]["best"]["n"] for c in v["chains"]))


def same_best(P: dict, T: dict) -> list[tuple[str, int]]:
    """best≤B 在前一個預算點與這一點選到同一個快照（評估集最佳仍在前一點以前）的鏈與其步數。"""
    vp = P.get("vs_prev")
    Q = T["points"].get(str(vp["prev_mult"])) if vp else None
    if not Q:
        return []
    return [(n, c["best"]["timesteps"]) for n, c in P["chains"].items()
            if n in Q["chains"] and Q["chains"][n]["best"]["timesteps"] == c["best"]["timesteps"]]


def scaling_conclusion(task: str, m: str, P: dict, T: dict, ci: bool = False, sb_: list | None = None) -> str | None:
    """m×（m > 1）：與同鏈前一個預算點的同情境配對（縮放的主要檢定）＋與 T207 舊 1× 的比較。ci、sb_（段界）：另列種子間 t 區間與兩點的段內位置（第 8 輪起）。"""
    vp = P.get("vs_prev")
    if not vp:
        return None
    g = P["group"]
    parts = []
    for kind, lab in (("best", "best≤B"), ("last", "last@B")):
        sp = vp[kind]
        pl = sp["pooled"]
        parts.append(f"{lab} {pl['rate_prev']:.3f} → {pl['rate_now']:.3f}（前成後敗 {pl['n10']}、前敗後成 {pl['n01']}，"
                     f"McNemar p = {pl['p']:.3g}，{_sig(pl['p'], pl['rate_now'] > pl['rate_prev'])}；配對差 "
                     f"{_dci(paired_diff_ci(pl['n10'], pl['n01'], pl['n']))}；逐種子差 {_pm(sp['diff'])}"
                     + (seed_ci_text(sp["diff"]) if ci else "") + "）")
    per = "、".join(f"{n} {v['rate_prev']:.3f} → {v['rate_now']:.3f}（p = {v['p']:.2g}）"
                    for n, v in vp["last"]["per_chain"].items())
    txt = (f"* **{TASK_LAB[task]} {m}×（T207 的 200 情境，縮放的配對檢定）**：best≤B {len(P['chains'])} 種子 "
           f"{_pm(g['best']['success_rate'])}、last@B {_pm(g['last']['success_rate'])}。與同鏈 {vp['prev_mult']}× "
           f"同情境配對（合併 {vp['last']['pooled']['n']} 回合，配對差附 95 % 區間、只含情境抽樣誤差）：" + "；".join(parts)
           + f"。逐鏈 last@B：{per}。")
    sb = same_best(P, T)
    if sb:
        moved = [n for n in vp["best"]["chains"] if n not in dict(sb)]
        txt += (f"注意：{'、'.join(n for n, _ in sb)} 的 best≤{m}× 與 best≤{vp['prev_mult']}× 是同一個快照"
                f"（評估集最佳仍在 {'／'.join(format(t, ',d') for _, t in sb)} 步），"
                + (f"best≤B 的配對差異全部來自 {'、'.join(moved)}——是 50 回合評估集的挑選效果，不是加倍訓練的效果；"
                   if moved else "best≤B 沒有改變；") + "以 last@B（第 B 步的策略）判斷加倍訓練本身。")
    vo = P["vs_old"].get("best"), P["vs_old"].get("last")
    if all(vo):
        txt += ("與 T207 的舊 1×（同種子同情境）合併：" + "；".join(
            f"{lab} {v['old_rate']:.3f} → {v['new_rate']:.3f}，McNemar p = {v['pooled_mcnemar']['p']:.3g}"
            for lab, v in zip(("best≤B", "last@B"), vo)) + "。")
    md = vp["last"].get("metric_diff", {})
    if "acc_mm_mean" in md and "t_cycle_mean" in md:
        txt += (f"成功回合的放置誤差均值變化（last@B，逐種子）{_pm(md['acc_mm_mean'], 2)} mm、"
                f"週期均值 {_pm(md['t_cycle_mean'], 3)} s。")
    if ci and sb_:
        da, db = (x - max(a for a, _ in sb_ if a < x) for x in
                  (T["points"][str(vp["prev_mult"])]["chains"][next(iter(P["chains"]))]["last"]["timesteps"],
                   next(iter(P["chains"].values()))["last"]["timesteps"]))
        txt += (f"兩點離段起點 {da:,d} 與 {db:,d} 步" + ("（同為段末）。" if da == db else
                                                     "（段內位置不同，差異不全是總步數的作用）。"))
    return txt


def curve_conclusion(M: dict) -> str | None:
    """縮放曲線的整體描述（第 8 輪起）：3 條鏈齊全的點中最高者與其後的點。"""
    S = M.get("scaling")
    if not S:
        return None
    parts = []
    for task in ("place", "randplace"):
        rows = S[task]
        seq = " → ".join(f"{r['mult']:.2f}× {r['group']['success_rate']['mean']:.3f}"
                         + (f"（{len(r['chains'])} 鏈）" if len(r["chains"]) < 3 else "") for r in rows)
        full = [r for r in rows if len(r["chains"]) == 3]
        top = max(full, key=lambda r: r["group"]["success_rate"]["mean"])
        later = [r for r in full if r["t"] > top["t"]]
        parts.append(f"{TASK_LAB[task]} {seq}；3 條鏈齊全的點以 {top['mult']:.2f}× 最高"
                     + (f"，之後 {len(later)} 個點為 "
                        + "／".join(f"{r['group']['success_rate']['mean']:.3f}" for r in later) if later else ""))
    return ("* **縮放曲線（累計，last 策略，§5.4）**：" + "。".join(parts)
            + "。兩個任務的成功率都不是隨步數單調上升，目前不能用單調的縮放律外推到腳本 99 % 所需的預算；"
              "這是分段協定 v1 下的曲線，段邊界的下降也在其中。")


def short_old_conclusion(task: str, M: dict, T: dict, P: dict, b: dict, la: dict, short: list, b1: int) -> str:
    """1× 的舊模型訓練步數偏離 B₁ > 25 %（place：舊 s0 90 000＝0.57×、舊 s1 225 341＝1.43×）：逐種子不是同預算對照；
    協定等價性改看等步數對照（`equal_step`），合併配對只描述。"""
    g = P["group"]
    olds = "、".join(f"`{o['model']}` {o['success_rate']:.3f}（訓練 {o['train_steps']:,d} 步＝{o['train_steps'] / b1:.2f}×，"
                     f"best 在 {o['best_steps']:,d}）" for o in short)
    no_old = [n for n in P["chains"] if n not in b["chains"]]
    txt = (f"* **{TASK_LAB[task]} 1×（T207 的 200 情境）**：{', '.join(P['chains'])} best≤B {_pm(g['best']['success_rate'])}、"
           f"last@B {_pm(g['last']['success_rate'])}；同種子舊模型 {olds}"
           + (f"（{'、'.join(no_old)} 沒有同種子舊模型，不在以下的舊／新配對內）" if no_old else "") + "。舊模型的訓練步數不在 1×"
           f"（B₁ = {b1:,d} 是舊模型步數的平均），逐種子不是同預算對照；同情境合併配對只作描述："
           f"best≤B {b['old_rate']:.3f} → {b['new_rate']:.3f}（McNemar p = {b['pooled_mcnemar']['p']:.3g}）、"
           f"last@B {la['old_rate']:.3f} → {la['new_rate']:.3f}（p = {la['pooled_mcnemar']['p']:.3g}）。")
    Q = {n: r for n, r in ((M.get("budget_eval") or {}).get("equal_step") or {}).items() if r["task"] == task}
    if not Q:
        return txt + "協定等價性待 checkpoint 步數到達舊模型訓練步數時以等步數對照判定。"
    items = [(n, kind, lab, r[kind], r["old"]) for n, r in Q.items()
             for kind, lab in (("best", "best≤t"), ("last", "last@t"))]
    adj = holm([c["vs_old"]["p"] for *_, c, _ in items])
    parts, worse, los = [], False, []
    for (n, kind, lab, c, o), pa in zip(items, adj):
        vo = c["vs_old"]
        up = c["success_rate"] > o["success_rate"]
        worse |= pa < 0.05 and not up
        ci = paired_diff_ci(vo["n10"], vo["n01"], o["n"])
        los.append(ci["lo"])
        verdict = (("較高" if up else "較低") if vo["p"] < 0.05 else "無顯著差異")
        parts.append(f"{n} {lab}（{c['timesteps']:,d} 步）{c['success_rate']:.3f} vs 舊 {o['success_rate']:.3f}"
                     f"（舊成新敗 {vo['n10']}、舊敗新成 {vo['n01']}，McNemar p = {vo['p']:.3g}，{verdict}；"
                     f"{len(items)} 個比較 Holm 校正後 {pa:.3g}；配對差 {_dci(ci)}）")
    names = "、".join(Q)
    steps = "、".join(f"{r['meta']['timesteps']:,d} vs 舊 {r['old']['train_steps']:,d}" for r in Q.values())
    txt += (f"**等步數對照**（{names}：{steps} 步，同種子、只差訓練協定）：" + "；".join(parts) + "→ "
            + (f"同步數下**沒有本協定較差的證據**（配對差 95 % 區間的下界最低 {100 * min(los):+.1f} 個百分點）；"
               f"區間只含 {Q[next(iter(Q))]['old']['n']} 個情境的抽樣誤差，而訓練種子只有 {len(Q)} 個，"
               "不足以宣稱兩協定等價或不劣於"
               if not worse else "同步數下本協定**劣於**舊協定（見 §5.4 等步數對照）")
            + (f"；舊 s0 的 {short[0]['train_steps']:,d} 步早於本協定第一段結束，"
               "無同步數快照，place 的縮放以 T602 自己的 1× 為錨點。" if len(Q) < len(short) else "。"))
    return txt


def holm(ps: list[float]) -> list[float]:
    """Holm–Bonferroni 校正後的 p 值（依原順序回傳）。"""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def eq_scaling_conclusion(M: dict) -> list[str]:
    """等步數對照快照相對同鏈 1× 的鏈內改善（同情境配對）與對腳本的差距（第 5 輪起）。"""
    out = []
    E = M.get("budget_eval") or {}
    for n, r in (E.get("equal_step") or {}).items():
        b1 = M["protocol"][r["task"]]["B1"]
        vb = {k: r[k].get("vs_b1") for k in ("best", "last")}
        if not all(vb.values()):
            continue
        t = r["meta"]["timesteps"]
        vs = [r[k]["vs_scripted"] for k in ("best", "last")]
        acc = [v["acc_mm"]["ratio_of_means"] for v in vs]
        cyc = [v["t_cycle"]["ratio_of_means"] for v in vs]
        c1 = E["tasks"][r["task"]]["points"]["1"]["chains"][n]
        acc1 = [c1[k]["vs_scripted"]["acc_mm"]["ratio_of_means"] for k in ("best", "last")]
        rp = (((E["tasks"].get("randplace") or {}).get("points", {}).get("2") or {}).get("vs_prev") or {}) \
            .get("last", {}).get("pooled")
        p2 = E["tasks"][r["task"]]["points"].get("2")  # 2× 預算點已評估（第 8 輪起）
        out.append(
            f"* **{TASK_LAB[r['task']]}：{n} 由 1×（{b1:,d}）續訓到 {t:,d} 步（{t / b1:.2f}×）**，同情境配對："
            + "；".join(f"{lab} {vb[k]['rate_b1']:.3f} → {r[k]['success_rate']:.3f}（前成後敗 {vb[k]['n10']}、前敗後成 "
                        f"{vb[k]['n01']}，McNemar p = {vb[k]['p']:.2g}，{_sig(vb[k]['p'], r[k]['success_rate'] > vb[k]['rate_b1'])}）"
                        for k, lab in (("best", "best≤t"), ("last", "last@t")))
            + ("" if not rp else
               f"——randplace 的 1× → 2× last@B 合併 {rp['rate_prev']:.3f} → {rp['rate_now']:.3f}（McNemar p = "
               f"{rp['p']:.2g}），")
            + "place 在 1× 仍在學習曲線的上升段（單一種子，"
            + ("三個種子的配對見 2× 預算點" if p2 and len(p2["chains"]) == 3 else
               "三個種子的配對見段末評估" if seg_groups(E, r["task"], t) else "其餘 place 鏈到 2× 時以預算點配對確認")
            + "）。對腳本仍顯著較低（McNemar p = "
            + "／".join(f"{v['mcnemar']['p']:.2g}" for v in vs)
            + f"，腳本 200/200），兩者皆成功情境的放置誤差為腳本的 {min(acc):.1f}–{max(acc):.1f} 倍、週期 "
            + f"{min(cyc):.2f}–{max(cyc):.2f} 倍"
            + (f"（同鏈 1× 放置誤差 {min(acc1):.1f}–{max(acc1):.1f} 倍）" if acc1 else "")
            + "：成功率的差距在縮小，精度仍差一個數量級以上"
            + ("。" if p2 else f"；place 的 2×（{2 * b1:,d} 步）是 T207 結論在成功率維度的下一個檢驗點。"))
    return out


def budget_conclusions(M: dict) -> list[str]:
    E = M.get("budget_eval")
    out = []
    if not E:
        return out
    for task, T in E["tasks"].items():
        for m, P in T["points"].items():
            b, la = P["vs_old"].get("best"), P["vs_old"].get("last")
            if m == "1" and b and la:
                b1 = M["protocol"][task]["B1"]
                short = [T["old"][n] for n in b["chains"] if "train_steps" in T["old"][n]
                         and abs(T["old"][n]["train_steps"] / b1 - 1) > 0.25]
                g = P["group"]
                olds = [T["old"][n]["success_rate"] for n in b["chains"]]
                worse = [n for n in b["chains"] if P["chains"][n]["best"]["vs_old"]["p"] < 0.05
                         and P["chains"][n]["best"]["success_rate"] < T["old"][n]["success_rate"]]
                same = b["pooled_mcnemar"]["p"] >= 0.05 and la["pooled_mcnemar"]["p"] >= 0.05
                if short:  # 舊模型不是 1× 的同預算對照（place 舊 s0 只訓練一段 0.57×、舊 s1 訓練 1.43×）
                    out.append(short_old_conclusion(task, M, T, P, b, la, short, b1))
                else:
                    out.append(
                        f"* **{TASK_LAB[task]} 1×（T207 的 200 情境）**：best≤B {len(b['chains'])} 種子平均 "
                        f"{_pm(g['best']['success_rate'])}、last@B {_pm(g['last']['success_rate'])}，舊 1× "
                        f"{sum(olds) / len(olds):.3f}；同情境合併配對 McNemar p = {b['pooled_mcnemar']['p']:.3g}（best≤B）、"
                        f"{la['pooled_mcnemar']['p']:.3g}（last@B）；合併配對差 {_dci(pooled_ci(b, P))}、{_dci(pooled_ci(la, P))}"
                        "（新 − 舊，95 % 區間只含情境抽樣誤差）→ "
                        + ("本協定的 1× 與 T207 的 1× 在統計上無法區分"
                           + (f"（單一種子 {', '.join(worse)} 的 best≤B 顯著較低）" if worse else "")
                           + ("，可作為縮放曲線的 1× 錨點。" if len(b["chains"]) > 1 else
                              f"（目前只有 {len(b['chains'])} 個種子到達 1×，其餘種子到達後再判定）。")
                           if same else "本協定的 1× 與 T207 的 1× 有顯著差異（見 §5.4），縮放曲線的錨點須註明。"))
            sc_txt = scaling_conclusion(task, m, P, T, ci=M["tag"][:10] >= R8,
                                        sb_=M["protocol"][task]["session_bounds"])
            few = len(P["chains"]) if int(m) > 1 and len(P["chains"]) < 3 else 0
            if sc_txt:
                out.append(sc_txt + (f"**只有 {few} 條鏈，不下縮放結論。**" if few else ""))
            sc = T["scripted"]
            vs = [P["chains"][n][k]["vs_scripted"] for n in P["chains"] for k in ("best", "last")]
            rates = [P["chains"][n][k]["success_rate"] for n in P["chains"] for k in ("best", "last")]
            rs = {key: [v[key]["ratio_of_means"] for v in vs] for key in ("t_cycle", "E_cycle", "acc_mm",
                                                                         "tau_max_cycle")}
            pmax = max(v["mcnemar"]["p"] for v in vs)
            keep = pmax < 0.05 and max(rates) < sc["success_rate"]
            out.append(
                (f"* **T207 結論在 {m}× 維持{f'（暫定，只有 {few} 條鏈）' if few else ''}**：" if keep else
                 f"* **T207 結論在 {m}× 需重新檢視{f'（暫定，只有 {few} 條鏈）' if few else ''}**：")
                + f"腳本 {sc['k']}/{sc['n']} 成功；RL {len(vs)} 個快照（{len(P['chains'])} 種子 × best≤B／last@B）成功率 "
                f"{min(rates):.3f}–{max(rates):.3f}"
                + ("，皆顯著較低" if keep else "，並非皆顯著低於腳本")
                + f"（McNemar p ≤ {pmax:.2g}），兩者皆成功的情境上放置誤差為腳本的 {min(rs['acc_mm']):.1f}–"
                f"{max(rs['acc_mm']):.1f} 倍、成功前最大力矩使用率 {min(rs['tau_max_cycle']):.2f}–"
                f"{max(rs['tau_max_cycle']):.2f} 倍；"
                + ("RL 的優勢仍是週期" if max(rs["t_cycle"]) < 1 else "週期")
                + f"（RL／腳本 {min(rs['t_cycle']):.2f}–{max(rs['t_cycle']):.2f}），"
                f"能耗 {min(rs['E_cycle']):.2f}–{max(rs['E_cycle']):.2f}。")
            if task == "place" and m == "1":
                out += eq_scaling_conclusion(M)
    return out + seg_conclusion(E, M)


def pair_anim_section(a: dict, tag: str, w) -> None:
    """段末對照動畫（scripts/t602_pair_anim.py）。"""
    lab = {True: "成功", False: "失敗"}
    right = (f"{a['mult']}× 的 last@B 快照 {a['t']:,d} 步（{a['rates'][1]:.3f}）" if a.get("mult") else
             f"段末 checkpoint {a['t']:,d} 步（{a['rates'][1]:.3f}；"
             f"SHA-256 {a['ckpt_sha256'][:12]}…，下一段會覆寫，由本報告的 commit 取回）")
    w(f"動畫：[{tag}.mp4](../media/{tag}.mp4)（預覽 [{tag}.gif](../media/{tag}.gif)、關鍵畫面 "
      f"[{tag}_key.png](../media/{tag}_key.png)）——`{a['chain']}`，左：{a['prev_mult']}× 的 last@B 快照"
      f"（200 情境成功率 {a['rates'][0]:.3f}），右：{right}；上：45° 視角、下：俯視。\n")
    w(f"![{tag}.gif](../media/{tag}.gif)\n")
    w("選法：該任務中成功率變化絕對值最大的鏈；情境為第一個「左敗、右成」與第一個「左成、右敗」（沒有則省略），"
      "用來展示兩種不一致，不代表比例。"
      + "；".join(f"情境 {e['seed']} {'左' if e['model'] == a['names'][0] else '右'}：{lab[e['success']]}"
                 f"（終點水平誤差 {e['e_xy_mm']:.1f} mm、{e['steps']} 步、最大力矩使用率 {e['tau_ratio']:.2f}）"
                 for e in a["episodes"]) + "。\n")
    w(f"![關節角、速度、力矩與物件誤差（情境 {a['seeds'][0]}）](../media/{tag}_joint_curves.png)\n")


def this_round(C: dict) -> tuple[list[tuple[str, dict]], list[str]]:
    """本輪的訓練段（最近一次執行＝與最後一段同一小時開始者）與全部段的開始時刻。"""
    starts = sorted({s["started_utc"] for ch in C.values() for s in ch.get("sessions", [])})
    lim = starts[-1][:13] if starts else ""
    return [(n, s) for n, ch in C.items() for s in ch.get("sessions", []) if s["started_utc"][:13] >= lim], starts


def unreported(M: dict, this: set[str]) -> set[tuple[str, int]]:
    """前一份階段報告（prev_check 的 prev_tag）沒有、也不是本輪的訓練段（鏈, k）。"""
    pv = (M.get("budget_eval") or {}).get("prev_check")
    if not pv:
        return set()
    old = json.loads((DATA / f"{pv['prev_tag']}.json").read_text())["chains"]
    return {(n, s["k"]) for n, ch in M["chains"].items() for s in ch.get("sessions", [])
            if s["k"] >= len(old.get(n, {}).get("sessions", [])) and s["started_utc"] not in this}


def tails(M: dict) -> dict[str, int]:
    """目前 checkpoint 段末另存的線上轉移筆數（鏈 → N；`t602_train.py --save-tail`）。"""
    return {n: ch["sessions"][-1]["tail_saved"]["n"] for n, ch in M["chains"].items()
            if ch.get("sessions") and ch["sessions"][-1].get("tail_saved")}


def main(tag: str, rnd: int) -> str:
    M = json.loads((DATA / f"{tag}.json").read_text())
    P, C = M["protocol"], M["chains"]
    L = []
    w = L.append
    w(f"# T602 RL 運算預算縮放——第 {rnd} 輪（階段報告）\n")
    w(f"日期：{tag[:10]}　狀態：進行中 `[~]`（多次執行接續）　資料：[data/{tag}.json](data/{tag}.json)\n")
    w("## 1. 目的\n")
    w("把 T207 採用的 RL 訓練預算（1×）放大到 2×／4×／8×，量測成功率／精度／週期 vs 核·時的縮放曲線，"
      "外推到傳統方法 99 % 所需預算，並檢查 T207「傳統全面勝出」在哪個預算點改變或維持（ROADMAP T602）。"
      "8× 需要每條鏈 12–16 段 ≈ 40 分鐘的訓練，必須跨多次執行接續；"
      + ("本輪建立可重現的分段協定並完成第一批訓練段。\n" if rnd == 1 else
         f"本輪為第 {rnd} 次訓練執行（"
         + (f"{'、'.join(n for n, _ in this_round(C)[0])} 各接續 1 段；第 {rnd - 1} 輪沒有單獨的階段報告，結果併入本報告"
            if tag[:10] >= R8 else "各鏈接續 1 段") + "），並對已到達的預算點做 T207 的 200 情境測試評估。\n"))
    w("## 2. 模型與參數（分段協定，`sixaxis/budget.py`）\n")
    w("| 任務 | 1× B₁（步／種子） | T207 模型平均（ledger） | 段長 R | 段數（到 8×） | 預算點（步） |")
    w("|---|---:|---:|---:|---:|---|")
    for task in ("randplace", "place"):
        p = P[task]
        w(f"| {TASK_LAB[task]} | {p['B1']:,d} | {p['ledger']:,d} | {p['R']:,d} | {p['sessions']} | "
          f"{'／'.join(f'{b:,d}' for b in p['budget_points'])} |")
    d = M["defaults"]
    w("")
    w(f"* 鏈＝（任務, 種子 0–2），共 6 條；SAC 超參數同 `rltrain.HPARAMS['sac']`（緩衝 300 000、批次 256、γ 0.98、"
      f"網路 256×256），每段開始預填 {d['demo_episodes']} 個加噪（σ {d['demo_noise']}）腳本示範（同舊協定）。")
    w(f"* 學習曲線：每 {d['eval_freq']:,d} 個全域步數與每個預算點，在固定評估集 {d['eval_seeds']}（50 回合）確定性評估；"
      "best 依（成功率, 平均回報）字典序。")
    w("* 跨段保存只含權重（actor＋critic＋log α）；新段：種子 σ = s + 100k、critic_target ← critic、Adam 動差歸零、"
      "回放緩衝清空後重新預填示範。舊協定另保留 Adam 與目標網路、且每段重設為同一種子（各段重複同一串情境）。")
    w("* 預算點快照：last@B（第 B 步）與 best≤B（B 以前評估最佳，T207 採用的選法），只存 actor。")
    w("* 第 0 段與 `rltrain.train` 從頭訓練逐位元相同（`tests/test_budget.py::test_first_session_equals_rltrain_from_scratch`）。\n")
    w("## 3. 可重現指令\n")
    w("```bash")
    w("PYTHONPATH=. python3 scripts/t602_train.py --status      # 進度與排程")
    tl = tails(M)
    if tag[:10] >= R8:
        now, _ = this_round(C)
        w(f"PYTHONPATH=. python3 scripts/t602_train.py {' '.join(n for n, _ in now)}"
          + (f" --save-tail {max(tl.values()):d} --tail-task {'／'.join(sorted({C[n]['cfg']['task'] for n in tl}))}" if tl else "")
          + "   # 平行推進指定的 4 條鏈各 1 段")
    else:
        w("PYTHONPATH=. python3 scripts/t602_train.py" + (f" --save-tail {max(tl.values()):d} --tail-task randplace" if tl
                                                          else "              ")
          + " # 依排程平行推進 4 條鏈各 1 段")
    pv = (M.get("budget_eval") or {}).get("prev_check")
    an = M.get("anim") or {}
    pa = M.get("pair_anim")
    flags = (f" --prev {pv['prev_tag']}" if pv else "") + ("" if pa else " --anim") + \
        (" --anim-ckpt" if an.get("ckpt_sha256") else "") + \
        (f" --anim-chain {an['chain']}" if an.get("chain", "rand_s0") != "rand_s0" else "")
    if M.get("prev_ckpt"):
        flags += f" --prev-ckpt {M['prev_ckpt']['rev']}"
    w(f"PYTHONPATH=.:scripts python3 scripts/t602_report.py --interim {tag}{flags}")
    if pa:
        w(f"PYTHONPATH=.:scripts python3 scripts/t602_pair_anim.py {tag} --task {pa['task']}"
          + (f" --mult {pa['mult']}   # 預算點對照動畫與關節曲線" if pa.get("mult") else "   # 段末對照動畫與關節曲線"))
    w(f"PYTHONPATH=.:scripts python3 scripts/t602_write_md.py {tag} {rnd}")
    w("```\n")
    v = M["versions"]
    w(f"環境：{M['cpu']}；Python {v['python']}、numpy {v['numpy']}、torch {v['torch']}、SB3 {v['sb3']}、"
      f"gymnasium {v['gymnasium']}；每段 1 核（`torch.set_num_threads(1)`），4 段平行。\n")
    w("## 4. 已執行的訓練段（累計；★＝本輪）\n")
    now, starts = this_round(C)
    this = {s["started_utc"] for _, s in now}
    late = unreported(M, this)
    w("| 鏈 | 段 k | σ | 開始（UTC） | 步數區間 | wall（s） | 每步（ms，不含評估） | 評估次數／耗時（s） | 示範轉移 | 段末 α |")
    w("|---|---:|---:|---|---|---:|---:|---|---:|---:|")
    for n, ch in C.items():
        for s in ch.get("sessions", []):
            star = "★ " if s["started_utc"] in this else "☆ " if (n, s["k"]) in late else ""
            w(f"| {n} | {s['k']} | {s['sigma']} | {star}{s['started_utc'][:16]} | ({s['t0']:,d}, {s['t1']:,d}] | {f(s['wall_s'], 0)} | "
              f"{f(s['step_ms'], 2)} | {s['evals']}／{f(s['eval_s'], 0)} | {s['demo_transitions']:,d} | "
              f"{s['ent_coef']:.4f} |")
    w("")
    if late:
        w(f"☆＝前一份階段報告（{pv['prev_tag']}）之後、本輪之前訓練的 {len(late)} 段（第 7 輪與 F008c1 的 v1 對照鏈），"
          "沒有單獨的階段報告，其預算點與段末 checkpoint 首次在本報告評估。\n")
    w("## 5. 量化結果\n")
    w("### 5.1 舊協定第一段的逐點重現\n")
    w("第 0 段與舊 `rltrain.train` 第一段同種子、同超參數、同示範，因此在兩者共同的評估步數上應完全相同。"
      "下表比對評估集成功率與平均回報（舊紀錄為當時的容器與套件版本）。\n")
    w("| 鏈 | 舊模型 | 舊第一段結束步數 | 共同評估點 | 完全相同 | 最大 \\|Δ回報\\| | 首次分歧步數 |")
    w("|---|---|---:|---:|---|---:|---:|")
    for n, ch in C.items():
        o = ch.get("old")
        if not o:
            continue
        w(f"| {n} | `{o['old_model']}` | {o['old_first_session_end']:,d} | {o['n_common']} | "
          f"{'是' if o['identical'] else '否'} | {f(o['max_abs_ret_diff'], 3)} | "
          f"{'—' if o['first_divergence_t'] is None else format(o['first_divergence_t'], ',d')} |")
    w("")
    w("### 5.2 學習曲線（評估集 5000–5049）\n")
    w("| 鏈 | 目前步數 | 目前／B₁ | 段末評估成功率 | 目前 best（步數） | 舊模型同步數成功率 | 舊模型最終 best（步數） |")
    w("|---|---:|---:|---:|---|---:|---|")
    for n, ch in C.items():
        st = ch["status"]
        if "curve" not in ch:
            w(f"| {n} | 0 | 0 | — | — | — | — |")
            continue
        last = ch["curve"][-1]
        b1 = P[ch["cfg"]["task"]]["B1"]
        o = ch.get("old")
        same = None
        if o:
            same = next((r["old_succ"] for r in o["rows"] if r["t"] == last["timesteps"]), None)
        ob = f"{o['old_best']['success_rate']:.2f}（{o['old_best']['timesteps']:,d}）" if o else "—"
        w(f"| {n} | {st['timesteps']:,d} | {st['timesteps'] / b1:.2f} | {last['success_rate']:.2f} | "
          f"{ch['best']['success_rate']:.2f}（{ch['best']['timesteps']:,d}） | {f(same, 2)} | {ob} |")
    w("")
    w("尚無鏈到達 1× 預算點；預算點的 200 情境測試評估（種子 1000–1199，Wilson／種子 t 區間）在各鏈到達後進行。\n"
      if not any(ch.get("budgets") for ch in C.values()) else "")
    boundary_section(C, w)
    bt = bfx_section(M, w)
    prediction_section(M, w)
    budget_section(M, w)
    diag = diagnostic_section(tag, w)
    pr = M["projection"]
    w("### 5.6 進度與預估\n")
    w("| 鏈 | 已完成段 | 總段數 | 剩餘段 | 累計核·時 |")
    w("|---|---:|---:|---:|---:|")
    for n, ch in C.items():
        st = ch["status"]
        w(f"| {n} | {st['sessions_done']} | {st['sessions_total']} | {st['remaining']} | {st['core_h']:.2f} |")
    w("")
    rt = M["rate"]
    w(f"* 已用 {pr['core_h_done']:.2f} 核·時；剩餘 {pr['remaining_total']} 段，以每次執行 4 核、每鏈每次 1 段排程"
      f"（剩餘段數最多者優先，`budget.project_runs`）還需 **{pr['runs_4core']} 次執行**；"
      f"依本輪實測每步時間外推剩餘約 {pr['core_h_remaining_est']:.1f} 核·時。")
    for task in ("randplace", "place"):
        if task in rt:
            w(f"* {TASK_LAB[task]}：每段 wall 平均 {rt[task]['session_wall_mean_s']:.0f} s"
              f"（{rt[task]['session_wall_mean_s'] / 60:.1f} 分鐘）、不含評估每步 {rt[task]['step_ms_mean']:.2f} ms。")
    w("")
    fb = M["files_bytes"]
    w("### 5.7 檔案大小（`models/t602/`）\n")
    tot = sum(fb.values())
    w(f"本輪後共 {len(fb)} 個檔、{tot / 1e6:.2f} MB：checkpoint 每個 "
      f"{max(v for k, v in fb.items() if k.endswith('_ckpt.pt')) / 1e6:.2f} MB、best actor 每個 "
      f"{max(v for k, v in fb.items() if k.endswith('_best.pt')) / 1e6:.2f} MB"
      + (f"；另存轉移 {len(tl)} 個（{'、'.join(tl)}，各 {max(tl.values()):,d} 筆，"
         f"{min(fb[f'{n}_tail.xz'] for n in tl) / 1e6:.2f}–{max(fb[f'{n}_tail.xz'] for n in tl) / 1e6:.2f} MB，"
         + ("place 改用 v3 或做 v3 對照時可由本輪段末接續，" if tag[:10] >= R8 else "F008c 的起點，") +
         "只讀緩衝、在訓練之後寫出，不影響 v1 的結果）" if tl else "") + "。\n")
    w("## 6. 圖表與動畫\n")
    for fig in M["figures"]:
        w(f"![{fig}](../media/{fig})\n")
    if "anim" in M:
        a = M["anim"]
        res = "成功" if any(t["success"] for t in a["tried"]) else "未成功（取第一個情境）"
        w(f"動畫：[{tag}.mp4](../media/{tag}.mp4)（預覽 [{tag}.gif](../media/{tag}.gif)、關鍵畫面 "
          f"[{tag}_key.png](../media/{tag}_key.png)）——`{a['chain']}` 第 {a['timesteps']:,d} 步的 "
          + (f"checkpoint（`models/t602/{a['chain']}_ckpt.pt`，SHA-256 {a['ckpt_sha256'][:12]}…；下一段會覆寫，"
             "由本報告的 commit 取回）" if a.get("ckpt_sha256") else
             ("checkpoint" if a.get("source", "ckpt") == "ckpt" else a["source"] + " 快照"))
          + " actor，"
          f"{'DR 測試情境' if a['chain'].startswith('rand') else 'T207 測試情境'} {a['seed']}（由 1000 起依序找第一個成功者，"
          f"試 {len(a['tried'])} 個：{res}），左 45° 視角、右俯視。\n")
    if pa:
        pair_anim_section(pa, tag, w)
    w("## 7. 問題與限制\n")
    w("* 分段協定是運算環境的限制（每次執行 ≈ 40 分鐘、回放緩衝不入庫）：每段開始緩衝只剩示範，"
      "8× 的訓練不是一次連續的 SAC 訓練。舊 1× 模型也是這樣分兩段訓練，故 1× 可與 T207 直接比較；"
      "較大預算點的結論屬於「此分段協定下的縮放」，報告須註明。")
    w("* 舊協定續訓時保留 Adam 與目標網路，本協定不保留（只存權重以控制 repo 大小）；"
      "第 1 段起與舊模型第二段不再可逐位元比較，1× 的等價性以 200 情境測試成功率的統計比較檢查。")
    if "randplace" in rt:
        w(speed_limit(C, rt["randplace"]))
    if diag:
        w(boundary_limit(C, diag))
    elif bt:
        w("* 段邊界的暫時崩落與受控診斷見第 2 輪報告 [2026-12-22_T602.md](2026-12-22_T602.md) §5.5"
          "（Adam 暖機只在 1/2 條鏈有效 → 協定不變）；第 3 輪起以窗口統計追蹤（§5.3.1），對照分布含學習趨勢，"
          "百分位只作描述（邊界數少，不做檢定）。")
    w("* 只有 3 個種子：縮放曲線的種子間 t 區間會很寬，結論以 Wilson 區間與配對比較補充。\n")
    w("## 8. 結論與下一步\n")
    ok = [n for n, ch in C.items() if ch.get("old") and ch["old"]["identical"]]
    w(f"* 分段協定可重現：{len(ok)} 條鏈的第 0 段逐點重現舊模型第一段的學習曲線（{', '.join(ok) if ok else '無'}）。")
    for line in budget_conclusions(M):
        w(line)
    if curve_conclusion(M):
        w(curve_conclusion(M))
    if bt and bfx_conclusion(bt):
        w(bfx_conclusion(bt))
    if tag[:10] >= R8 and place_bfx_conclusion(M):
        w(place_bfx_conclusion(M))
    pd = protocol_decision(M)
    if pd:
        w(pd)
    E = M.get("budget_eval") or {"tasks": {}}
    todo = [TASK_LAB[t] for t in ("randplace", "place") if t not in E["tasks"]]
    w(("* 下一步：F009（place 的 v3 vs v1 整段比較，由本輪段末的 checkpoint 與轉移存檔開始；設計與門檻訓練前提交）；"
       "randplace 待 Dof 決定協定；之後以" if tag[:10] >= R8 else
       "* 下一步：先做 F008c（由本輪結束的 828 000 步以 v3 訓練同一段），再以" if f008_text(tag) else "* 下一步：")
      + f"`PYTHONPATH=. python3 scripts/t602_train.py` 依排程繼續（還需 {pr['runs_4core']} 次執行）；"
      + (f"{'、'.join(todo)} 的鏈到達 1× 後做同樣的 1× 200 情境比較（T207a 的舊模型為同任務 s0/s1）；" if todo else "")
      + "每個新預算點以同一管線評估（快取），全部到 8× 後做縮放曲線、外推到腳本 99 % 所需預算與最終報告。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    tag, rnd = sys.argv[1], int(sys.argv[2])
    (REP / f"{tag}.md").write_text(main(tag, rnd))
    print(f"wrote {tag}.md")
