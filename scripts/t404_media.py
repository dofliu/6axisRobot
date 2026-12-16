"""T404 技術總報告的圖與彙整動畫。

    PYTHONPATH=. python3 scripts/t404_media.py             # 全部
    PYTHONPATH=. python3 scripts/t404_media.py --figs      # 只畫圖（架構、Phase 2 拼貼、傳統 vs RL、溯源統計）
    PYTHONPATH=. python3 scripts/t404_media.py --video     # 只做彙整動畫

圖 1 架構圖為示意（不含數字）；圖 3 取自各任務主要 MP4 的 40 % 時刻；圖 9 資料來自
docs/test-reports/data/2026-12-02_T207a.json（T207a 實際執行結果）；溯源統計圖來自 t404_final.py 寫的 JSON。
彙整動畫由既有任務動畫（PyBullet 離屏渲染）剪輯：每段 3 s、字幕為 docs/site/catalog.json 中可溯源到報告的指標。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from sixaxis import docsite as ds  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MEDIA = DOCS / "media"
DATE = "2026-12-16"
PFX = MEDIA / f"{DATE}_T404"
CJK = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
W, H = 960, 540
FPS = 15
GIF_FPS = 5


def font(sz):
    try:
        return ImageFont.truetype(CJK, sz)
    except OSError:
        return ImageFont.load_default()


def _rows():
    return ds.parse_index((DOCS / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))


def _main_mp4(tid: str, rows=None) -> Path:
    rows = rows or _rows()
    rs = [r for r in rows if r.id == tid and r.mp4]
    return DOCS / rs[-1].mp4


def _frame_at(mp4: Path, frac: float) -> np.ndarray:
    rd = imageio.get_reader(str(mp4))
    n = rd.count_frames()
    k = int(np.clip(round(frac * (n - 1)), 0, n - 1))
    fr = rd.get_data(k)
    rd.close()
    return fr


# ---------------------------------------------------------------- 圖 1：架構
LAYERS = [
    ("⑧ 工程層", "測試分層 fast/slow/model · JSON→報告 · 文件網站 · 使用手冊 · 本報告溯源檢查", "T401–T404"),
    ("⑦ 主動判斷層", "行為樹 bt/taskcell · 偵測 detect · 恢復 recovery/guard · 故障注入 faults · 高階指令 orders · 班次 shift · SSM", "T208, T301, T304–T306, F001–F007"),
    ("⑥ 學習層", "Gymnasium 環境 reach/pick/place/randplace/obstplace/percept · SB3 PPO/SAC · SACBC · 非對稱 AC", "T201–T206, T302b"),
    ("⑤ 規劃與感知層", "保證式碰撞檢查＋RRT*/Informed · 俯視 RGB-D · 抓取規劃 · Held–Karp 序列 · 合併偵測分割", "T110, T111, T302a, F006"),
    ("④ 技能與製程層", "夾爪 · 工作站 · 搬運/取放/疊棧/輸送帶 · 銲接 · 噴塗 · 鎖螺絲 · 拋光 · 插入 · 上下料", "T005–T007, T101–T112"),
    ("③ 軌跡與控制層", "五次多項式/梯形/直線/圓弧/SLERP · PD+g · 計算力矩 · 阻抗 · 導納 · 路徑一致時間縮放", "T003, T004"),
    ("② 物理層", "PyBullet DIRECT · 由 DH 產生 URDF 與網格 · 2 ms 子步力矩控制 · 離屏渲染", "T002a"),
    ("① 數學模型層", "DH 正運動學 · UR 型封閉解 IK · 幾何 Jacobian · 遞迴牛頓–尤拉 · 質量矩陣/正動力學", "T001, T002"),
]


def fig_architecture(path: Path):
    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=110)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(LAYERS) * 10 + 4)
    ax.axis("off")
    cols = plt.cm.viridis(np.linspace(0.15, 0.9, len(LAYERS)))
    for k, (name, desc, ids) in enumerate(LAYERS):
        y = (len(LAYERS) - 1 - k) * 10 + 2
        ax.add_patch(FancyBboxPatch((1, y), 98, 8, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    fc=(*cols[len(LAYERS) - 1 - k][:3], 0.22), ec=cols[len(LAYERS) - 1 - k], lw=1.6))
        ax.text(3, y + 5.6, name, fontsize=13, weight="bold", va="center")
        ax.text(3, y + 2.4, desc, fontsize=9.5, va="center", color="#333")
        ax.text(97.5, y + 5.6, ids, fontsize=9.5, va="center", ha="right", color="#444", style="italic")
    for k in range(len(LAYERS) - 1):
        y = k * 10 + 10.1
        ax.annotate("", xy=(50, y + 1.8), xytext=(50, y), arrowprops=dict(arrowstyle="<->", color="#777", lw=1.2))
    ax.set_title("六軸手臂模擬系統的分層架構（上層只經由下層介面與感測器讀值工作）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 圖 3：Phase 2 拼貼
P2 = ["T101", "T102", "T103", "T104", "T105", "T106", "T107", "T108", "T109", "T110", "T111", "T112"]


def fig_phase2(path: Path):
    rows = _rows()
    cat = ds.load_catalog()
    _, tasks = ds.parse_roadmap((DOCS / "ROADMAP.md").read_text(encoding="utf-8"))
    title = {t.id: t.title for t in tasks}
    tw, th, lh, nc = 620, 190, 30, 3  # 來源動畫多為寬幅多視角，採 3 欄寬格
    canvas = Image.new("RGB", (tw * nc + 10 * (nc + 1), (th + lh + 10) * 4 + 10), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    for k, tid in enumerate(P2):
        fr = Image.fromarray(_frame_at(_main_mp4(tid, rows), 0.4))
        fr.thumbnail((tw, th))
        x, y = 10 + (k % nc) * (tw + 10), 10 + (k // nc) * (th + lh + 10)
        canvas.paste(fr, (x + (tw - fr.width) // 2, y + lh + (th - fr.height) // 2))
        d.text((x + 4, y + 4), f"{tid} {title.get(tid, '')}", fill=(20, 40, 90), font=font(19))
        assert tid in cat
    canvas.convert("P", palette=Image.ADAPTIVE, colors=256).save(path, optimize=True)


# ---------------------------------------------------------------- 圖 9：傳統 vs RL（T207a JSON）
def fig_trad_vs_rl(path: Path):
    d = json.loads((DOCS / "test-reports" / "data" / "2026-12-02_T207a.json").read_text(encoding="utf-8"))
    tasks = ["reach", "pick", "place", "randplace", "obstplace"]
    trad, rl = [], []
    for t in tasks:
        s = d["summary"][t]
        tr = d["trad"][t]
        best = max((m for m in s if m != tr), key=lambda m: (s[m]["success_rate"], -(s[m]["t_cycle_mean"] or 9)))
        trad.append((tr, s[tr]))
        rl.append((best, s[best]))
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), dpi=110)
    x = np.arange(len(tasks))
    wbar = 0.38
    specs = [("success_rate", "成功率 %", 100), ("t_cycle_mean", "成功週期平均 [s]", 1),
             ("acc_mm_mean", "放置/到達精度平均 [mm]", 1), ("tau_max_mean", "最大力矩使用率（平均）", 1)]
    for ax, (key, lab, sc) in zip(axs, specs):
        for off, grp, col, name in ((-wbar / 2, trad, "#3366aa", "傳統"), (wbar / 2, rl, "#dd7733", "最佳 RL")):
            v = np.array([(g[1].get(key) if g[1].get(key) is not None else np.nan) for g in grp], float) * sc
            b = ax.bar(x + off, v, wbar, color=col, label=name)
            top = v.copy()
            if key == "success_rate":
                lo = np.array([g[1]["wilson"][0] for g in grp]) * 100
                hi = np.array([g[1]["wilson"][1] for g in grp]) * 100
                ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor="k", capsize=3, lw=1)
                top = hi
                ax.set_ylim(0, 112)
            for r, val, tp in zip(b, v, top):
                if np.isfinite(val):
                    ax.text(r.get_x() + r.get_width() / 2, tp + (1 if sc == 100 else 0),
                            f"{val:.1f}" if sc == 100 else f"{val:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, tasks, rotation=20, fontsize=9)
        ax.set_title(lab, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", fontsize=9, ncol=2)
    fig.suptitle("同一 200 情境上的傳統方法 vs 最佳 RL（T207a；誤差線為 Wilson 95 % 區間；pick 無精度量測）", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return [(t, a[0], b[0]) for t, a, b in zip(tasks, trad, rl)]


# ---------------------------------------------------------------- 溯源統計圖（T404 測試報告用）
def fig_audit(path: Path):
    j = json.loads((DOCS / "test-reports" / "data" / f"{DATE}_T404.json").read_text(encoding="utf-8"))
    secs = j["sections"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), dpi=110, gridspec_kw={"width_ratios": [2.2, 1]})
    names = [s["section"].split("：")[0][:14] for s in secs]
    sig = [s["significant"] for s in secs]
    small = [s["claims"] - s["significant"] for s in secs]
    y = np.arange(len(secs))[::-1]
    axs[0].barh(y, sig, color="#3366aa", label="significant（小數/≥3 位）")
    axs[0].barh(y, small, left=sig, color="#99bbdd", label="small（1–2 位整數）")
    for yy, s in zip(y, secs):
        axs[0].text(s["claims"] + 2, yy, f"{s['claims']}（{s['sources']} 個出處）", va="center", fontsize=8)
    axs[0].set_yticks(y, names, fontsize=9)
    axs[0].set_xlabel("已溯源的數值記號數")
    axs[0].legend(fontsize=8, loc="lower right")
    axs[0].set_title("各章節的數值記號與出處")
    pc, co = j["perturbation"]["by_class"], j["cooccurrence"]
    labs = ["significant\n（出現規則）", "small\n（出現規則）", "significant\n（同行共現規則）"]
    rates = [pc["significant"]["caught"] / pc["significant"]["total"], pc["small"]["caught"] / pc["small"]["total"],
             co["caught"] / max(co["perturbed"], 1)]
    ns = [f"{pc['significant']['caught']}/{pc['significant']['total']}", f"{pc['small']['caught']}/{pc['small']['total']}",
          f"{co['caught']}/{co['perturbed']}"]
    b = axs[1].bar(range(3), np.array(rates) * 100, color=["#3366aa", "#99bbdd", "#558855"])
    for r, n in zip(b, ns):
        axs[1].text(r.get_x() + r.get_width() / 2, r.get_height() + 1, n, ha="center", fontsize=9)
    axs[1].set_xticks(range(3), labs, fontsize=8.5)
    axs[1].set_ylim(0, 110)
    axs[1].set_ylabel("竄改偵測率 %")
    axs[1].set_title("負對照：最後一位數字 +1")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 彙整動畫
REEL = [("Phase 1｜物理數學模型", ["T002", "T006"]),
        ("Phase 2｜工廠任務", ["T104", "T105", "T108", "T109", "T111", "T112"]),
        ("Phase 3｜強化學習", ["T204", "T207a"]),
        ("Phase 4｜整合、穩健性與工廠情境", ["T208d", "T305b", "T306b"]),
        ("Phase 5｜工程品質與交付", ["T402"])]
CLIP_S = 3.0


def _card(lines: list[tuple[str, int, tuple]], bg=(18, 24, 38)) -> np.ndarray:
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    y = 150
    for txt, sz, col in lines:
        f = font(sz)
        d.text(((W - d.textlength(txt, font=f)) / 2, y), txt, fill=col, font=f)
        y += int(sz * 1.9)
    return np.asarray(im)


def _clip_frames(mp4: Path, tid: str, title: str, metric: str, phase: str) -> list[np.ndarray]:
    rd = imageio.get_reader(str(mp4))
    meta = rd.get_meta_data()
    fps = meta.get("fps", 15)
    n = rd.count_frames()
    dur = n / fps
    t0 = max(0.0, min(0.4 * dur, dur - CLIP_S))
    out = []
    for k in range(int(CLIP_S * FPS)):
        t = t0 + k / FPS
        idx = int(min(n - 1, round(t * fps)))
        fr = Image.fromarray(rd.get_data(idx))
        fr.thumbnail((W, H - 110))
        im = Image.new("RGB", (W, H), (12, 14, 20))
        im.paste(fr, ((W - fr.width) // 2, 40 + (H - 110 - fr.height) // 2))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 38], fill=(28, 36, 56))
        d.text((12, 8), phase, fill=(150, 190, 255), font=font(18))
        d.rectangle([0, H - 70, W, H], fill=(28, 36, 56))
        d.text((14, H - 64), f"{tid}  {title}", fill=(255, 220, 120), font=font(20))
        d.text((14, H - 33), metric, fill=(225, 228, 232), font=font(16))
        out.append(np.asarray(im))
    rd.close()
    return out


def make_video():
    rows = _rows()
    cat = ds.load_catalog()
    _, tasks = ds.parse_roadmap((DOCS / "ROADMAP.md").read_text(encoding="utf-8"))
    title = {t.id: t.title for t in tasks}
    j = json.loads((DOCS / "test-reports" / "data" / f"{DATE}_T404.json").read_text(encoding="utf-8"))
    frames: list[np.ndarray] = []
    intro = _card([("六軸機械手臂模擬系統｜技術總報告", 34, (255, 220, 120)),
                   ("T404 · docs/FINAL_REPORT.md", 22, (150, 190, 255)),
                   ("模型 → 製程 → 強化學習 → 主動判斷 → 工程品質", 22, (225, 228, 232)),
                   ("畫面為各任務的 PyBullet 離屏渲染；字幕指標皆可溯源到測試報告", 16, (150, 155, 165))])
    frames += [intro] * int(3 * FPS)
    keys = []
    for phase, ids in REEL:
        for tid in ids:
            m = cat[tid]["metrics"][0]
            metric = f"{m['label']}：{m['value']}"
            fr = _clip_frames(_main_mp4(tid, rows), tid, title.get(tid, ""), metric, phase)
            keys.append((tid, fr[len(fr) // 2]))
            frames += fr
    a = j["audit"]
    pc = j["perturbation"]["by_class"]["significant"]
    outro = _card([("總報告的數字都可溯源", 32, (255, 220, 120)),
                   (f"{a['claims']} 個數值記號 → {a['sources']} 個出處檔案，不可溯源 {len(a['trace_errors'])} 個", 22, (225, 228, 232)),
                   (f"負對照（significant 最後一位 +1）抓到 {pc['caught']}/{pc['total']}", 20, (225, 228, 232)),
                   (f"任務涵蓋 {a['coverage']['done_leaves']} 項 · 圖 {a['figures']} · 表 {a['tables']} · 文獻 {a['refs']['references']}", 20, (150, 190, 255))])
    frames += [outro] * int(4 * FPS)
    mp4 = PFX.with_suffix(".mp4")
    imageio.mimwrite(str(mp4), frames, fps=FPS, codec="libx264", quality=None,
                     output_params=["-crf", "27", "-preset", "slow"], macro_block_size=2)
    # GIF 預覽：前段（開場＋Phase 1–2），寬 480、5 fps
    gif = PFX.with_suffix(".gif")
    sub = [Image.fromarray(f).resize((480, 270), Image.LANCZOS) for f in frames[: int(27 * FPS): FPS // GIF_FPS]]
    pal = [s.convert("P", palette=Image.ADAPTIVE, colors=96) for s in sub]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    for tid, fr in keys:
        if tid in ("T111", "T305b", "T306b"):
            Image.fromarray(fr).save(f"{PFX}_key_{tid}.png", optimize=True)
    dur = len(frames) / FPS
    info = {"mp4": mp4.name, "duration_s": round(dur, 1), "fps": FPS, "size": [W, H],
            "mp4_mb": round(mp4.stat().st_size / 1e6, 2), "gif_mb": round(gif.stat().st_size / 1e6, 2),
            "gif_s": round(len(sub) / GIF_FPS, 1),
            "clips": [{"phase": ph, "tasks": ids} for ph, ids in REEL], "clip_s": CLIP_S,
            "keys": [f"{PFX.name}_key_{t}.png" for t, _ in keys if t in ("T111", "T305b", "T306b")]}
    (DOCS / "test-reports" / "data" / f"{DATE}_T404_media.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"影片 {mp4.name}：{dur:.1f} s、{info['mp4_mb']} MB；GIF {info['gif_mb']} MB")
    return dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", action="store_true")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    both = not (a.figs or a.video)
    if a.figs or both:
        fig_architecture(Path(f"{PFX}_architecture.png"))
        fig_phase2(Path(f"{PFX}_phase2.png"))
        pairs = fig_trad_vs_rl(Path(f"{PFX}_trad_vs_rl.png"))
        print("圖 9 方法：", pairs)
        if (DOCS / "test-reports" / "data" / f"{DATE}_T404.json").exists():
            fig_audit(Path(f"{PFX}_audit.png"))
        for p in sorted(MEDIA.glob(f"{DATE}_T404_*.png")):
            print(p.name, f"{p.stat().st_size / 1e3:.0f} kB")
    if a.video or both:
        make_video()


if __name__ == "__main__":
    main()
