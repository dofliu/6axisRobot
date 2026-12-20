"""T402 文件網站：由 ROADMAP、測試報告索引與人工整理的摘要目錄產生 GitHub Pages 首頁。

資料來源（皆在 repo 內，產生結果只由這些檔案決定，不含產生時刻）：

* ``docs/ROADMAP.md``：階段、任務編號、標題、狀態（``[x]``/``[~]``/``[ ]``/``[!]``）、子項關係。
* ``docs/test-reports/INDEX.md``：每份報告的日期、任務、檔名、動畫/圖檔連結、當時的測試通過數。
* ``docs/site/catalog.json``：每個已完成任務的一句話摘要與關鍵指標。每個指標附 ``quote``——
  必須在該任務的測試報告原文中逐字出現（忽略空白與 Markdown 強調符號），``value`` 必須是 ``quote`` 的子字串，
  因此網站上的數字都可追溯到報告（`verify_catalog`，由 tests/test_docsite.py 強制）。
* ``docs/qa/*.md``：驗證與整備報告清單。

輸出 ``docs/index.html``（單檔：內嵌 ``docsite.css``/``docsite.js``、無外部資源）與 ``docs/.nojekyll``
（GitHub Pages 以 main 分支 /docs 目錄原樣提供檔案，不經 Jekyll）。動畫縮圖 ``docs/site/thumbs/*.jpg``
由主要 MP4 的 40 % 時刻擷取（`make_thumbs`）。
報告連結指向 GitHub 的 blob 頁（Markdown 由 GitHub 渲染），動畫/圖檔用相對路徑（由 Pages 直接提供）。
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/dofliu/6axisRobot"
BLOB = REPO_URL + "/blob/main/"
SITE_URL = "https://dofliu.github.io/6axisRobot/"
CATALOG = DOCS / "site" / "catalog.json"
THUMBS = DOCS / "site" / "thumbs"
OUT = DOCS / "index.html"
THUMB_W = 480  # 縮圖寬度 [px]
THUMB_AT = 0.4  # 擷取時刻（片長比例）
SUMMARY_MAX = 90  # 一句話摘要字數上限

# 任務編號：T601、T601a，或第三層子項 T601b1（T601b 再拆）
_ITEM = re.compile(r"^(\s*)- \[([ x~!])\] \*\*([TF]\d{3}(?:[a-z]\d?)?)\s+(.+?)\*\*(.*)$")
_PHASE = re.compile(r"^## Phase (\d+)｜(.+)$")
_ID = re.compile(r"([TF]\d{3}(?:[a-z]\d?)?)")
STATUS = {"x": "done", "~": "wip", " ": "todo", "!": "blocked"}
STATUS_ZH = {"done": "完成", "wip": "進行中", "todo": "未開始", "blocked": "受阻"}


@dataclass
class Task:
    id: str
    title: str
    status: str
    phase: int
    parent: str | None = None
    children: list[str] = field(default_factory=list)
    desc: str = ""

    @property
    def is_fix(self) -> bool:
        return self.id.startswith("F")


@dataclass
class Report:
    date: str
    id: str
    label: str
    file: str  # docs/test-reports/ 下的檔名
    media: list[str]  # 相對 docs/ 的路徑
    passed: int | None

    @property
    def mp4(self) -> str | None:
        v = [m for m in self.media if m.endswith(".mp4")]
        return v[-1] if v else None

    @property
    def gif(self) -> str | None:
        v = [m for m in self.media if m.endswith(".gif")]
        return v[-1] if v else None

    @property
    def figures(self) -> list[str]:
        return [m for m in self.media if m.endswith(".png")]


# ---------------------------------------------------------------- 解析
def parse_roadmap(text: str) -> tuple[list[tuple[int, str]], list[Task]]:
    """回傳 (階段 [(編號, 名稱)], 任務清單)。
    縮排的項目是上方最近一個縮排較淺項目的子項（可多層：T601 → T601b → T601b1）。"""
    phases: list[tuple[int, str]] = []
    tasks: list[Task] = []
    stack: list[tuple[int, Task]] = []  # (縮排, 任務)：目前祖先鏈
    for line in text.splitlines():
        m = _PHASE.match(line)
        if m:
            phases.append((int(m.group(1)), m.group(2).split("（")[0].strip()))
            stack = []
            continue
        m = _ITEM.match(line)
        if not m:
            continue
        indent, st, tid, title, rest = m.groups()
        t = Task(tid, title.strip(), STATUS[st], phases[-1][0] if phases else 0, desc=_desc(rest))
        while stack and stack[-1][0] >= len(indent):
            stack.pop()
        if stack:
            t.parent = stack[-1][1].id
            stack[-1][1].children.append(t.id)
        stack.append((len(indent), t))
        tasks.append(t)
    return phases, tasks


def _desc(rest: str) -> str:
    """ROADMAP 項目冒號後的說明（去掉相依）；用於未完成項目的卡片。"""
    s = rest.strip()
    if "：" in s:
        s = s[s.rindex("：") + 1:] if s.startswith("（") else s.split("：", 1)[1]
    s = re.split(r"相依：", s)[0].strip().rstrip("。；，、 ")
    return s


def _strip_md(s: str) -> str:
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    return s.replace("**", "").replace("`", "").replace("\\|", "|").strip()


def parse_index(text: str) -> list[Report]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("| 20"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) < 4:
            raise ValueError(f"INDEX 列欄位不足：{line[:80]}")
        d, label, rep, res = cells[0], cells[1], cells[2], " | ".join(cells[3:])
        m = _ID.match(_strip_md(label))
        f = re.findall(r"\(([^)]+\.md)\)", rep)
        if not m or not f:
            raise ValueError(f"INDEX 列無法解析任務或報告：{line[:80]}")
        media = [p.replace("../", "", 1) for p in re.findall(r"\]\(([^)]+)\)", res)
                 if p.startswith("../media/")]
        nums = [int(x) for x in re.findall(r"(\d+) passed", res)]
        rows.append(Report(d, m.group(1), _strip_md(label), f[0], media, max(nums) if nums else None))
    return rows


def load_catalog(path: Path = CATALOG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


# ---------------------------------------------------------------- 指標溯源
def norm(s: str) -> str:
    """比對用正規化：去掉所有空白、Markdown 強調/程式碼符號與表格跳脫。"""
    s = s.replace("\\|", "|").replace("**", "").replace("`", "")
    return re.sub(r"\s+", "", s)


@lru_cache(maxsize=512)
def _report_text(path: str, mtime_ns: int) -> str:
    return norm(Path(path).read_text(encoding="utf-8"))


def report_text(path: Path) -> str:
    """正規化後的報告全文（依路徑與修改時間快取）。"""
    return _report_text(str(path), path.stat().st_mtime_ns)


def reports_for(tid: str, rows: list[Report], catalog: dict) -> list[Report]:
    """任務的報告（INDEX 順序；catalog 可用 ``reports`` 指定其他任務的報告，例 T001 由 T002 驗證）。"""
    want = catalog.get(tid, {}).get("reports")
    if want:
        return [r for r in rows if r.file in want]
    return [r for r in rows if r.id == tid]


def verify_catalog(tasks: list[Task], rows: list[Report], catalog: dict,
                   reports_dir: Path = DOCS / "test-reports") -> list[str]:
    """回傳所有問題（空清單＝通過）：缺條目、多餘條目、摘要過長、指標不可溯源。"""
    errs = []
    leaves = {t.id: t for t in tasks if not t.children}
    for t in leaves.values():
        if t.status == "done" and t.id not in catalog:
            errs.append(f"{t.id}: 已完成但 catalog.json 無條目")
    for tid, e in catalog.items():
        if tid not in leaves:
            errs.append(f"{tid}: catalog 條目不在 ROADMAP 的葉項目中")
            continue
        s = e.get("summary", "")
        if not s or len(s) > SUMMARY_MAX:
            errs.append(f"{tid}: 摘要為空或超過 {SUMMARY_MAX} 字（{len(s)}）")
        reps = reports_for(tid, rows, catalog)
        if leaves[tid].status == "done" and not reps:
            errs.append(f"{tid}: 已完成但找不到報告")
        gone = [r.file for r in reps if not (reports_dir / r.file).is_file()]
        errs += [f"{tid}: 報告檔不存在 {f}" for f in gone]
        text = "\n".join(report_text(reports_dir / r.file) for r in reps if r.file not in gone)
        ms = e.get("metrics", [])
        if leaves[tid].status == "done" and not 2 <= len(ms) <= 4:
            errs.append(f"{tid}: 關鍵指標需 2–4 個（{len(ms)}）")
        for k, mt in enumerate(ms):
            q, v = norm(mt.get("quote", "")), norm(mt.get("value", ""))
            if not mt.get("label") or not v:
                errs.append(f"{tid}#{k}: 指標缺 label/value")
            if v not in q:
                errs.append(f"{tid}#{k}: value「{mt.get('value')}」不在 quote 內")
            if len(q) < 6 or q not in text:
                errs.append(f"{tid}#{k}: quote 不在報告原文中：「{mt.get('quote')}」")
    return errs


def perturbation_control(tasks: list[Task], rows: list[Report], catalog: dict,
                         reports_dir: Path = DOCS / "test-reports") -> dict:
    """負對照：把每個指標 value 的第一個數字 +1（mod 10）並同步改 quote，看驗證器是否抓到。

    抓不到＝竄改後的字串剛好也在報告原文中（例如表格裡另一格的數字），回傳這些案例供檢視。
    """
    total, missed = 0, []
    for tid, e in catalog.items():
        for k, m in enumerate(e.get("metrics", [])):
            mm = re.search(r"\d", m["value"])
            if not mm:
                continue
            nv = m["value"][:mm.start()] + str((int(mm.group(0)) + 1) % 10) + m["value"][mm.end():]
            cat = json.loads(json.dumps(catalog))
            cat[tid]["metrics"][k].update(value=nv, quote=m["quote"].replace(m["value"], nv, 1))
            total += 1
            if not any(x.startswith(f"{tid}#{k}:") for x in verify_catalog(tasks, rows, cat, reports_dir)):
                missed.append(f"{tid}#{k}: {m['value']} → {nv}")
    return {"total": total, "caught": total - len(missed), "missed": missed}


def _hex(c: str) -> list[float]:
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def contrast(fg: str, bg: str) -> float:
    """WCAG 2.x 對比 (L1 + 0.05)/(L2 + 0.05)，相對亮度 L = 0.2126R + 0.7152G + 0.0722B（sRGB 線性化）。"""
    def lum(c):
        r, g, b = (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in _hex(c))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    a, b = sorted((lum(fg), lum(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def theme_tokens(css: str | None = None) -> tuple[dict, dict]:
    """CSS 色票 → (淺色, 深色) {名稱: #rrggbb}。"""
    css = CSS if css is None else css
    light = dict(re.findall(r"--([\w-]+):(#[0-9a-f]{6})", css.split("@media")[0]))
    block = re.search(r':root\[data-theme="dark"\]\{([^}]*)\}', css).group(1)
    return light, dict(re.findall(r"--([\w-]+):(#[0-9a-f]{6})", block))


# 文字色與其實際背景（WCAG AA 一般文字需 ≥ 4.5）
TEXT_PAIRS = [("ink", "bg"), ("ink", "panel"), ("muted", "panel"), ("muted", "bg"), ("muted", "chip"),
              ("ink", "chip"), ("accent", "panel"), ("accent", "bg"), ("done", "panel"), ("wip", "panel"),
              ("todo", "panel"), ("fix", "panel"), ("fix", "bg")]


# ---------------------------------------------------------------- 網站模型
@dataclass
class Card:
    task: Task
    entry: dict
    reports: list[Report]
    parent_title: str | None

    @property
    def main(self) -> Report | None:
        return self.reports[-1] if self.reports else None

    @property
    def thumb(self) -> str | None:
        r = self.main
        return thumb_path(r) if r is not None and r.mp4 else None


def thumb_path(r: Report) -> str:
    return f"site/thumbs/{Path(r.file).stem}.jpg"


def collect(root: Path = ROOT, strict: bool = True) -> dict:
    """解析全部來源。strict=False 只在草稿時用（catalog 問題改存 ``model["errors"]`` 而不丟例外）。"""
    docs = root / "docs"
    phases, tasks = parse_roadmap((docs / "ROADMAP.md").read_text(encoding="utf-8"))
    rows = parse_index((docs / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    catalog = load_catalog(docs / "site" / "catalog.json")
    errs = verify_catalog(tasks, rows, catalog, docs / "test-reports")
    if errs and strict:
        raise ValueError("catalog.json 檢查失敗：\n" + "\n".join(errs))
    titles = {t.id: t.title for t in tasks}
    cards = [Card(t, catalog.get(t.id, {}), reports_for(t.id, rows, catalog),
                  titles.get(t.parent) if t.parent else None)
             for t in tasks if not t.children]
    leaves = [c.task for c in cards]
    qa = sorted(p.name for p in (docs / "qa").glob("*.md"))
    dates = [r.date for r in rows]
    passed = [(r.date, r.passed, r.id) for r in rows if r.passed is not None]
    stats = {
        "done": sum(t.status == "done" for t in leaves),
        "total": len(leaves),
        "reports": len(rows),
        "qa": len(qa),
        "tests": passed[-1][1] if passed else 0,
        "videos": len(list((docs / "media").glob("*.mp4"))),
        "first": min(dates),
        "last": max(dates + [q[:10] for q in qa]),
        "metrics": sum(len(c.entry.get("metrics", [])) for c in cards),
    }
    return {"phases": phases, "cards": cards, "rows": rows, "qa": qa, "passed": passed, "stats": stats,
            "errors": errs}


# ---------------------------------------------------------------- 縮圖
def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - 退回系統 ffmpeg
        return shutil.which("ffmpeg") or "ffmpeg"


def _duration(mp4: Path) -> float:
    out = subprocess.run([_ffmpeg(), "-i", str(mp4)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    if not m:
        raise RuntimeError(f"讀不到片長：{mp4}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def make_thumbs(model: dict, docs: Path = DOCS, force: bool = False) -> list[Path]:
    """主要 MP4 的 40 % 時刻 → 寬 480 px JPEG（品質 ≈ q:v 5）。已存在者略過（除非 force）。"""
    made = []
    for c in model["cards"]:
        r = c.main
        if r is None or not r.mp4:
            continue
        out = docs / thumb_path(r)
        if out.exists() and not force:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        src = docs / r.mp4
        t = THUMB_AT * _duration(src)
        subprocess.run([_ffmpeg(), "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"scale={THUMB_W}:-2", "-q:v", "5", str(out)], check=True)
        made.append(out)
    return made


# ---------------------------------------------------------------- HTML
def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _blob(path: str) -> str:
    return BLOB + path


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def growth_svg(passed: list[tuple[str, int, str]], phase_starts: list[tuple[str, str]]) -> str:
    """測試通過數隨日期成長（INDEX「N passed」欄）的內嵌 SVG。"""
    if len(passed) < 2:
        return ""
    W, H, L, R, T, B = 720, 230, 44, 16, 14, 34
    d0, d1 = passed[0][0], passed[-1][0]
    span = max(1, _days(d0, d1))
    ymax = (max(p for _, p, _ in passed) // 100 + 1) * 100

    def x(d):
        return L + (W - L - R) * _days(d0, d) / span

    def y(v):
        return T + (H - T - B) * (1 - v / ymax)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="growth-t" class="growth">',
           '<title id="growth-t">自動測試通過數隨開發日期成長</title>']
    for v in range(0, ymax + 1, 100):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="gl"/>'
                   f'<text x="{L - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>')
    for d, name in phase_starts:
        if d0 <= d <= d1:
            right = x(d) > W - R - 40
            out.append(f'<line x1="{x(d):.1f}" x2="{x(d):.1f}" y1="{T}" y2="{H - B}" class="phase"/>'
                       f'<text x="{x(d) + (-4 if right else 4):.1f}" y="{T + 10}" class="tick" '
                       f'text-anchor="{"end" if right else "start"}">{_e(name)}</text>')
    pts = " ".join(f"{x(d):.1f},{y(v):.1f}" for d, v, _ in passed)
    out.append(f'<polyline points="{pts}" class="line"/>')
    for d, v, tid in passed:
        out.append(f'<circle cx="{x(d):.1f}" cy="{y(v):.1f}" r="3" class="dot"><title>{_e(d)} {_e(tid)}：'
                   f'{v} passed</title></circle>')
    for d in (d0, d1):
        out.append(f'<text x="{x(d):.1f}" y="{H - 12}" class="tick" '
                   f'text-anchor="{"start" if d == d0 else "end"}">{_e(d)}</text>')
    out.append("</svg>")
    return "".join(out)


def _card_html(c: Card) -> str:
    t, e, r = c.task, c.entry, c.main
    words = " ".join([t.id, t.title, e.get("summary", t.desc), c.parent_title or ""]
                     + [m["label"] + " " + m["value"] for m in e.get("metrics", [])])
    cls = f"card {t.status}" + (" fix" if t.is_fix else "")
    h = [f'<article class="{cls}" id="{_e(t.id)}" data-text="{_e(words.lower())}">']
    if c.thumb:
        h.append(f'<a class="thumb" href="{_e(r.mp4)}" data-video="{_e(r.mp4)}" '
                 f'data-title="{_e(t.id + " " + t.title)}">'
                 f'<img src="{_e(c.thumb)}" alt="{_e(t.id)} 動畫畫面" loading="lazy" decoding="async">'
                 f'<span class="play" aria-hidden="true">▶</span></a>')
    else:
        h.append(f'<div class="thumb none" aria-hidden="true"><span>{_e(t.id)}</span></div>')
    h.append('<div class="body">')
    h.append(f'<p class="meta"><span class="id">{_e(t.id)}</span>'
             f'<span class="st {t.status}">{STATUS_ZH[t.status]}</span>'
             + (f'<span class="date">{_e(r.date)}</span>' if r else "") + "</p>")
    h.append(f"<h3>{_e(t.title)}</h3>")
    if c.parent_title:
        h.append(f'<p class="parent">屬於 {_e(t.parent)} {_e(c.parent_title)}</p>')
    h.append(f'<p class="sum">{_e(e.get("summary") or t.desc)}</p>')
    if e.get("metrics"):
        h.append('<dl class="kpi">')
        for m in e["metrics"]:
            h.append(f'<div><dt>{_e(m["label"])}</dt><dd>{_e(m["value"])}</dd></div>')
        h.append("</dl>")
    links = []
    if r:
        links.append(f'<a href="{_e(_blob("docs/test-reports/" + r.file))}">報告</a>')
        if r.mp4:
            links.append(f'<a href="{_e(r.mp4)}">MP4</a>')
        if r.gif:
            links.append(f'<a href="{_e(r.gif)}">GIF</a>')
        for k, fig in enumerate(r.figures, 1):
            links.append(f'<a href="{_e(fig)}">圖 {k}</a>')
    h.append('<p class="links">' + "".join(links) + "</p>")
    if len(c.reports) > 1:
        h.append(f'<details class="more"><summary>階段報告 {len(c.reports) - 1} 份</summary><ul>')
        for o in c.reports[:-1]:
            url = _e(_blob("docs/test-reports/" + o.file))
            h.append(f'<li><a href="{url}">{_e(o.date)}　{_e(o.file)}</a>'
                     + (f'（<a href="{_e(o.mp4)}">MP4</a>）' if o.mp4 else "") + "</li>")
        h.append("</ul></details>")
    h.append("</div></article>")
    return "".join(h)


CSS = (Path(__file__).with_name("docsite.css")).read_text(encoding="utf-8")

JS = (Path(__file__).with_name("docsite.js")).read_text(encoding="utf-8")

PHASE_NOTE = {
    1: "自寫運動學與動力學、軌跡、控制器、夾爪、場景與指令介面，並與 PyBullet 逐項比對。",
    2: "工廠常見製程：搬運、取放、碼垛、輸送帶追蹤、銲接、噴塗、鎖螺絲、拋光、插入、避障、分類與上下料。",
    3: "Gymnasium 環境與 SAC/PPO 訓練、傳統 vs RL 比較，以及行為樹、失敗偵測與恢復的主動判斷層。",
    4: "故障注入、感知閉環、動力學失配、高階指令、30 分鐘班次與人機協作安全；含 QA 與開發中發現的修正項。",
    5: "測試分層、文件網站、使用手冊與技術總報告。",
}


def render_html(model: dict) -> str:
    st, phases, cards = model["stats"], model["phases"], model["cards"]
    first_date = {}
    for c in cards:
        if c.main and c.task.phase not in first_date:
            first_date[c.task.phase] = min(r.date for r in c.reports)
    starts = [(first_date[n], f"P{n}") for n, _ in phases if n in first_date and n > 1]
    h = ['<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width,initial-scale=1">',
         "<title>6axisRobot 六軸手臂模擬</title>",
         '<meta name="description" content="具物理與數學模型基礎的六軸機械手臂模擬系統：'
         '各任務摘要、關鍵指標、動畫與測試報告。">',
         '<meta name="color-scheme" content="light dark">',
         f"<style>{CSS}</style></head><body>"]
    tiles = [(f'{st["done"]} / {st["total"]}', "Roadmap 項目完成"), (st["reports"], "測試報告"),
             (st["tests"], "自動測試（最新報告）"), (st["videos"], "模擬動畫 MP4"),
             (st["qa"], "驗證與整備報告"),
             (f'{st["first"][5:]}–{st["last"][5:]}', f'開發期間（{st["first"][:4]}）')]
    h.append('<header class="top"><div class="wrap"><h1>6axisRobot 六軸機械手臂模擬系統</h1>'
             '<p class="lead">UR5 類六軸手臂：自寫運動學與動力學、PyBullet 物理與碰撞、'
             "工廠製程任務、強化學習，以及能偵測失敗、自行恢復與依高階指令排程的主動判斷層。每一項都附可重現的量化測試報告與動畫；"
             "本頁的數字都摘自各報告原文。</p>"
             '<div class="stats">'
             + "".join(f'<div class="stat"><b>{_e(v)}</b><span>{_e(k)}</span></div>' for v, k in tiles)
             + "</div></div></header>")
    h.append('<nav class="bar" aria-label="階段導覽"><div class="wrap">')
    h.append('<div class="chips">')
    for n, name in phases:
        h.append(f'<a class="ph" href="#phase{n}">P{n} {_e(name)}</a>')
    h.append('</div><input id="q" type="search" placeholder="搜尋任務、方法或指標（例：SAC、碰撞、T305）" '
             'aria-label="搜尋任務"></div></nav><main class="wrap">')
    h.append('<div class="chart"><h2>自動測試數量</h2><p>每份報告提交時 <code>pytest</code> 通過的測試數'
             "（取自測試報告索引）；虛線為各階段第一份報告。</p>"
             + growth_svg(model["passed"], starts) + "</div>")
    h.append('<p id="empty" class="empty">沒有符合的任務。</p>')
    for n, name in phases:
        pc = [c for c in cards if c.task.phase == n]
        if not pc:
            continue
        done = sum(c.task.status == "done" for c in pc)
        h.append(f'<section class="phase" id="phase{n}"><h2>Phase {n}｜{_e(name)}</h2>'
                 f'<p class="phase-note">{_e(PHASE_NOTE.get(n, ""))}（完成 {done}/{len(pc)}）</p>')
        main = [c for c in pc if not c.task.is_fix]
        fixes = [c for c in pc if c.task.is_fix]
        h.append('<div class="grid">' + "".join(_card_html(c) for c in main) + "</div>")
        if fixes:
            h.append('<h3 class="group">品質修正（QA 與開發中發現的問題）</h3>')
            h.append('<div class="grid">' + "".join(_card_html(c) for c in fixes) + "</div>")
        h.append("</section>")
    h.append("</main>")
    qa = "".join(f'<li><a href="{_e(_blob("docs/qa/" + q))}">{_e(q[:-3])}</a></li>' for q in model["qa"])
    docs = [("docs/ROADMAP.md", "ROADMAP"), ("docs/PROGRESS.md", "PROGRESS"),
            ("docs/test-reports/INDEX.md", "測試報告索引"), ("README.md", "README（安裝與測試）")]
    h.append('<footer><div class="wrap">'
             f'<p>原始碼與完整文件：<a href="{REPO_URL}">GitHub dofliu/6axisRobot</a>｜'
             + "｜".join(f'<a href="{_blob(p)}">{k}</a>' for p, k in docs) + "</p>"
             f'<details><summary>驗證與整備（QA）報告 {len(model["qa"])} 份</summary><ul>{qa}</ul></details>'
             "<p>本頁由 <code>scripts/t402_site.py</code> 依 ROADMAP、測試報告索引與 "
             "<code>docs/site/catalog.json</code> 產生"
             f'（資料至 {_e(st["last"])}；{st["metrics"]} 個關鍵指標皆附報告原文出處並由測試檢查）。</p>'
             "</div></footer>")
    h.append('<dialog id="player" aria-label="動畫播放"><div class="dbar"><span class="dt"></span>'
             '<button type="button">關閉</button></div>'
             '<video controls playsinline preload="none"></video></dialog>')
    h.append(f"<script>{JS}</script></body></html>\n")
    return "".join(h)


def build(root: Path = ROOT, write: bool = True, strict: bool = True) -> tuple[str, dict]:
    model = collect(root, strict)
    page = render_html(model)
    if write:
        (root / "docs" / "index.html").write_text(page, encoding="utf-8")
        (root / "docs" / ".nojekyll").write_text("", encoding="utf-8")
    return page, model


def local_links(page: str) -> list[str]:
    """頁面中的相對連結（href/src，不含 #錨點與外部網址）。"""
    out = []
    for m in re.finditer(r'(?:href|src|data-video)="([^"]+)"', page):
        u = html.unescape(m.group(1))
        if u.startswith(("http://", "https://", "#", "mailto:")):
            continue
        out.append(u)
    return out


def blob_links(page: str) -> list[str]:
    """指向本 repo blob 頁的連結 → repo 內相對路徑。"""
    return [html.unescape(m.group(1)) for m in re.finditer(r'href="' + re.escape(BLOB) + r'([^"#]+)"', page)]
