"""T402 文件網站：摘要指標可溯源到報告原文、頁面為最新、連結全部存在、HTML 結構與可及性。"""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from sixaxis import docsite as ds

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@pytest.fixture(scope="module")
def built():
    page, model = ds.build(ROOT, write=False)
    return page, model


def _repo():
    phases, tasks = ds.parse_roadmap((DOCS / "ROADMAP.md").read_text(encoding="utf-8"))
    rows = ds.parse_index((DOCS / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    return phases, tasks, rows, ds.load_catalog()


# ------------------------------------------------------------------ 實際 repo
def test_catalog_traceable_to_reports():
    """每個已完成葉項目都有條目；每個指標的 quote 逐字在該任務報告中、value ⊂ quote。"""
    _, tasks, rows, catalog = _repo()
    assert ds.verify_catalog(tasks, rows, catalog) == []
    done = [t for t in tasks if not t.children and t.status == "done"]
    assert len(done) >= 50 and all(t.id in catalog for t in done)


def test_index_html_up_to_date(built):
    page, _ = built
    assert (DOCS / "index.html").read_text(encoding="utf-8") == page, \
        "docs/index.html 過期：執行 PYTHONPATH=. python3 scripts/t402_site.py"
    assert (DOCS / ".nojekyll").exists()
    assert ds.build(ROOT, write=False)[0] == page  # 決定性（不含產生時刻）


def test_all_links_resolve(built):
    page, _ = built
    local = ds.local_links(page)
    blobs = ds.blob_links(page)
    assert len(local) > 100 and len(blobs) > 50
    assert [u for u in local if not (DOCS / u).is_file()] == []
    assert [u for u in blobs if not (ROOT / u).is_file()] == []
    external = set(re.findall(r'(?:href|src)="(https?://[^"]+)"', page))
    assert all(u.startswith(ds.REPO_URL) for u in external), external


def test_every_report_and_qa_linked(built):
    page, model = built
    blobs = set(ds.blob_links(page))
    reports = {f"docs/test-reports/{p.name}" for p in (DOCS / "test-reports").glob("*.md")
               if p.name != "INDEX.md"}
    assert reports <= blobs, sorted(reports - blobs)
    assert len(model["rows"]) == len(reports)
    qa = {f"docs/qa/{p.name}" for p in (DOCS / "qa").glob("*.md")}
    assert qa <= blobs


def test_every_task_and_metric_on_page(built):
    page, model = built
    _, tasks, _, catalog = _repo()
    for t in tasks:
        if t.children:
            continue
        assert f'id="{t.id}"' in page
        for m in catalog.get(t.id, {}).get("metrics", []):
            assert ds._e(m["value"]) in page
    st = model["stats"]
    assert st["done"] == sum(t.status == "done" for t in tasks if not t.children)
    assert st["reports"] == len(model["rows"]) and st["tests"] == model["passed"][-1][1]


def test_thumbnails(built):
    from PIL import Image

    _, model = built
    thumbs = {c.thumb for c in model["cards"] if c.thumb}
    assert len(thumbs) >= 45
    for t in thumbs:
        p = DOCS / t
        assert p.is_file(), t
        assert p.stat().st_size <= 60_000, (t, p.stat().st_size)
        with Image.open(p) as im:
            assert im.format == "JPEG" and im.width == ds.THUMB_W


class _Tags(HTMLParser):
    VOID = {"meta", "img", "input", "br", "link", "source", "line", "circle", "polyline", "hr"}

    def __init__(self):
        super().__init__()
        self.stack, self.errors, self.imgs, self.ids, self.tags = [], [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "img":
            self.imgs.append(a)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"</{tag}> 不配對（堆疊 {self.stack[-3:]}）")
        else:
            self.stack.pop()


def test_html_structure_and_accessibility(built):
    page, _ = built
    p = _Tags()
    p.feed(page)
    assert p.errors == [] and p.stack == []
    assert len(p.ids) == len(set(p.ids)), "id 重複"
    assert page.startswith("<!doctype html><html lang=\"zh-Hant\">")
    assert '<meta name="viewport" content="width=device-width,initial-scale=1">' in page
    assert re.search(r"<title>[^<]{4,}</title>", page)
    assert p.imgs and all(i.get("alt") and i.get("loading") == "lazy" for i in p.imgs)
    assert not any(t == "link" or (t == "script" and "src" in a) for t, a in p.tags), "不得載入外部資源"
    assert "@media (prefers-color-scheme:dark)" in page


def test_text_contrast_wcag_aa():
    """文字色與其實際背景的對比 ≥ 4.5（WCAG AA 一般文字），淺色與深色主題皆然。"""
    assert ds.contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert ds.contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)
    for theme in ds.theme_tokens():
        for fg, bg in ds.TEXT_PAIRS:
            assert ds.contrast(theme[fg], theme[bg]) >= 4.5, (fg, bg, theme[fg], theme[bg])


# ------------------------------------------------------------------ 合成資料
ROADMAP = """# ROADMAP
## Phase 1｜模型（附註）
- [x] **T001 甲**：說明一。相依：無
- [~] **T002 乙**：拆為：
  - [x] **T002a 乙一**（細節）
  - [ ] **T002b 乙二**：待做。相依：T002a
  續行說明（不是項目）
## Phase 2｜任務
- [!] **F001 修正：丙**：受阻
"""


def test_parse_roadmap_synthetic():
    phases, tasks = ds.parse_roadmap(ROADMAP)
    assert phases == [(1, "模型"), (2, "任務")]
    by = {t.id: t for t in tasks}
    assert [t.id for t in tasks] == ["T001", "T002", "T002a", "T002b", "F001"]
    assert by["T002"].children == ["T002a", "T002b"] and by["T002a"].parent == "T002"
    assert (by["T001"].status, by["T002"].status, by["T002b"].status, by["F001"].status) == \
        ("done", "wip", "todo", "blocked")
    assert by["F001"].phase == 2 and by["F001"].is_fix and not by["T001"].is_fix
    assert by["T002b"].desc == "待做"


def test_parse_roadmap_nested_third_level():
    """T601b1：子項再拆（T601 → T601b → T601b1/T601b2）；葉項目只剩最內層，INDEX 編號也認得 T601b1。"""
    text = ("## Phase 7｜延伸\n- [~] **T601 跨引擎**：說明\n  - [x] **T601a 一致性**（完成）：說明\n"
            "  - [~] **T601b 接觸**：說明\n    - [x] **T601b1 夾持**（完成）：說明\n"
            "    - [ ] **T601b2 力控**：待做\n"
            "- [ ] **T602 預算**：說明\n")
    _, tasks = ds.parse_roadmap(text)
    by = {t.id: t for t in tasks}
    assert [t.id for t in tasks] == ["T601", "T601a", "T601b", "T601b1", "T601b2", "T602"]
    assert by["T601"].children == ["T601a", "T601b"] and by["T601b"].children == ["T601b1", "T601b2"]
    assert by["T601b1"].parent == "T601b" and by["T602"].parent is None
    assert [t.id for t in tasks if not t.children] == ["T601a", "T601b1", "T601b2", "T602"]
    row = "| 2026-12-20 | T601b1 夾持接觸 | [r](2026-12-20_T601b1.md) | 9 passed |"
    assert ds.parse_index(row)[0].id == "T601b1"


def test_parse_index_synthetic():
    text = ("| 日期 | 任務 | 報告 | 結果 |\n|---|---|---|---|\n"
            "| 2026-01-02 | T001 甲（**最終**：a \\| b） | [2026-01-02_T001.md](2026-01-02_T001.md) | "
            "12 passed、fast 5 passed；動畫 [GIF](../media/x.gif)／[MP4](../media/x.mp4)；"
            "[圖](../media/x_a.png) |\n")
    (r,) = ds.parse_index(text)
    assert (r.date, r.id, r.file, r.passed) == ("2026-01-02", "T001", "2026-01-02_T001.md", 12)
    assert (r.mp4, r.gif, r.figures) == ("media/x.mp4", "media/x.gif", ["media/x_a.png"])
    assert "a | b" in r.label
    with pytest.raises(ValueError):
        ds.parse_index("| 2026-01-02 | 沒有編號 | 無 | 無 |\n")


def _synthetic(tmp_path, catalog):
    phases, tasks = ds.parse_roadmap(ROADMAP)
    r1 = "# T001\n成功率 **97.5 %**（39/40）、誤差 0.12 mm\n"
    (tmp_path / "2026-01-02_T001.md").write_text(r1, encoding="utf-8")
    r2 = "# T002a\n| 項 | 值 |\n| 週期 | 4.2 s |\n"
    (tmp_path / "2026-01-03_T002a.md").write_text(r2, encoding="utf-8")
    rows = ds.parse_index(
        "| 2026-01-02 | T001 甲 | [r](2026-01-02_T001.md) | 1 passed |\n"
        "| 2026-01-03 | T002a 乙一 | [r](2026-01-03_T002a.md) | 2 passed |\n")
    return ds.verify_catalog(tasks, rows, catalog, tmp_path)


GOOD = {
    "T001": {"summary": "甲", "metrics": [
        {"label": "成功率", "value": "97.5 %", "quote": "成功率 97.5 %（39/40）"},
        {"label": "誤差", "value": "0.12 mm", "quote": "誤差 0.12 mm"}]},
    "T002a": {"summary": "乙一", "metrics": [
        {"label": "週期", "value": "4.2 s", "quote": "| 週期 | 4.2 s |"},
        {"label": "週期2", "value": "4.2", "quote": "週期 | 4.2 s"}]},
}


def test_verify_catalog_accepts_traceable(tmp_path):
    assert _synthetic(tmp_path, GOOD) == []


@pytest.mark.parametrize("mutate, expect", [
    (lambda c: c.pop("T002a"), "T002a: 已完成但 catalog.json 無條目"),
    (lambda c: c["T001"]["metrics"][0].update(quote="成功率 98.5 %（39/40）", value="98.5 %"),
     "quote 不在報告原文中"),
    (lambda c: c["T001"]["metrics"][0].update(value="99 %"), "不在 quote 內"),
    (lambda c: c["T001"]["metrics"][1].update(quote="0.12", value="0.12"), "quote 不在報告原文中"),  # 太短
    (lambda c: c["T001"].update(summary="長" * 91), "摘要為空或超過"),
    (lambda c: c["T001"]["metrics"].pop(), "關鍵指標需 2–4 個"),
    (lambda c: c.update(T002={"summary": "父項", "metrics": []}), "不在 ROADMAP 的葉項目中"),
])
def test_verify_catalog_detects_problems(tmp_path, mutate, expect):
    cat = json.loads(json.dumps(GOOD))
    mutate(cat)
    errs = _synthetic(tmp_path, cat)
    assert any(expect in e for e in errs), errs


def test_verify_catches_digit_perturbation():
    """負對照：把每個真實指標的第一個數字改掉（quote 同步），驗證器應抓到（偶然仍在原文中者除外，≥ 95 %）。"""
    _, tasks, rows, catalog = _repo()
    r = ds.perturbation_control(tasks, rows, catalog)
    assert r["total"] >= 140 and r["caught"] / r["total"] >= 0.95, r


def test_growth_svg():
    pts = [("2026-01-01", 10, "T001"), ("2026-01-03", 30, "T002"), ("2026-01-03", 35, "T003"),
           ("2026-01-09", 120, "T004")]
    svg = ds.growth_svg(pts, [("2026-01-03", "P2")])
    assert svg.count("<circle") == 4 and "P2" in svg
    xy = [tuple(map(float, p.split(","))) for p in re.search(r'points="([^"]+)"', svg).group(1).split()]
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    assert xs == sorted(xs) and ys == sorted(ys, reverse=True)  # 時間往右、數量往上
    assert ds.growth_svg(pts[:1], []) == ""
