"""T404 技術總報告 ``docs/FINAL_REPORT.md``：數值溯源檢查與自動產生段落。

總報告不重新執行任何實驗，所有數字都摘自各任務的測試報告（那些數字來自實際執行，見各報告的可重現指令）。
為了讓「摘錄」可以被機器檢查，本模組定義一個簡單的溯源規則（`verify`）：

* 報告本文切成**區塊**：段落、清單項目（含縮排續行）、表格列。區塊的**出處**＝區塊內的相對連結
  （指向 repo 內的 ``.md``/``.py``/``.json`` 檔案）∪ 上層清單項目的連結 ∪（表格列）表格前一段說明文字的連結。
* 區塊內每個**數值記號**（``NUM``：十進位/科學記號，前後不接英文字母或數字，故 ``T002``、``UR5``、``J2``、
  ``2.5D`` 不算）都必須以**完整記號**出現在出處檔案中（``SRC_NUM``，千分位逗號先移除）。
  有數字卻沒有出處的區塊也算錯。
* 不檢查：標題、圍欄程式碼、行內程式碼、``$…$`` 數學式、HTML 註解、連結網址、圖片、日期、``Phase N``、
  ``§N``、``第 N 章/節``、``表 N``/``圖 N``/``式 (N)``、文獻引用 ``[N]``，以及 ``<!-- nocheck -->`` …
  ``<!-- /nocheck -->`` 之間（參考文獻、由程式產生的索引；後者另由 `generate` 比對是否最新）。

這是必要條件而非充分條件：小整數（例如 3）幾乎在任何報告中都找得到。`perturbation_control` 把每個記號的
最後一位數字 +1（mod 10）後重新查核，量化此規則對「抄錯數字」的偵測力（依記號類別分開統計）。

其他檢查：相對連結與錨點存在（`check_links`）、每個已完成 ROADMAP 葉項目在本文出現並連到自己的報告
（`check_coverage`）、圖/表編號連續且都有說明（`captions`）、文獻引用與清單一致且每筆文獻確實在專案中被引用
（`check_references`：第一作者姓氏須出現在該筆所附的專案檔案中）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from sixaxis import docsite as ds

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPORT = DOCS / "FINAL_REPORT.md"
SOURCE_SUFFIX = (".md", ".py", ".json", ".txt", ".log")

NUM = re.compile(r"(?<![A-Za-z_\d.])(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![A-Za-z_\d]|\.\d)")
SRC_NUM = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?!\d)")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
_EXEMPT = [
    re.compile(r"<!--.*?-->", re.S),
    re.compile(r"`[^`]*`"),
    re.compile(r"\$[^$\n]+\$"),
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"Phase\s*\d+(?:\s*[–-]\s*\d+)?"),
    re.compile(r"§\s*[\d.]+"),
    re.compile(r"(?:第\s*)?\d+(?:\.\d+)*\s*(?:章|節)"),
    re.compile(r"^\s*(?:[-*+>]|\d+\.)\s+", re.M),
    re.compile(r"(?:表|圖|式|附錄)\s*\(?\d+\)?(?:\s*[–、-]\s*\d+)*"),
    re.compile(r"\[\d+(?:\s*[,，–-]\s*\d+)*\]"),
]
_NOCHECK = re.compile(r"<!--\s*nocheck\s*-->.*?<!--\s*/nocheck\s*-->", re.S)
_AUTO = re.compile(r"(<!--\s*auto:(\w+)\s*-->\n)(.*?)(<!--\s*/auto:\2\s*-->)", re.S)


# ---------------------------------------------------------------- 文字處理
def norm_num(s: str) -> str:
    """千分位逗號移除（1,000 → 1000），其餘不變。"""
    return _THOUSANDS.sub("", s)


def strip_code(text: str) -> str:
    """把圍欄程式碼區塊換成同樣行數的空行（保留行號）。"""
    out, fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
            out.append("")
            continue
        out.append("" if fence else line)
    return "\n".join(out)


def blank_nocheck(text: str) -> str:
    """``<!-- nocheck -->`` 區段換成同樣行數的空行。"""
    return _NOCHECK.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def claim_text(s: str) -> str:
    """區塊中要檢查數字的部分：去掉豁免樣式、連結網址與圖片，連結文字保留。"""
    s = _LINK.sub(lambda m: " " if m.group(1) else f" {m.group(2)} ", s)
    for p in _EXEMPT:
        s = p.sub(" ", s)
    return norm_num(s)


def numbers(s: str) -> list[str]:
    return NUM.findall(claim_text(s))


@lru_cache(maxsize=1024)
def _source_tokens(path: str, mtime_ns: int) -> frozenset[str]:
    return frozenset(SRC_NUM.findall(norm_num(Path(path).read_text(encoding="utf-8", errors="replace"))))


def source_tokens(path: Path) -> frozenset[str]:
    return _source_tokens(str(path), path.stat().st_mtime_ns)


def resolve(target: str, base: Path = DOCS) -> Path | None:
    """相對連結 → repo 內檔案（去掉 #錨點）；外部網址、純錨點回傳 None。"""
    if re.match(r"^[a-z]+:", target) or target.startswith("#"):
        return None
    p = (base / target.split("#")[0]).resolve()
    return p


def link_targets(s: str, base: Path = DOCS) -> list[Path]:
    out = []
    for m in _LINK.finditer(s):
        if m.group(1):
            continue
        p = resolve(m.group(3), base)
        if p is not None and p.suffix in SOURCE_SUFFIX:
            out.append(p)
    return out


# ---------------------------------------------------------------- 區塊切分
@dataclass
class Block:
    line: int  # 1 起算
    kind: str  # para / item / row
    text: str
    parents: list["Block"] = field(default_factory=list)  # 上層清單項目（出處向下繼承）
    extra: list[str] = field(default_factory=list)  # 表格列：表格前一段（表說）的文字

    def sources(self, base: Path = DOCS) -> list[Path]:
        seen, out = set(), []
        for s in [self.text, *self.extra, *(b.text for b in self.parents)]:
            for p in link_targets(s, base):
                if p not in seen:
                    seen.add(p)
                    out.append(p)
        return out


_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+\.)\s+")


def blocks(text: str) -> list[Block]:
    """把 Markdown 本文切成區塊（標題、程式碼、nocheck 區段不產生區塊）。"""
    lines = blank_nocheck(strip_code(text)).splitlines()
    out: list[Block] = []
    stack: list[tuple[int, Block]] = []  # (縮排, 清單項目)
    cur: Block | None = None
    prev = ""  # 上一個完成區塊的文字（表格的表說）
    table: list[str] | None = None  # 目前表格列繼承的文字

    def flush():
        nonlocal cur, prev
        if cur is not None:
            out.append(cur)
            prev = cur.text
            cur = None

    for i, raw in enumerate(lines, 1):
        line = raw.rstrip()
        if not line.strip():
            flush()
            table = None
            continue
        if re.match(r"^#{1,6}\s", line):
            flush()
            stack, prev, table = [], "", None
            continue
        if line.lstrip().startswith("|"):
            if table is None:
                flush()
                table = [prev]
            if not re.fullmatch(r"[\s:|-]+", line.strip()):
                out.append(Block(i, "row", line, [b for _, b in stack], list(table)))
            continue
        table = None
        m = _ITEM.match(line)
        if m:
            flush()
            ind = len(m.group(1))
            while stack and stack[-1][0] >= ind:
                stack.pop()
            cur = Block(i, "item", line, [b for _, b in stack])
            stack.append((ind, cur))
            continue
        if cur is not None:
            cur.text += "\n" + line
            continue
        if stack and raw.startswith(" "):
            # 清單項目被空行隔開的縮排續行段落：屬於該項目
            cur = Block(i, "item", line, [b for _, b in stack])
            continue
        stack = []
        cur = Block(i, "para", line)
    flush()
    return out


# ---------------------------------------------------------------- 溯源檢查
@dataclass
class Claim:
    line: int
    token: str
    sources: list[Path]
    found: bool


def _units(b: Block, base: Path) -> list[tuple[str, list[Path]]]:
    """區塊 → (文字, 出處) 單元。段落/清單項目再以「。」切句：句內有出處連結就只用句內連結，
    否則用整個區塊（含上層項目）的連結；表格列用列內連結＋表說連結。"""
    if b.kind == "row":
        return [(b.text, b.sources(base))]
    whole = b.sources(base)
    out = []
    for sent in re.split(r"(?<=。)", b.text):
        own = list(dict.fromkeys(link_targets(sent, base)))
        out.append((sent, own or whole))
    return out


def claims(text: str, base: Path = DOCS) -> tuple[list[Claim], list[str]]:
    """回傳 (所有數值記號的查核結果, 結構錯誤)。"""
    out, errs = [], []
    for b in blocks(text):
        for sent, srcs in _units(b, base):
            toks = numbers(sent)
            if not toks:
                continue
            missing = [p for p in srcs if not p.is_file()]
            errs += [f"第 {b.line} 行：出處檔案不存在 {p}" for p in missing]
            srcs = [p for p in srcs if p.is_file()]
            if not srcs:
                errs.append(f"第 {b.line} 行：有數字 {toks[:6]} 但沒有出處連結：{sent.strip()[:80]}")
                continue
            pool = frozenset().union(*(source_tokens(p) for p in srcs))
            out += [Claim(b.line, t, srcs, t in pool) for t in toks]
    return out, errs


def verify(text: str, base: Path = DOCS) -> list[str]:
    cs, errs = claims(text, base)
    for c in cs:
        if not c.found:
            names = "、".join(p.name for p in c.sources)
            errs.append(f"第 {c.line} 行：數字 {c.token} 不在出處 {names} 中")
    return errs


def token_class(t: str) -> str:
    """significant：含小數點、科學記號或 ≥ 3 位數字；small：其餘（1–2 位整數）。"""
    if "." in t or "e" in t.lower() or len(t) >= 3:
        return "significant"
    return "small"


def perturb(t: str) -> str:
    """最後一位數字 +1（mod 10）；科學記號改尾數最後一位。"""
    mant = re.split(r"[eE]", t)[0]
    k = max(i for i, ch in enumerate(mant) if ch.isdigit())
    return t[:k] + str((int(t[k]) + 1) % 10) + t[k + 1:]


def perturbation_control(text: str, base: Path = DOCS) -> dict:
    """負對照：每個已通過的記號改最後一位後，是否仍「恰好」在出處中（＝漏抓）。"""
    cs, _ = claims(text, base)
    res = {"significant": [0, 0], "small": [0, 0]}
    missed = []
    for c in cs:
        if not c.found:
            continue
        nt = perturb(c.token)
        pool = frozenset().union(*(source_tokens(p) for p in c.sources))
        cls = token_class(c.token)
        res[cls][0] += 1
        if nt not in pool:
            res[cls][1] += 1
        elif cls == "significant":
            missed.append(f"第 {c.line} 行 {c.token} → {nt}")
    tot = sum(v[0] for v in res.values())
    caught = sum(v[1] for v in res.values())
    return {"total": tot, "caught": caught,
            "by_class": {k: {"total": v[0], "caught": v[1]} for k, v in res.items()},
            "missed_significant": missed}


@lru_cache(maxsize=1024)
def _line_tokens(path: str, mtime_ns: int) -> tuple[frozenset[str], ...]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return tuple(frozenset(SRC_NUM.findall(norm_num(x))) for x in text.splitlines())


def cooccurrence(text: str, base: Path = DOCS) -> dict:
    """輔助統計（不作為通過條件）：significant 記號是否與同一句/列的另一個數字出現在出處的**同一行**，
    以及在此較嚴格規則下的竄改偵測率。數字分散在報告不同行時（例如表格的不同列）本規則不成立，所以只統計。"""
    n = ok = single = pert = caught = 0
    for b in blocks(text):
        for sent, srcs in _units(b, base):
            toks = numbers(sent)
            srcs = [p for p in srcs if p.is_file()]
            if not toks or not srcs:
                continue
            lines = [ls for p in srcs for ls in _line_tokens(str(p), p.stat().st_mtime_ns)]
            uniq = set(toks)
            for t in toks:
                if token_class(t) != "significant":
                    continue
                n += 1
                others = uniq - {t}
                if not others:
                    single += 1
                    continue
                if any(t in ls and ls & others for ls in lines):
                    ok += 1
                    nt = perturb(t)
                    pert += 1
                    caught += not any(nt in ls and ls & others for ls in lines)
    return {"significant": n, "cooccur": ok, "alone": single, "perturbed": pert, "caught": caught}


# ---------------------------------------------------------------- 連結、涵蓋、圖表、文獻
def slug(heading: str) -> str:
    """GitHub 標題錨點（同 tests/test_manual.py）。"""
    s = heading.strip().lower()
    s = "".join(ch for ch in s if ch.isalnum() or ch in " -_")
    return s.replace(" ", "-")


def anchors(text: str) -> set[str]:
    out = set()
    for line in strip_code(text).splitlines():
        if m := re.match(r"^#{1,6}\s+(.*)$", line):
            out.add(slug(m.group(1)))
    return out


def check_links(text: str, base: Path = DOCS, root: Path = ROOT) -> tuple[list[str], dict]:
    """所有相對連結/圖片的檔案存在、本文錨點存在。回傳 (錯誤, 統計)。"""
    errs, n_rel, n_ext, n_img = [], 0, 0, 0
    anc = anchors(text)
    body = strip_code(text)
    body = re.sub(r"`[^`\n]*`", " ", body)
    for m in _LINK.finditer(body):
        tgt = m.group(3)
        if re.match(r"^[a-z]+:", tgt):
            n_ext += 1
            continue
        if tgt.startswith("#"):
            if tgt[1:] not in anc:
                errs.append(f"錨點不存在：{tgt}")
            continue
        n_rel += 1
        n_img += bool(m.group(1))
        p = resolve(tgt, base)
        if p is None or not p.exists():
            errs.append(f"連結目標不存在：{tgt}")
        elif not p.is_relative_to(root):
            errs.append(f"連結指向 repo 外：{tgt}")
        elif "#" in tgt and p.suffix == ".md" and \
                tgt.split("#", 1)[1] not in anchors(p.read_text(encoding="utf-8")):
            errs.append(f"錨點不存在：{tgt}")
    return errs, {"relative": n_rel, "external": n_ext, "images": n_img}


def body_text(text: str) -> str:
    """本文（去掉自動產生區段與 nocheck 區段），供涵蓋檢查。"""
    return blank_nocheck(_AUTO.sub(lambda m: m.group(1) + m.group(4), text))


def check_coverage(text: str, root: Path = ROOT) -> tuple[list[str], dict]:
    """每個已完成的 ROADMAP 葉項目：任務編號出現在本文，且本文連到它的報告（catalog 可指定他項報告）。"""
    _, tasks = ds.parse_roadmap((root / "docs" / "ROADMAP.md").read_text(encoding="utf-8"))
    rows = ds.parse_index((root / "docs" / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    catalog = ds.load_catalog(root / "docs" / "site" / "catalog.json")
    body = body_text(text)
    linked = {m.group(3).split("#")[0].split("/")[-1] for m in _LINK.finditer(body)}
    errs, done = [], [t for t in tasks if not t.children and t.status == "done"]
    for t in done:
        if not re.search(rf"(?<![A-Za-z0-9]){re.escape(t.id)}(?![0-9a-z])", body):
            errs.append(f"{t.id}: 本文未提及")
        reps = ds.reports_for(t.id, rows, catalog)
        if reps and not any(r.file in linked for r in reps):
            errs.append(f"{t.id}: 本文沒有連到報告（{reps[0].file}）")
    n_rep = sum(1 for r in rows if r.file in linked)
    return errs, {"done_leaves": len(done), "reports_linked": n_rep, "reports_total": len(rows)}


_FIG = re.compile(r"^\*\*圖\s*(\d+)\*\*[：:](.+)$", re.M)
_TAB = re.compile(r"^\*\*表\s*(\d+)\*\*[：:](.+)$", re.M)


def captions(text: str) -> tuple[list[str], list[tuple[int, str, str]], list[tuple[int, str]]]:
    """圖說「**圖 N**：…」緊接在圖片下一行；表說「**表 N**：…」在表格前。編號須 1..N 連續。

    回傳 (錯誤, 圖 [(N, 說明, 圖檔)], 表 [(N, 說明)])。
    """
    body = strip_code(text)  # 自動段落保留（表 1 的表格由程式產生），HTML 註解行略過
    lines = [x for x in body.splitlines() if not re.fullmatch(r"\s*<!--.*-->\s*", x)]
    figs, tabs, errs = [], [], []
    for i, line in enumerate(lines):
        if m := _FIG.match(line):
            prev = next((x for x in reversed(lines[:i]) if x.strip()), "")
            im = re.match(r"^!\[[^\]]*\]\(([^)]+)\)", prev.strip())
            if not im:
                errs.append(f"圖 {m.group(1)} 的圖說上一行不是圖片")
            figs.append((int(m.group(1)), m.group(2).strip(), im.group(1) if im else ""))
        if m := _TAB.match(line):
            nxt = next((x for x in lines[i + 1:] if x.strip()), "")
            if not nxt.lstrip().startswith("|"):
                errs.append(f"表 {m.group(1)} 的表說下一段不是表格")
            tabs.append((int(m.group(1)), m.group(2).strip()))
    imgs = len(re.findall(r"^!\[", body, re.M))
    if imgs != len(figs):
        errs.append(f"圖片 {imgs} 張但圖說 {len(figs)} 個")
    for name, seq in (("圖", figs), ("表", tabs)):
        if [n for n, *_ in seq] != list(range(1, len(seq) + 1)):
            errs.append(f"{name}編號不連續：{[n for n, *_ in seq]}")
    return errs, figs, tabs


_BIB = re.compile(r"^\[(\d+)\]\s+(.+)$", re.M)


def bibliography(text: str) -> dict[int, str]:
    m = re.search(r"<!--\s*bib\s*-->(.*?)<!--\s*/bib\s*-->", text, re.S)
    return {int(k): v for k, v in _BIB.findall(m.group(1))} if m else {}


def check_references(text: str, base: Path = DOCS) -> tuple[list[str], dict]:
    """本文引用 [N] ⊆ 文獻清單、清單每筆都被引用、每筆附專案用處連結且第一作者姓氏出現在該檔案。"""
    bib = bibliography(text)
    errs = [] if bib else ["找不到文獻清單（<!-- bib --> … <!-- /bib -->）"]
    body = re.sub(r"<!--\s*bib\s*-->.*?<!--\s*/bib\s*-->", "", strip_code(text), flags=re.S)
    body = re.sub(r"`[^`\n]*`", " ", body)
    cited: set[int] = set()
    for m in re.finditer(r"(?<!\])\[(\d+(?:\s*[,，–-]\s*\d+)*)\](?!\()", body):
        for part in re.split(r"\s*[,，]\s*", m.group(1)):
            a, _, b = part.partition("–") if "–" in part else part.partition("-")
            cited.update(range(int(a), int(b or a) + 1))
    errs += [f"引用 [{n}] 不在文獻清單" for n in sorted(cited - bib.keys())]
    errs += [f"文獻 [{n}] 未被引用" for n in sorted(bib.keys() - cited)]
    if bib and sorted(bib) != list(range(1, len(bib) + 1)):
        errs.append("文獻編號不連續")
    for n, entry in bib.items():
        srcs = [p for p in link_targets(entry, base) if p.is_file()]
        surname = re.split(r"[ ,.(:]", entry.replace("*", "").strip(), maxsplit=1)[0]
        if not srcs:
            errs.append(f"文獻 [{n}] 沒有專案用處連結")
        elif not any(surname in p.read_text(encoding="utf-8") for p in srcs):
            errs.append(f"文獻 [{n}] 第一作者/機構「{surname}」不在所附專案檔案中")
    return errs, {"references": len(bib), "cited": len(cited & bib.keys())}


# ---------------------------------------------------------------- 自動產生段落
def _rel(p: str) -> str:
    return p  # INDEX 的媒體路徑已相對 docs/


def gen_stats(root: Path = ROOT) -> str:
    docs = root / "docs"
    phases, tasks = ds.parse_roadmap((docs / "ROADMAP.md").read_text(encoding="utf-8"))
    rows = ds.parse_index((docs / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    leaves = [t for t in tasks if not t.children]
    done = [t for t in leaves if t.status == "done"]
    fixes = [t for t in done if t.is_fix]
    media = docs / "media"
    n_mp4 = len(list(media.glob("*.mp4")))
    n_gif = len(list(media.glob("*.gif")))
    n_png = len(list(media.glob("*.png")))
    qa = sorted((docs / "qa").glob("*.md"))
    py = sorted((root / "sixaxis").glob("*.py"))
    sloc = sum(len([x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]) for p in py)
    tests = sorted((root / "tests").glob("test_*.py"))
    passed = [r.passed for r in rows if r.passed]
    dates = sorted(r.date for r in rows)
    lines = [
        "| 項目 | 數量 |",
        "|---|---:|",
        f"| Roadmap 階段 | {len(phases)} |",
        f"| 已完成葉項目（含 F 修正 {len(fixes)} 項） | {len(done)} / {len(leaves)} |",
        f"| 測試報告 | {len(rows)} 份（{dates[0]} 至 {dates[-1]}） |",
        f"| 驗證與整備（QA）報告 | {len(qa)} 份 |",
        f"| 動畫 MP4／GIF | {n_mp4}／{n_gif} |",
        f"| 圖檔 PNG | {n_png} |",
        f"| `sixaxis/` 模組／非空白行數 | {len(py)}／{sloc} |",
        f"| 測試檔／最近一次全套通過數 | {len(tests)}／{passed[-1] if passed else '—'} passed |",
    ]
    return "\n".join(lines) + "\n"


def _fig_label(m: str) -> str:
    """圖檔連結文字：去掉「日期_任務_」前綴（2026-11-01_T002_errors.png → errors）。"""
    st = Path(m).stem
    return st.split("_", 2)[-1] if st.count("_") >= 2 else st


def assign_figures(rows: list, media_dir: Path) -> dict[str, list[str]]:
    """每個 PNG 指派給一份報告：INDEX 列出的圖檔照列；其餘以檔名前綴（報告檔名或其動畫檔名 + "_"）
    最長者為準（例：2026-11-29_T205_final_seeds.png 屬 T205_final 而非同日的 T205）。
    回傳 {報告檔名: [相對 docs/ 路徑]}。"""
    pref: list[tuple[str, str]] = []
    for r in rows:
        for st in {r.file[:-3], *(Path(m).stem for m in r.media if m.endswith((".mp4", ".gif")))}:
            pref.append((st + "_", r.file))
    out: dict[str, list[str]] = {r.file: [m for m in r.figures] for r in rows}
    listed = {m for v in out.values() for m in v}
    for png in sorted(media_dir.glob("*.png")):
        rel = f"media/{png.name}"
        if rel in listed:
            continue
        hits = [(len(p), f) for p, f in pref if png.name.startswith(p)]
        if hits:
            out[max(hits)[1]].append(rel)
    return out


def gen_index(root: Path = ROOT) -> str:
    """附錄：每份測試報告的動畫與圖檔索引（由 INDEX.md 與媒體目錄產生）。"""
    docs = root / "docs"
    _, tasks = ds.parse_roadmap((docs / "ROADMAP.md").read_text(encoding="utf-8"))
    title = {t.id: t.title for t in tasks}
    rows = ds.parse_index((docs / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    figs = assign_figures(rows, docs / "media")
    out = ["| 日期 | 任務 | 報告 | 動畫 | 圖檔 |", "|---|---|---|---|---|"]
    for r in rows:
        anim = "、".join(f"[{Path(m).suffix[1:].upper()}]({_rel(m)})" for m in r.media
                         if m.endswith((".mp4", ".gif")))
        fl = "、".join(f"[{_fig_label(m)}]({_rel(m)})" for m in figs[r.file])
        name = title.get(r.id, "").replace("|", "\\|")
        out.append(f"| {r.date} | {r.id} {name} | [{r.file[:-3]}](test-reports/{r.file}) | "
                   f"{anim or '—'} | {fl or '—'} |")
    return "\n".join(out) + "\n"


def gen_figlist(text: str) -> str:
    """附錄：本報告的圖、表清單（由圖說/表說產生）。"""
    _, figs, tabs = captions(text)
    out = ["| 編號 | 說明 | 檔案 |", "|---|---|---|"]
    out += [f"| 圖 {n} | {c} | [{Path(f).name}]({f}) |" for n, c, f in figs]
    out += [f"| 表 {n} | {c} | — |" for n, c in tabs]
    return "\n".join(out) + "\n"


GENERATORS = {"stats": lambda text, root: gen_stats(root),
              "index": lambda text, root: gen_index(root),
              "figlist": lambda text, root: gen_figlist(text)}


def generate(text: str, root: Path = ROOT) -> str:
    """把 ``<!-- auto:NAME -->`` … ``<!-- /auto:NAME -->`` 之間換成程式產生的內容。"""
    def sub(m):
        fn = GENERATORS.get(m.group(2))
        if fn is None:
            raise ValueError(f"未知的自動段落 {m.group(2)}")
        return m.group(1) + fn(text, root) + m.group(4)
    return _AUTO.sub(sub, text)


def audit(text: str | None = None, root: Path = ROOT) -> dict:
    """全部檢查與統計（報告用）。"""
    text = REPORT.read_text(encoding="utf-8") if text is None else text
    base = root / "docs"
    cs, struct = claims(text, base)
    trace = struct + [f"第 {c.line} 行：數字 {c.token} 不在出處 {'、'.join(p.name for p in c.sources)} 中"
                      for c in cs if not c.found]
    link_err, link_stat = check_links(text, base, root)
    cov_err, cov_stat = check_coverage(text, root)
    cap_err, figs, tabs = captions(text)
    ref_err, ref_stat = check_references(text, base)
    srcs = sorted({p for c in cs for p in c.sources})
    by_kind: dict[str, int] = {}
    for p in srcs:
        k = ("report" if "test-reports" in p.parts and p.suffix == ".md" else
             "qa" if "qa" in p.parts else "data" if p.suffix == ".json" else
             "code" if p.suffix == ".py" else "other")
        by_kind[k] = by_kind.get(k, 0) + 1
    return {
        "lines": len(text.splitlines()),
        "chars": len(text),
        "claims": len(cs),
        "claims_by_class": {k: sum(1 for c in cs if token_class(c.token) == k)
                            for k in ("significant", "small")},
        "blocks_with_numbers": len({c.line for c in cs}),
        "sources": len(srcs),
        "sources_by_kind": by_kind,
        "trace_errors": trace,
        "link_errors": link_err, "links": link_stat,
        "coverage_errors": cov_err, "coverage": cov_stat,
        "caption_errors": cap_err, "figures": len(figs), "tables": len(tabs),
        "reference_errors": ref_err, "refs": ref_stat,
        "up_to_date": generate(text, root) == text,
    }
