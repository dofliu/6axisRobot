"""T304 高階任務指令：受控自然語言（中/英）與 JSON → 正規化任務程式 → 資源規劃（技能序列）。

本模組只做語言與規劃，不依賴物理模擬；執行層見 `sixaxis/ordercell.py`。

1. 任務（正規形，皆為 dict，鍵序固定）
   * ``{"task": "move", "cls": c, "to": d, "count": n}``：取料區類別 c（red/blue/green）的物件 n 件放到 d
     （binA/binB/tray；tray 只收紅色胚料＝補料）；``count=None`` 表示「全部」（規劃時以觀測數量具體化）。
     「分類」（sort）是 move 到類別預設料箱（blue→binA、green→binB，同 T208a `DEST`）的語法糖；
     紅色胚料沒有預設料箱，「分類紅色物件」→ INVALID_DEST（要求明確目的地）。
   * ``{"task": "tend", "count": n}``：CNC 完成 n 件加工循環（上料 → 加工 → 下料到輸送帶；T112/T208a 技能 lo
     ad/unload）。
     胚料來源：料盤優先，其次取料區紅色方塊（同 T208a `sk_load`）。``None``＝所有胚料。
   * ``{"task": "wait", "T": s}``：本階段至少持續 s 秒。

2. 程式（正規形）``{"stages": [[task, …], …]}``：階段依序執行（「然後」）；同一階段內的任務並行，
   由主動判斷層（T208a 行為樹＋機台中心派工）決定交錯順序（「同時」）。

3. 受控語言（文法以正規式實作，見 `parse_text`）
   * 子句分隔：標點 ，,；;。 與連接詞。依序連接詞（然後／接著／再／之後／完成後／隨後／最後；then／after tha
     t／
     afterwards／next／finally）→ 新階段；並行連接詞（同時／並且／並／一邊／順便；and＋動詞／while／meanwhil
     e／
     at the same time）→ 同一階段。只有標點、沒有連接詞 → 依序（保守：照書寫順序做）。
   * 中文子句：「把 [數量] 物件 放到 目的地」、「分類 [數量] [物件]」、「(幫)CNC 上料／加工 N 件」、「補料 [
     N 件]」、「等待 T 秒」；
     英文：「put/place/move [qty] OBJ into DEST」、「sort [OBJ]」、「load N parts into the CNC」、「machine
     N parts」、
     「refill the tray [with N parts]」、「wait T seconds」。
   * 數量：阿拉伯數字、中文數字（一…九十九、兩）、英文 one…twenty；未給數量＝全部（中文光桿名詞與英文 the/al
     l 同義）。
   * 物件：顏色（紅/藍/綠）＋形狀名詞（方塊=紅、長方柱=藍、圓柱=綠，或泛稱物件/零件）；顏色與形狀矛盾 → UNKN
     OWN_OBJECT。
   * 不在文法內的句子一律拒絕（SYNTAX），**不猜測**——寧可要求改寫，不執行誤解的指令。

4. 錯誤碼（`OrderError.code`）
   * 語言層：SYNTAX（無法解析）、UNKNOWN_OBJECT（不存在的類別/顏色）、INVALID_DEST（目的地不合法）、
     RANGE（數量/時間超出範圍）、MISSING（缺件數）、AMBIGUOUS（數量搭配多個類別）。
   * 規劃層（需場景觀測，`plan_program`）：INSUFFICIENT（物件/胚料不足）、
     CAPACITY（料箱 2 格、料盤空格不足）、
     CONFLICT（同一階段兩個任務爭用同一批物件；各自可行、合起來不可行）、
     BLOCKED（幾何：要取的物件被指令未提到的物件擋住，夾爪放不下；需相機偵測，由執行層 `OrderCell` 檢查）。

5. 規劃（`plan_program`）：以觀測庫存（相機各類別數、料盤存在感測器、料箱已用格數）逐階段模擬資源，
   具體化「全部」、分配胚料來源（料盤 / 取料區）、檢查可行性，
   輸出每階段預期技能數（sort/refill/load/unload），
   供執行層的配額與「拆解正確性」檢查。

DSL 與 JSON 的關係：JSON 可直接寫正規形 ``{"stages": [[…]]}``，或 ``{"tasks": [t1, {"parallel": [t2, t3]}, …
]}``
（依序，parallel 成一個階段）；JSON 任務也接受 ``sort``（預設目的地）與 ``refill``（＝move red→tray）語法糖。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

CLS = ("red", "blue", "green")
BINS = ("binA", "binB")
DESTS = ("binA", "binB", "tray")
DEFAULT_BIN = {"blue": "binA", "green": "binB"}
SORTABLE = ("blue", "green")
BIN_CAP = 2  # T208a 料箱：每箱 2 個投放點（`taskcell.bin_slot`）
N_POCKETS = 4  # 料盤 2×2 格
MAX_COUNT = 20
MAX_WAIT = 600.0

LANG_CODES = ("SYNTAX", "UNKNOWN_OBJECT", "INVALID_DEST", "RANGE", "MISSING", "AMBIGUOUS")
PLAN_CODES = ("INSUFFICIENT", "CAPACITY", "CONFLICT", "BLOCKED")


class OrderError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        clause: int | None = None,
        text: str | None = None,
        stage: int | None = None,
    ):
        loc = (
            f"子句 {clause + 1}「{text}」"
            if clause is not None
            else (f"階段 {stage + 1}" if stage is not None else "")
        )
        super().__init__(f"{code}: {message}" + (f"（{loc}）" if loc else ""))
        self.code, self.message, self.clause, self.text, self.stage = code, message, clause, text, stage

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "clause": self.clause,
            "text": self.text,
            "stage": self.stage,
        }


# ====================================================================== 任務建構與驗證
def move(cls: str, to: str, count: int | None = None) -> dict:
    return {"task": "move", "cls": cls, "to": to, "count": count}


def tend(count: int | None) -> dict:
    return {"task": "tend", "count": count}


def wait(T: float) -> dict:
    return {"task": "wait", "T": float(T)}


def _check_count(n, ci=None, text=None, allow_none=True):
    if n is None:
        if not allow_none:
            raise OrderError("MISSING", "需指定件數", ci, text)
        return None
    if isinstance(n, bool) or not isinstance(n, int):
        raise OrderError("SYNTAX", f"件數需為正整數或 all（{n!r}）", ci, text)
    if not 1 <= n <= MAX_COUNT:
        raise OrderError("RANGE", f"件數 {n} 超出 1–{MAX_COUNT}", ci, text)
    return n


def _check_move(cls, to, ci=None, text=None):
    if cls not in CLS:
        raise OrderError("UNKNOWN_OBJECT", f"沒有類別 {cls!r}（可用 {', '.join(CLS)}）", ci, text)
    if to == "belt":
        raise OrderError("INVALID_DEST", "輸送帶只接收加工成品，請用上料/加工指令", ci, text)
    if to not in DESTS:
        raise OrderError("INVALID_DEST", f"沒有目的地 {to!r}（可用 {', '.join(DESTS)}）", ci, text)
    if to == "tray" and cls != "red":
        raise OrderError("INVALID_DEST", "料盤格只放紅色胚料", ci, text)


def _norm_task(t, ci=None) -> list[dict]:
    """JSON 任務（含 sort/refill 語法糖）→ 正規任務 list。"""
    if not isinstance(t, dict) or "task" not in t:
        raise OrderError("SYNTAX", "每個任務需為含 'task' 的物件", ci)
    name = str(t["task"]).lower()
    keys = {
        "move": ("cls", "to", "count"),
        "sort": ("cls", "count"),
        "refill": ("count",),
        "tend": ("count",),
        "wait": ("T",),
    }
    if name not in keys:
        raise OrderError("SYNTAX", f"未知任務 {name!r}（可用 {', '.join(keys)}）", ci)
    for k in t:
        if k not in ("task", "id", *keys[name]):
            raise OrderError("SYNTAX", f"{name} 未知參數 {k!r}", ci)
    cnt = t.get("count")
    if isinstance(cnt, str) and cnt.lower() == "all":
        cnt = None
    if name == "wait":
        T = t.get("T")
        if isinstance(T, bool) or not isinstance(T, (int, float)):
            raise OrderError("SYNTAX" if "T" in t else "MISSING", "wait 需數值 T [s]", ci)
        if not 0 < T <= MAX_WAIT:
            raise OrderError("RANGE", f"T={T} 超出 (0, {MAX_WAIT}]", ci)
        return [wait(T)]
    if name == "tend":
        return [tend(_check_count(cnt, ci))]
    if name == "refill":
        return [move("red", "tray", _check_count(cnt, ci))]
    cls = t.get("cls", "all" if name == "sort" else None)
    if cls is None:
        raise OrderError("MISSING", f"{name} 需 cls", ci)
    classes = list(cls) if isinstance(cls, (list, tuple)) else (list(SORTABLE) if cls == "all" else [cls])
    if len(classes) > 1 and cnt is not None:
        raise OrderError("AMBIGUOUS", "件數只能搭配單一類別", ci)
    out = []
    for c in classes:
        if name == "sort":
            if c not in CLS:
                raise OrderError("UNKNOWN_OBJECT", f"沒有類別 {c!r}", ci)
            if c not in DEFAULT_BIN:
                raise OrderError("INVALID_DEST", "紅色胚料沒有預設料箱，請指定目的地", ci)
            to = DEFAULT_BIN[c]
        else:
            if "to" not in t:
                raise OrderError("MISSING", "move 需 to", ci)
            to = t["to"]
        _check_move(c, to, ci)
        out.append(move(c, to, _check_count(cnt, ci)))
    return out


def normalize(program) -> dict:
    """JSON（dict/list/字串）或 DSL 文字 → 正規形 {"stages": [[task…]…]}；不合法拋 OrderError。"""
    if isinstance(program, str):
        s = program.strip()
        if s[:1] in "[{":
            try:
                program = json.loads(s)
            except ValueError as e:
                raise OrderError("SYNTAX", f"JSON 解析失敗：{e}") from e
        else:
            return parse_text(s)
    if isinstance(program, dict) and "stages" in program:
        if set(program) - {"stages"}:
            raise OrderError("SYNTAX", "程式只接受 stages 或 tasks")
        st = program["stages"]
        if not isinstance(st, list) or not all(isinstance(x, list) and x for x in st) or not st:
            raise OrderError("SYNTAX", "stages 需為非空的任務陣列之陣列")
        return {"stages": [[u for i, t in enumerate(x) for u in _norm_task(t, i)] for x in st]}
    if isinstance(program, dict):
        if set(program) - {"tasks"}:
            raise OrderError("SYNTAX", "程式只接受 stages 或 tasks")
        program = program.get("tasks")
    if not isinstance(program, list) or not program:
        raise OrderError("SYNTAX", "程式需為非空任務陣列")
    stages = []
    for i, t in enumerate(program):
        if isinstance(t, dict) and "parallel" in t:
            if set(t) != {"parallel"} or not isinstance(t["parallel"], list) or not t["parallel"]:
                raise OrderError("SYNTAX", "parallel 需為非空任務陣列", i)
            stages.append([u for x in t["parallel"] for u in _norm_task(x, i)])
        else:
            stages.append(_norm_task(t, i))
    return {"stages": stages}


# ====================================================================== 受控語言：共用
_SIMP = str.maketrans(
    {
        "红": "紅",
        "蓝": "藍",
        "绿": "綠",
        "块": "塊",
        "个": "個",
        "机": "機",
        "盘": "盤",
        "圆": "圓",
        "长": "長",
        "后": "後",
        "时": "時",
        "并": "並",
        "将": "將",
        "类": "類",
        "补": "補",
        "带": "帶",
        "进": "進",
        "两": "兩",
        "体": "體",
        "这": "這",
        "边": "邊",
        "着": "著",
        "随": "隨",
        "结": "結",
        "种": "種",
        "颗": "顆",
        "来": "來",
        "钟": "鐘",
        "装": "裝",
        "丢": "丟",
        "里": "裡",
        "号": "號",
        "请": "請",
        "帮": "幫",
        "为": "為",
        "给": "給",
        "与": "與",
        "坯": "胚",
        "车": "車",
        "铣": "銑",
        "东": "東",
        "条": "條",
        "积": "積",
        "区": "區",
        "让": "讓",
        "挡": "擋",
        "摆": "擺",
        "归": "歸",
        "处": "處",
        "间": "間",
        "数": "數",
        "继": "繼",
        "续": "續",
    }
)
_CJK = re.compile(r"[一-鿿]")
_EN_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "zero": 0,
}
_ZH_DIG = {"零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def zh_int(s: str) -> int:
    """中文數字（0–99）或阿拉伯數字 → int；不合法拋 ValueError。"""
    if s.isdigit():
        return int(s)
    if s in _ZH_DIG:
        return _ZH_DIG[s]
    m = re.fullmatch(r"([一二兩三四五六七八九])?十([一二三四五六七八九])?", s)
    if not m:
        raise ValueError(s)
    return (_ZH_DIG[m.group(1)] if m.group(1) else 1) * 10 + (_ZH_DIG[m.group(2)] if m.group(2) else 0)


def _num(s: str):
    s = s.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s) if "." in s else int(s)
    if s in _EN_NUM:
        return _EN_NUM[s]
    return zh_int(s)


def _clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_SIMP).lower()
    return re.sub(r"\s+", " ", t).strip()


# ====================================================================== 中文
ZH_NUM = r"\d+|[一二兩三四五六七八九十]+"  # 不含「零」：避免「零件」被讀成 0 件
ZH_MW = r"(?:個|件|塊|支|根|顆|只|條|片|盒)"
ZH_ALL = r"(?:全部|所有|全數|每一個|每個|通通)"
ZH_COLOR = r"(粉紅|紅|藍|綠|黃|白|黑|橙|橘|紫|灰|粉|金|銀|棕)"
ZH_COLORS = {"紅": "red", "藍": "blue", "綠": "green"}
ZH_NOUNS = (
    ("立方塊", "red"),
    ("立方體", "red"),
    ("正方體", "red"),
    ("方塊", "red"),
    ("胚料", "red"),
    ("毛胚", "red"),
    ("胚件", "red"),
    ("原料", "red"),
    ("長方柱", "blue"),
    ("長方塊", "blue"),
    ("長方體", "blue"),
    ("方柱", "blue"),
    ("長條", "blue"),
    ("積木", "blue"),
    ("圓柱體", "green"),
    ("圓柱", "green"),
    ("圓棒", "green"),
    ("物件", "*"),
    ("零件", "*"),
    ("工件", "*"),
    ("東西", "*"),
    ("物品", "*"),
    ("物體", "*"),
    ("成品", "FIN"),
)
ZH_SEQ = (
    r"(?:等|待)?(?:這些|上述|以上|前面)?(?:都|全部)?(?:完成|做完|結束|弄完|處理完)(?:之|以)?後(?:再)?"
    r"|然後再|然後|接著再|接著|接下來|之後再|之後|隨後|再來|最後再|最後|再"
)
ZH_PAR = r"與此同時|同時|並且|並|一邊|一面|順便"
ZH_MOVE_V = (
    "放到|放進|放入|放在|放至|放回|移到|移至|移進|搬到|搬進|搬至|送到|送進|送入|送至|裝進|裝入|裝到|"
    "丟到|丟進|丟入|分到|分類到|收到|收進|補到|補進|補入|擺到|擺進|擺在"
)
ZH_MACHINE = r"cnc|加工機|機台|工具機|銑床|車床|虎鉗"


def _zh_obj(s: str, ci, text):
    """物件片語 → (count|None, classes list 或 '*')。"""
    s = re.sub(r"^(?:取料區|工作台|桌面|台面)(?:上)?(?:的)?", "", s)
    s = re.sub(r"^(?:那些|這些|那個|這個)", "", s)
    count, explicit = None, False
    m = re.match(rf"^{ZH_ALL}(?:的)?", s)
    if m:
        s, explicit = s[m.end() :], True
    else:
        m = re.match(rf"^({ZH_NUM}){ZH_MW}", s)
        if m:
            try:
                count = zh_int(m.group(1))
            except ValueError:
                raise OrderError("SYNTAX", f"無法解讀數量「{m.group(1)}」", ci, text) from None
            s = s[m.end() :]
            if count == 0:
                raise OrderError("RANGE", "件數需 ≥ 1", ci, text)
    s = re.sub(r"^(?:的)", "", s)
    colors = []
    while True:
        m = re.match(rf"^{ZH_COLOR}(?:色)?(?:的)?", s)
        if not m:
            break
        colors.append(m.group(1))
        s = s[m.end() :]
        m = re.match(r"^(?:和|與|及|跟|、|以及|或|還有)", s)
        if m:
            s = s[m.end() :]
        else:
            break
    noun = None
    if s:
        noun = next((c for w, c in ZH_NOUNS if s == w), None)
        if noun is None:
            raise OrderError("SYNTAX", f"無法解讀物件「{s}」", ci, text)
    if not colors and noun is None:
        if explicit:
            noun = "*"
        else:
            raise OrderError("SYNTAX", "缺少物件", ci, text)
    if noun == "FIN":
        raise OrderError("UNKNOWN_OBJECT", "成品由下料技能處理，不能直接搬運", ci, text)
    bad = [c for c in colors if c not in ZH_COLORS]
    if bad:
        raise OrderError("UNKNOWN_OBJECT", f"沒有{bad[0]}色物件（只有紅/藍/綠）", ci, text)
    classes = [ZH_COLORS[c] for c in colors]
    if classes and noun not in (None, "*") and any(c != noun for c in classes):
        raise OrderError("UNKNOWN_OBJECT", f"顏色與形狀不符（{'/'.join(colors)} vs {s}）", ci, text)
    if not classes:
        classes = "*" if noun == "*" else [noun]
    classes = classes if classes == "*" else list(dict.fromkeys(classes))
    if count is not None and (classes == "*" or len(classes) > 1):
        raise OrderError("AMBIGUOUS", "件數只能搭配單一類別", ci, text)
    return count, classes


def _zh_dest(s: str, ci, text) -> str:
    s = s.replace("的", "").replace(" ", "")
    m = re.fullmatch(r"(?:料箱|箱子|箱|籃子|籃)?([a-z0-9])(?:號)?(?:料箱|箱子|箱|籃子|籃)?", s)
    if m and s not in ("料箱", "箱子", "箱"):
        letter = m.group(1)
        if letter in "ab":
            return "bin" + letter.upper()
        raise OrderError("INVALID_DEST", f"沒有料箱 {letter.upper()}（只有 A/B）", ci, text)
    if re.fullmatch(r"料盤|托盤|料盤空格|盤子", s):
        return "tray"
    if re.fullmatch(r"(?:出料)?輸送帶|皮帶|輸送線", s):
        return "belt"
    if re.fullmatch(ZH_MACHINE, s):
        return "machine"
    raise OrderError(
        "INVALID_DEST" if re.search(r"箱|盤|帶|區|架", s) else "SYNTAX", f"無法解讀目的地「{s}」", ci, text
    )


def _zh_qty_noun(q: str, ci, text, allow_none: bool):
    """「3件(胚料)」「全部(胚料)」「」→ count（胚料數）；名詞須為紅色/泛稱。"""
    m = re.fullmatch(rf"(?:(?P<n>{ZH_NUM}){ZH_MW}?|(?P<all>{ZH_ALL})(?:的)?)?(?P<noun>.*)", q)
    n, al, noun = m.group("n"), m.group("all"), m.group("noun")
    if noun:
        _, classes = _zh_obj(noun, ci, text)
        if classes != "*" and classes != ["red"]:
            raise OrderError("INVALID_DEST", "只有紅色胚料可上機加工/補料", ci, text)
    if n is None:
        if al is None and not allow_none:
            raise OrderError("MISSING", "需指定件數", ci, text)
        return None
    try:
        k = zh_int(n)
    except ValueError:
        raise OrderError("SYNTAX", f"無法解讀數量「{n}」", ci, text) from None
    return _check_count(k, ci, text)


def _zh_clause(c: str, ci: int, text: str) -> list[dict]:
    c = re.sub(r"^(?:請幫我|請你|請|麻煩你|麻煩|幫我|先|然後|再)+", "", c)
    c = re.sub(r"(?:吧|喔|啊|一下|謝謝|好嗎|即可|就好|就可以了)+$", "", c)
    if not c:
        raise OrderError("SYNTAX", "空子句", ci, text)
    # 等待
    m = re.fullmatch(
        r"(?:等待|等候|等|暫停|停留|停)(\d+(?:\.\d+)?|[零一二兩三四五六七八九十]+)(?:秒鐘|秒)", c
    )
    if m:
        T = float(m.group(1)) if re.fullmatch(r"\d+(?:\.\d+)?", m.group(1)) else float(zh_int(m.group(1)))
        if not 0 < T <= MAX_WAIT:
            raise OrderError("RANGE", f"等待時間 {T} 超出 (0, {MAX_WAIT}]", ci, text)
        return [wait(T)]
    # 搬運（把 … 放到 …）
    m = re.fullmatch(
        rf"(?:把|將)(?P<obj>.+?)(?:都|全部|全都|通通)?(?P<v>{ZH_MOVE_V})(?P<dest>.+?)"
        r"(?:裡面|裡|中|內|上面|上|去)?(?P<mach>加工)?",
        c,
    ) or re.fullmatch(
        rf"(?P<obj>.+?)(?:都|全部|全都|通通)?(?P<v>{ZH_MOVE_V})(?P<dest>.+?)"
        r"(?:裡面|裡|中|內|上面|上|去)?(?P<mach>加工)?",
        c,
    )
    if m:
        count, classes = _zh_obj(m.group("obj"), ci, text)
        dest = _zh_dest(m.group("dest"), ci, text)
        if dest == "machine":
            if classes != "*" and classes != ["red"]:
                raise OrderError("INVALID_DEST", "只有紅色胚料可上機加工", ci, text)
            return [tend(_check_count(count, ci, text, allow_none=False))]
        if m.group("mach"):
            raise OrderError("SYNTAX", "「加工」只能接在機台目的地之後", ci, text)
        classes = list(CLS) if classes == "*" else classes
        out = []
        for k in classes:
            _check_move(k, dest, ci, text)
            out.append(move(k, dest, _check_count(count, ci, text)))
        return out
    # 上料 / 加工
    m = re.fullmatch(
        rf"(?:幫|替|為|給|讓|用)?(?P<m>{ZH_MACHINE})?(?:進行|做|來)?(?P<v>上下料|上料|加工|餵料|送料|進料)"
        r"(?P<q>.*)",
        c,
    )
    if m and not (m.group("m") is None and m.group("v") in ("送料", "進料") and not m.group("q")):
        return [tend(_zh_qty_noun(m.group("q"), ci, text, allow_none=False))]
    # 補料
    m = re.fullmatch(r"(?:補料盤|補充料盤|補充胚料|補胚料|補料)(?P<q>.*)", c)
    if m:
        return [move("red", "tray", _zh_qty_noun(m.group("q"), ci, text, allow_none=True))]
    # 分類
    m = re.fullmatch(r"(?:分類|歸類|歸位)(?P<obj>.*)", c) or re.fullmatch(
        r"(?:把|將)?(?P<obj>.+?)(?:都|全部|全都|通通)?(?:分類|歸類|歸位)(?:好|完)?", c
    )
    if m:
        obj = m.group("obj")
        if obj in ("", "全部", "所有", "全部物件", "所有物件", "取料區", "取料區的物件", "取料區物件"):
            count, classes = None, "*"
        else:
            count, classes = _zh_obj(obj, ci, text)
        classes = list(SORTABLE) if classes == "*" else classes
        out = []
        for k in classes:
            if k not in DEFAULT_BIN:
                raise OrderError(
                    "INVALID_DEST", "紅色胚料沒有預設料箱，請指定目的地（例如「放到料箱 A」）", ci, text
                )
            out.append(move(k, DEFAULT_BIN[k], count))
        return out
    raise OrderError("SYNTAX", "無法解析的子句", ci, text)


def _split(s: str, conn: re.Pattern) -> list[tuple[str, str]]:
    """標點分段 → 段內再以連接詞切分 → [(關係 seq/par, 子句)]。
    子句關係取其前方連接詞：含依序連接詞 → seq，只有並行連接詞 → par，沒有連接詞（只隔標點）→ seq；
    段尾的連接詞（如「…，然後，」）延續到下一段的第一個子句。conn 需有具名群組 seq。"""
    out, pending = [], None
    for seg in re.split(r"[,;。!?]|(?<!\d)\.(?!\d)", s):
        seg = seg.strip()
        if not seg:
            continue
        pos, rels, pending = 0, ([pending] if pending else []), None
        for m in conn.finditer(seg):
            piece = seg[pos : m.start()].strip()
            if piece:
                out.append(("seq" if (not out or not rels or "seq" in rels) else "par", piece))
                rels = []
            rels.append("seq" if m.group("seq") else "par")
            pos = m.end()
        piece = seg[pos:].strip()
        if piece:
            out.append(("seq" if (not out or not rels or "seq" in rels) else "par", piece))
        elif rels:
            pending = "seq" if "seq" in rels else "par"
    return out


_ZH_CONN = re.compile(rf"(?P<seq>{ZH_SEQ})|(?P<par>{ZH_PAR})")


def _zh_split(s: str) -> list[tuple[str, str]]:
    return _split(s.replace(" ", ""), _ZH_CONN)


# ====================================================================== 英文
EN_COLORS = {"red": "red", "blue": "blue", "green": "green"}
EN_OTHER = ("yellow", "white", "black", "orange", "purple", "grey", "gray", "pink", "brown")
EN_NOUNS = {
    "cube": "red",
    "blank": "red",
    "raw part": "red",
    "raw piece": "red",
    "block": "blue",
    "bar": "blue",
    "brick": "blue",
    "cylinder": "green",
    "rod": "green",
    "object": "*",
    "part": "*",
    "item": "*",
    "piece": "*",
    "thing": "*",
    "workpiece": "*",
    "finished part": "FIN",
    "finished piece": "FIN",
}
EN_VERB = (
    r"put|place|move|bring|drop|transfer|carry|take|sort|load|feed|machine|process|mill|tend|refill|fill|wait"
)
EN_GERUND = {
    "machining": "machine",
    "processing": "process",
    "milling": "mill",
    "loading": "load",
    "feeding": "feed",
    "sorting": "sort",
    "putting": "put",
    "placing": "place",
    "moving": "move",
    "bringing": "bring",
    "dropping": "drop",
    "refilling": "refill",
    "filling": "fill",
    "waiting": "wait",
    "tending": "tend",
    "transferring": "transfer",
    "carrying": "carry",
    "taking": "take",
}
EN_SEQ = r"and then|then|after that|afterwards|next|finally|once (?:that is |that's |)(?:done|finished)"
EN_PAR = r"and also|and|while|meanwhile|at the same time|simultaneously"
_EN_NUMW = "|".join(sorted(_EN_NUM, key=len, reverse=True))


def _en_noun(s: str):
    for w, c in sorted(EN_NOUNS.items(), key=lambda x: -len(x[0])):
        if s in (w, w + "s", w + "es"):
            return c
    return None


def _en_obj(s: str, ci, text):
    s = s.strip()
    if s in (
        "everything",
        "all",
        "all objects",
        "all the objects",
        "all of the objects",
        "the objects",
        "objects",
        "all items",
        "all parts",
    ):
        return None, "*"
    count, explicit = None, False
    m = re.match(rf"^(?:all of the |all the |all |every |each |the |a |an |(?P<n>\d+|{_EN_NUMW}) )", s)
    if m:
        if m.group("n"):
            count = _num(m.group("n"))
            if count == 0:
                raise OrderError("RANGE", "件數需 ≥ 1", ci, text)
        elif m.group(0) in ("a ", "an "):
            count = 1
        else:
            explicit = True
        s = s[m.end() :]
    colors = []
    while True:
        m = re.match(rf"^({'|'.join(list(EN_COLORS) + list(EN_OTHER))})\b\s*", s)
        if not m:
            break
        colors.append(m.group(1))
        s = s[m.end() :]
        m = re.match(r"^(?:and|or|&|,)\s*", s)
        if m:
            s = s[m.end() :]
        else:
            break
    s = s.strip()
    noun = None
    if s:
        noun = _en_noun(s)
        if noun is None:
            raise OrderError("SYNTAX", f"cannot parse object '{s}'", ci, text)
    if not colors and noun is None:
        if explicit:
            noun = "*"
        else:
            raise OrderError("SYNTAX", "missing object", ci, text)
    if noun == "FIN":
        raise OrderError("UNKNOWN_OBJECT", "finished parts are handled by unloading only", ci, text)
    bad = [c for c in colors if c not in EN_COLORS]
    if bad:
        raise OrderError("UNKNOWN_OBJECT", f"no {bad[0]} objects (only red/blue/green)", ci, text)
    classes = [EN_COLORS[c] for c in colors]
    if classes and noun not in (None, "*") and any(c != noun for c in classes):
        raise OrderError("UNKNOWN_OBJECT", f"color/shape mismatch ({'/'.join(colors)} vs {s})", ci, text)
    if not classes:
        classes = "*" if noun == "*" else [noun]
    classes = classes if classes == "*" else list(dict.fromkeys(classes))
    if count is not None and (classes == "*" or len(classes) > 1):
        raise OrderError("AMBIGUOUS", "a count needs a single object class", ci, text)
    return count, classes


def _en_dest(s: str, ci, text) -> str:
    s = re.sub(r"^the ", "", s.strip())
    m = re.fullmatch(r"(?:bin|box|tote|crate) ?([a-z0-9])|([a-z0-9]) ?(?:bin|box)", s)
    if m:
        letter = m.group(1) or m.group(2)
        if letter in "ab":
            return "bin" + letter.upper()
        raise OrderError("INVALID_DEST", f"no bin {letter.upper()} (only A/B)", ci, text)
    if re.fullmatch(r"tray|parts tray|pallet", s):
        return "tray"
    if re.fullmatch(r"conveyor(?: belt)?|belt|output conveyor", s):
        return "belt"
    if re.fullmatch(r"(?:cnc(?: machine)?|machine|mill|lathe|vise)(?: for machining)?", s):
        return "machine"
    raise OrderError(
        "INVALID_DEST" if re.search(r"bin|box|tray|belt|shelf|table", s) else "SYNTAX",
        f"cannot parse destination '{s}'",
        ci,
        text,
    )


def _en_qty_noun(q: str | None, ci, text, allow_none: bool):
    if q is None or not q.strip():
        if not allow_none:
            raise OrderError("MISSING", "a part count is required", ci, text)
        return None
    m = re.fullmatch(rf"(?:(?P<n>\d+|{_EN_NUMW})|(?P<all>all(?: the| of the)?))(?: (?P<noun>.+))?", q.strip())
    if not m:
        if _en_noun(re.sub(r"^(?:the|some) ", "", q.strip())) is not None:
            raise OrderError("MISSING", "a part count is required", ci, text)
        raise OrderError("SYNTAX", f"cannot parse quantity '{q}'", ci, text)
    if m.group("noun"):
        c = _en_noun(m.group("noun"))
        if c is None:
            col, cls = _en_obj(m.group("noun"), ci, text)
            c = "*" if cls == "*" else (cls[0] if cls == ["red"] else "X")
        if c not in ("red", "*"):
            raise OrderError("INVALID_DEST", "only red raw parts can be machined / put on the tray", ci, text)
    if m.group("n") is None:
        return None
    return _check_count(_num(m.group("n")), ci, text)


def _en_clause(c: str, ci: int, text: str) -> list[dict]:
    c = c.strip(" .")
    c = re.sub(r"^(?:please |first,? |firstly,? |now,? |also |then,? |next,? |finally,? )+", "", c)
    c = re.sub(r"(?:,? please| now)$", "", c).strip()
    w = c.split(" ", 1)
    if w[0] in EN_GERUND:
        c = EN_GERUND[w[0]] + (" " + w[1] if len(w) > 1 else "")
    m = re.fullmatch(
        rf"(?:wait|pause|idle)(?: for)? (\d+(?:\.\d+)?|{_EN_NUMW}) ?(?:s|sec|secs|second|seconds)", c
    )
    if m:
        T = float(_num(m.group(1)))
        if not 0 < T <= MAX_WAIT:
            raise OrderError("RANGE", f"wait time {T} out of (0, {MAX_WAIT}]", ci, text)
        return [wait(T)]
    m = re.fullmatch(
        r"(?:load|feed) (?P<q>.+?) (?:into|in|to|onto) (?:the )?(?:cnc(?: machine)?|machine|mill|lathe|vise)"
        r"(?: for machining)?",
        c,
    )
    if m:
        return [tend(_en_qty_noun(m.group("q"), ci, text, allow_none=False))]
    m = re.fullmatch(r"(?:machine|process|mill) (?P<q>.+)", c) or re.fullmatch(
        r"tend (?:the )?(?:cnc|machine)(?: (?:for|with) (?P<q>.+))?", c
    )
    if m:
        return [tend(_en_qty_noun(m.group("q"), ci, text, allow_none=False))]
    m = re.fullmatch(r"(?:refill|fill|replenish) (?:the )?tray(?: with (?P<q>.+))?", c)
    if m:
        return [move("red", "tray", _en_qty_noun(m.group("q"), ci, text, allow_none=True))]
    m = re.fullmatch(r"sort(?: (?P<obj>.+))?", c)
    if m:
        count, classes = _en_obj(m.group("obj") or "everything", ci, text)
        classes = list(SORTABLE) if classes == "*" else classes
        out = []
        for k in classes:
            if k not in DEFAULT_BIN:
                raise OrderError(
                    "INVALID_DEST", "red raw parts have no default bin; give a destination", ci, text
                )
            out.append(move(k, DEFAULT_BIN[k], count))
        return out
    m = re.fullmatch(
        r"(?:put|place|move|bring|drop|transfer|carry|take) (?P<obj>.+?) "
        r"(?:in|into|to|onto|on|inside|in to) (?P<dest>.+)",
        c,
    )
    if m:
        count, classes = _en_obj(m.group("obj"), ci, text)
        dest = _en_dest(m.group("dest"), ci, text)
        if dest == "machine":
            if classes != "*" and classes != ["red"]:
                raise OrderError("INVALID_DEST", "only red raw parts can be machined", ci, text)
            return [tend(_check_count(count, ci, text, allow_none=False))]
        classes = list(CLS) if classes == "*" else classes
        out = []
        for k in classes:
            _check_move(k, dest, ci, text)
            out.append(move(k, dest, _check_count(count, ci, text)))
        return out
    raise OrderError("SYNTAX", "cannot parse clause", ci, text)


_EN_COLOR_WORDS = "|".join(list(EN_COLORS) + list(EN_OTHER))
# 「and」：後面接顏色詞時是名詞片語並列（blue and green objects），否則視為子句並行連接詞
_EN_CONN = re.compile(
    rf"\b(?:(?P<seq>{EN_SEQ})|(?P<par>(?:and also|and)(?!\s+(?:{_EN_COLOR_WORDS})\b)"
    rf"|while|meanwhile|at the same time|simultaneously))\b"
)


def _en_split(s: str) -> list[tuple[str, str]]:
    return _split(s, _EN_CONN)


# ====================================================================== 入口
def split_clauses(text: str) -> tuple[str, list[tuple[str, str]]]:
    s = _clean(text)
    if _CJK.search(s):
        return "zh", _zh_split(s)
    return "en", _en_split(s)


def parse_text(text: str) -> dict:
    """受控語言（中/英）→ 正規形程式。"""
    lang, clauses = split_clauses(text)
    if not clauses:
        raise OrderError("SYNTAX", "空指令")
    stages: list[list[dict]] = []
    for ci, (rel, c) in enumerate(clauses):
        tasks = _zh_clause(c, ci, c) if lang == "zh" else _en_clause(c, ci, c)
        if rel == "seq" or not stages:
            stages.append(list(tasks))
        else:
            stages[-1].extend(tasks)
    return {"stages": stages}


def parse(program) -> dict:
    """同 `normalize`（文字或 JSON）。"""
    return normalize(program)


# ====================================================================== 正規形 → 文字（固定說法）
_ZH_CNAME = {"red": "紅色方塊", "blue": "藍色長方柱", "green": "綠色圓柱"}
_ZH_DNAME = {"binA": "料箱 A", "binB": "料箱 B", "tray": "料盤"}
_EN_CNAME = {"red": "red cube", "blue": "blue block", "green": "green cylinder"}
_EN_DNAME = {"binA": "bin A", "binB": "bin B", "tray": "the tray"}


def _fmt_T(T: float) -> str:
    return str(int(T)) if float(T).is_integer() else f"{T:g}"


def task_text(t: dict, lang: str = "zh") -> str:
    if lang == "zh":
        if t["task"] == "move":
            q = "全部" if t["count"] is None else f"{t['count']} 個"
            return f"把{q}{_ZH_CNAME[t['cls']]}放到{_ZH_DNAME[t['to']]}"
        if t["task"] == "tend":
            return "幫 CNC 加工全部胚料" if t["count"] is None else f"幫 CNC 上料 {t['count']} 件"
        return f"等待 {_fmt_T(t['T'])} 秒"
    if t["task"] == "move":
        n = t["count"]
        q = "all the " if n is None else f"{n} "
        noun = _EN_CNAME[t["cls"]] + ("s" if n != 1 else "")
        return f"put {q}{noun} into {_EN_DNAME[t['to']]}"
    if t["task"] == "tend":
        return "machine all raw parts" if t["count"] is None else f"load {t['count']} parts into the CNC"
    return f"wait {_fmt_T(t['T'])} seconds"


def to_text(prog: dict, lang: str = "zh") -> str:
    par, seq = ("，同時", "，然後") if lang == "zh" else (" and ", ", then ")
    return seq.join(par.join(task_text(t, lang) for t in st) for st in prog["stages"])


# ====================================================================== 規劃（資源模擬 → 技能序列）
@dataclass
class Inventory:
    """觀測庫存：取料區各類別數（相機）、料盤胚料數（存在感測器）、料箱已用格數、輸送帶成品數。"""

    bench: dict = field(default_factory=lambda: {"red": 0, "blue": 0, "green": 0})
    tray: int = 0
    bins: dict = field(default_factory=lambda: {"binA": 0, "binB": 0})
    bin_items: dict = field(default_factory=lambda: {"binA": Counter(), "binB": Counter()})
    belt: int = 0

    def copy(self) -> Inventory:
        return Inventory(
            dict(self.bench),
            self.tray,
            dict(self.bins),
            {k: Counter(v) for k, v in self.bin_items.items()},
            self.belt,
        )

    def as_dict(self) -> dict:
        return {
            "bench": dict(self.bench),
            "tray": self.tray,
            "bins": dict(self.bins),
            "bin_items": {k: dict(v) for k, v in self.bin_items.items()},
            "belt": self.belt,
        }


@dataclass
class StagePlan:
    tasks: list
    moves: list  # [(cls, to, n)]（n 已具體化）
    tend: int = 0
    from_tray: int = 0
    from_bench: int = 0  # 直接由取料區上料的紅色方塊數
    refill: int = 0
    wait_T: float = 0.0
    skills: Counter = field(default_factory=Counter)
    inv_after: Inventory | None = None

    def as_dict(self) -> dict:
        return {
            "tasks": self.tasks,
            "moves": [list(m) for m in self.moves],
            "tend": self.tend,
            "from_tray": self.from_tray,
            "from_bench": self.from_bench,
            "refill": self.refill,
            "wait_T": self.wait_T,
            "skills": dict(self.skills),
            "inv_after": self.inv_after.as_dict() if self.inv_after else None,
        }


@dataclass
class Plan:
    stages: list
    inv0: Inventory

    @property
    def skills(self) -> Counter:
        c = Counter()
        for s in self.stages:
            c.update(s.skills)
        return c

    def as_dict(self) -> dict:
        return {
            "inv0": self.inv0.as_dict(),
            "stages": [s.as_dict() for s in self.stages],
            "skills": dict(self.skills),
        }


def plan_program(prog: dict, inv: Inventory, bin_cap: int = BIN_CAP, n_pockets: int = N_POCKETS) -> Plan:
    """逐階段資源模擬。錯誤以 OrderError（INSUFFICIENT/CAPACITY/CONFLICT，stage=k）回報。

    每階段：
    * move（取料區 → 料箱/料盤）：count=None 具體化為「目前取料區該類別數 − 同階段其他明確件數」；
      單一任務件數 > 可用 → INSUFFICIENT；各自可行但合計 > 可用（或兩個「全部」）→ CONFLICT；
      料箱已用 + 放入 > 2 → CAPACITY；料盤空格 < 補料數 → CAPACITY。
    * tend N：胚料供給 = 料盤 + 取料區紅色 − 同階段被搬去料箱的紅色（補料到料盤的仍是胚料）。
      N > 供給：若不扣同階段紅色搬運即可行 → CONFLICT，否則 INSUFFICIENT。None＝全部供給（0 → INSUFFICIENT）。
      來源分配：料盤（含同階段補料）優先，其餘由取料區直接上料（from_bench）——執行層據此限制取料區上料數，
      使後續階段要用的紅色方塊不被提前消耗。
    * 預期技能：sort = Σ 料箱搬運件數、refill = 料盤補料件數、load = unload = N。
    """
    I = inv.copy()
    stages = []
    for k, tasks in enumerate(prog["stages"]):
        sp = StagePlan(tasks=tasks, moves=[])
        mv = [t for t in tasks if t["task"] == "move"]
        for c in CLS:
            ts = [t for t in mv if t["cls"] == c]
            n_all = sum(t["count"] is None for t in ts)
            expl = sum(t["count"] for t in ts if t["count"] is not None)
            avail = I.bench[c]
            for t in ts:
                if t["count"] is not None and t["count"] > avail:
                    raise OrderError("INSUFFICIENT", f"取料區只有 {avail} 個 {c}，需要 {t['count']}", stage=k)
            if n_all > 1 or (n_all and expl):
                raise OrderError("CONFLICT", f"同一階段多個任務爭用全部 {c} 物件", stage=k)
            if expl > avail:
                raise OrderError("CONFLICT", f"同一階段 {c} 合計需要 {expl} > 可用 {avail}", stage=k)
            if n_all and avail - expl <= 0:
                raise OrderError("INSUFFICIENT", f"取料區沒有 {c} 物件", stage=k)
            for t in ts:
                sp.moves.append((c, t["to"], avail - expl if t["count"] is None else t["count"]))
        for b in BINS:
            n_in = sum(n for c, to, n in sp.moves if to == b)
            if I.bins[b] + n_in > bin_cap:
                raise OrderError("CAPACITY", f"{b} 剩 {bin_cap - I.bins[b]} 格，需要 {n_in}", stage=k)
        sp.refill = sum(n for c, to, n in sp.moves if to == "tray")
        free = n_pockets - I.tray
        if sp.refill > free:
            raise OrderError("CAPACITY", f"料盤剩 {free} 個空格，需要 {sp.refill}", stage=k)
        red_bin = sum(n for c, to, n in sp.moves if c == "red" and to in BINS)
        supply = I.tray + I.bench["red"] - red_bin
        tt = [t for t in tasks if t["task"] == "tend"]
        if len(tt) > 1:
            raise OrderError("CONFLICT", "同一階段只能有一個加工任務（請合併件數）", stage=k)
        if tt:
            N = tt[0]["count"]
            if N is None:
                N = supply
                if N <= 0:
                    raise OrderError("INSUFFICIENT", "沒有可加工的胚料", stage=k)
            if N > supply:
                if N <= I.tray + I.bench["red"]:
                    raise OrderError(
                        "CONFLICT", f"加工需要 {N} 件胚料，但同階段有 {red_bin} 個紅色方塊被搬去料箱", stage=k
                    )
                raise OrderError(
                    "INSUFFICIENT",
                    f"胚料只有 {supply} 件（料盤 {I.tray}＋取料區 {I.bench['red'] - red_bin}），需要 {N}",
                    stage=k,
                )
            sp.tend = N
            sp.from_tray = min(N, I.tray + sp.refill)
            sp.from_bench = N - sp.from_tray
        sp.wait_T = max((t["T"] for t in tasks if t["task"] == "wait"), default=0.0)
        # 更新庫存
        for c, to, n in sp.moves:
            I.bench[c] -= n
            if to in BINS:
                I.bins[to] += n
                I.bin_items[to][c] += n
        I.bench["red"] -= sp.from_bench
        I.tray += sp.refill - sp.from_tray
        I.belt += sp.tend
        sp.skills = Counter(
            {
                "sort": sum(n for c, to, n in sp.moves if to in BINS),
                "refill": sp.refill,
                "load": sp.tend,
                "unload": sp.tend,
            }
        )
        sp.skills = +sp.skills
        sp.inv_after = I.copy()
        stages.append(sp)
    return Plan(stages, inv.copy())


def expected_final(plan: Plan) -> Counter:
    """預期終態：(kind, where) → 件數。
    kind ∈ red_raw/red_fin/blue/green，where ∈ bench/tray/binA/binB/belt。"""
    I = plan.stages[-1].inv_after
    out = Counter()
    for c in CLS:
        if I.bench[c]:
            out[("red_raw" if c == "red" else c, "bench")] += I.bench[c]
    if I.tray:
        out[("red_raw", "tray")] += I.tray
    for b in BINS:
        for c, n in I.bin_items[b].items():
            if n:
                out[("red_raw" if c == "red" else c, b)] += n
    if I.belt:
        out[("red_fin", "belt")] += I.belt
    return out


# ====================================================================== 隨機程式與多樣說法（語言測試語料）
def sample_program(rng) -> dict:
    """隨機語言層合法程式（不保證場景可行）：1–3 階段 × 1–2 任務。"""
    stages = []
    for _ in range(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.2])):
        st = []
        for _ in range(rng.choice([1, 2], p=[0.65, 0.35])):
            kind = rng.choice(["move", "tend", "wait", "refill"], p=[0.5, 0.25, 0.1, 0.15])
            if kind == "move":
                c = str(rng.choice(CLS))
                to = str(rng.choice(["binA", "binB", "tray"] if c == "red" else list(BINS)))
                n = None if rng.random() < 0.5 else int(rng.integers(1, 4))
                st.append(move(c, to, n))
            elif kind == "refill":
                st.append(move("red", "tray", None if rng.random() < 0.3 else int(rng.integers(1, 4))))
            elif kind == "tend":
                st.append(tend(None if rng.random() < 0.15 else int(rng.integers(1, 6))))
            else:
                st.append(wait(float(rng.choice([0.5, 1, 2, 2.5, 3, 5, 10]))))
        stages.append(st)
    return {"stages": stages}


_ZH_NUMSTR = {1: "一", 2: "兩", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}
_ZH_SYN = {
    "red": ["方塊", "立方體", "胚料"],
    "blue": ["長方柱", "長方塊", "方柱"],
    "green": ["圓柱", "圓柱體", "圓棒"],
}
_ZH_CW = {"red": "紅", "blue": "藍", "green": "綠"}
_EN_SYN = {"red": ["cube", "raw part"], "blue": ["block", "bar"], "green": ["cylinder", "rod"]}


def _pick(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def _zh_n(rng, n: int) -> str:
    if n in _ZH_NUMSTR and rng.random() < 0.5:
        return "二" if n == 2 and rng.random() < 0.3 else _ZH_NUMSTR[n]
    return str(n) if rng.random() < 0.7 else f" {n} "


def _zh_objtxt(rng, c, n):
    form = rng.integers(3)
    color = _ZH_CW[c] + _pick(rng, ["色", "色的", "", "色"])
    if form == 0:
        noun = _pick(rng, ["物件", "零件", "工件", "東西"])
        obj = color + noun
    elif form == 1:
        obj = color + _pick(rng, _ZH_SYN[c])
    else:
        obj = _pick(rng, _ZH_SYN[c])
    if n is None:
        q = _pick(rng, ["", "", "全部", "所有", "所有的", "全部的"])
    else:
        q = _zh_n(rng, n) + _pick(rng, ["個", "件", "塊"])
    return q + obj


def _zh_task(rng, t):
    if t["task"] == "wait":
        T = t["T"]
        Ts = (
            _ZH_NUMSTR[int(T)]
            if float(T).is_integer() and int(T) in _ZH_NUMSTR and rng.random() < 0.4
            else _fmt_T(T)
        )
        return _pick(rng, ["等待", "等", "暫停", "等候"]) + Ts + _pick(rng, ["秒", "秒鐘"])
    if t["task"] == "tend":
        n = t["count"]
        if n is None:
            return _pick(rng, ["幫CNC加工全部胚料", "加工所有胚料", "讓機台上料全部胚料"])
        q = _zh_n(rng, n) + _pick(rng, ["件", "個", "件"])
        f = rng.integers(3)
        if f == 0:
            return (
                _pick(rng, ["幫", "替", "給", "", "讓"])
                + _pick(rng, ["CNC", "cnc", "加工機", "機台", "CNC "])
                + _pick(rng, ["上料", "上下料", "加工"])
                + q
                + _pick(rng, ["", "胚料", "零件", "工件"])
            )
        if f == 1:
            return "加工" + q + _pick(rng, ["", "胚料"])
        return (
            _pick(rng, ["把", "將"])
            + q
            + _pick(rng, ["胚料", "紅色方塊"])
            + _pick(rng, ["送進", "放進", "送到"])
            + _pick(rng, ["CNC", "加工機", "機台"])
            + _pick(rng, ["", "加工"])
        )
    c, to, n = t["cls"], t["to"], t["count"]
    if to == "tray" and rng.random() < 0.4:
        return "補料" + ("" if n is None else _zh_n(rng, n) + _pick(rng, ["件", "個"]))
    if to == DEFAULT_BIN.get(c) and rng.random() < 0.4:
        obj = _zh_objtxt(rng, c, n)
        return _pick(rng, ["分類" + obj, "把" + obj + "分類", "將" + obj + _pick(rng, ["分類", "分類好"])])
    obj = _zh_objtxt(rng, c, n)
    if to == "tray":
        dest = _pick(rng, ["料盤", "料盤", "托盤"])
        verb = _pick(rng, ["補到", "放到", "放進", "放回"])
    else:
        L = to[-1]
        dest = _pick(rng, [f"料箱{L}", f"料箱 {L}", f"{L}箱", f"{L} 料箱", f"箱子{L}", f"{L.lower()}箱"])
        verb = _pick(rng, ["放到", "放進", "放入", "移到", "搬到", "送到", "裝進"])
    dou = _pick(rng, ["", "都"]) if n is None else ""
    return _pick(rng, ["把", "將", "請把"]) + obj + dou + verb + dest + _pick(rng, ["", "", "裡", "中", "內"])


def _en_objtxt(rng, c, n):
    noun = (
        _pick(rng, _EN_SYN[c] + ["object", "part", "item"]) if rng.random() < 0.5 else _pick(rng, _EN_SYN[c])
    )
    color = EN_COLORS[c] + " " if (noun not in _EN_SYN[c] or rng.random() < 0.7) else ""
    if n is None:
        q = _pick(rng, ["the ", "all the ", "all ", "all of the ", ""])
        if q == "" and not color:
            q = "all "
        return q + color + noun + "s"
    q = (
        _pick(rng, ["a ", "one ", "1 "])
        if n == 1
        else _pick(rng, [f"{n} ", f"{[k for k, v in _EN_NUM.items() if v == n][0]} "])
    )
    if n == 1 and q == "a " and (color or noun)[0] in "aeiou":
        q = "an "
    return q + color + noun + ("s" if n != 1 else "")


def _en_task(rng, t, gerund=False):
    def V(base):
        if not gerund:
            return base
        inv = {v: k for k, v in EN_GERUND.items()}
        return inv[base]

    if t["task"] == "wait":
        return f"{V('wait')} {_pick(rng, ['', 'for '])}{_fmt_T(t['T'])} {_pick(rng, ['seconds', 's', 'sec'])}"
    if t["task"] == "tend":
        n = t["count"]
        if n is None:
            return _pick(rng, [f"{V('machine')} all raw parts", f"{V('process')} all the blanks"])
        q = str(n) if rng.random() < 0.6 else [k for k, v in _EN_NUM.items() if v == n][0]
        noun = (
            _pick(rng, ["parts", "raw parts", "blanks", "workpieces"])
            if n != 1
            else _pick(rng, ["part", "blank"])
        )
        f = rng.integers(3)
        if f == 0:
            return f"{V(_pick(rng, ['load', 'feed']))} {q} {noun} into the {_pick(rng, ['CNC', 'machine'])}"
        if f == 1:
            return f"{V(_pick(rng, ['machine', 'process']))} {q} {noun}"
        return f"{V('tend')} the {_pick(rng, ['CNC', 'machine'])} for {q} {noun}"
    c, to, n = t["cls"], t["to"], t["count"]
    if to == "tray" and rng.random() < 0.4:
        if n is None:
            return f"{V('refill')} the tray"
        return f"{V('refill')} the tray with {n} {'part' if n == 1 else 'parts'}"
    obj = _en_objtxt(rng, c, n)
    if to == DEFAULT_BIN.get(c) and rng.random() < 0.4:
        return f"{V('sort')} {obj}"
    dest = "the tray" if to == "tray" else _pick(rng, [f"bin {to[-1]}", f"box {to[-1]}", f"the bin {to[-1]}"])
    return (
        f"{V(_pick(rng, ['put', 'place', 'move', 'drop']))} {obj} {_pick(rng, ['into', 'in', 'to'])} {dest}"
    )


def realize(prog: dict, rng, lang: str = "zh") -> str:
    """正規形 → 隨機說法（同義詞、數字寫法、連接詞、可省略成分），供語言層往返測試。"""
    parts = []
    for si, st in enumerate(prog["stages"]):
        for ti, t in enumerate(st):
            if lang == "zh":
                txt = _zh_task(rng, t)
                if si == 0 and ti == 0:
                    pre = (
                        _pick(rng, ["", "", "先", "請"])
                        if len(prog["stages"]) > 1
                        else _pick(rng, ["", "請"])
                    )
                    parts.append(pre + txt)
                elif ti == 0:
                    parts.append(
                        _pick(
                            rng,
                            [
                                "，然後",
                                "，接著",
                                "，再",
                                "；然後",
                                "。接著",
                                "，完成後",
                                "，之後",
                                "然後",
                                "，最後",
                            ],
                        )
                        + txt
                    )
                else:
                    parts.append(_pick(rng, ["，同時", "，並", "，並且", "同時", "，順便"]) + txt)
            else:
                if si == 0 and ti == 0:
                    txt = _en_task(rng, t)
                    parts.append(txt[0].upper() + txt[1:] if rng.random() < 0.5 else txt)
                elif ti == 0:
                    parts.append(
                        _pick(
                            rng,
                            [
                                ", then ",
                                " then ",
                                "; then ",
                                ". Then ",
                                ", and then ",
                                " and then ",
                                ". After that, ",
                                ", afterwards ",
                            ],
                        )
                        + _en_task(rng, t)
                    )
                else:
                    f = rng.integers(4)
                    if f == 0:
                        parts.append(" while " + _en_task(rng, t, gerund=True))
                    else:
                        parts.append(
                            _pick(
                                rng, [" and ", ", and ", " and also ", ", meanwhile ", ", at the same time "]
                            )
                            + _en_task(rng, t)
                        )
    return "".join(parts)


# ====================================================================== 負例與擾動（語言測試語料）
_NEG_ZH = {
    "UNKNOWN_OBJECT": lambda r: _pick(
        r,
        [
            f"把{_pick(r, ['黃', '白', '黑', '紫', '橘'])}色{_pick(r, ['物件', '方塊', '零件'])}"
            f"放到料箱{_pick(r, 'AB')}",
            f"把紅色{_pick(r, ['圓柱', '長方柱'])}放到料箱{_pick(r, 'AB')}",
            f"把藍色{_pick(r, ['方塊', '圓柱'])}放進{_pick(r, 'AB')}箱",
            f"把綠色{_pick(r, ['方塊', '長方柱'])}放到料箱{_pick(r, 'AB')}",
            f"把成品放到料箱{_pick(r, 'AB')}",
        ],
    ),
    "INVALID_DEST": lambda r: _pick(
        r,
        [
            f"把{_pick(r, ['藍色物件', '綠色圓柱'])}放到料箱{_pick(r, 'CDE')}",
            f"把{_pick(r, ['藍色長方柱', '綠色物件'])}放到料盤",
            f"把{_pick(r, ['藍色物件', '紅色方塊', '綠色圓柱'])}放到輸送帶",
            f"分類紅色{_pick(r, ['物件', '方塊'])}",
            f"把{int(r.integers(1, 4))}個{_pick(r, ['藍色長方柱', '綠色圓柱'])}送進CNC",
        ],
    ),
    "MISSING": lambda r: _pick(
        r,
        [
            f"{_pick(r, ['幫', '替', ''])}{_pick(r, ['CNC', '機台', '加工機'])}"
            f"{_pick(r, ['上料', '加工', '上下料'])}",
            f"把紅色方塊送進{_pick(r, ['CNC', '加工機'])}",
            "加工胚料",
        ],
    ),
    "RANGE": lambda r: _pick(
        r,
        [
            f"幫CNC上料{int(r.integers(21, 60))}件",
            f"等待{_pick(r, ['0', str(int(r.integers(601, 2000)))])}秒",
            f"把{int(r.integers(21, 40))}個藍色物件放到料箱A",
            "幫CNC加工0件",
        ],
    ),
    "AMBIGUOUS": lambda r: f"把{int(r.integers(1, 4))}個藍色和綠色物件放到料箱{_pick(r, 'AB')}",
    "SYNTAX": lambda r: _pick(
        r,
        [
            "把藍色物件放旁邊",
            "幫我整理一下",
            "清空料箱A",
            "把手臂移到原點",
            "打開機台門",
            "停止",
            "把料盤搬走",
            "檢查夾爪",
            "把藍色物件疊在綠色物件上面",
            "加快速度",
            "把東西收一收",
            "上料要小心",
        ],
    ),
}
_NEG_EN = {
    "UNKNOWN_OBJECT": lambda r: _pick(
        r,
        [
            f"put the {_pick(r, ['yellow', 'white', 'black', 'purple'])} "
            f"{_pick(r, ['cube', 'object'])} into bin "
            f"{_pick(r, 'AB')}",
            f"put the red {_pick(r, ['cylinder', 'block'])} into bin {_pick(r, 'AB')}",
            f"put the green {_pick(r, ['cube', 'bar'])} into box {_pick(r, 'AB')}",
            f"put the finished parts into bin {_pick(r, 'AB')}",
        ],
    ),
    "INVALID_DEST": lambda r: _pick(
        r,
        [
            f"put the {_pick(r, ['blue blocks', 'green cylinders'])} into bin {_pick(r, 'CDE')}",
            f"put the {_pick(r, ['blue block', 'green rod'])} on the tray",
            f"put the {_pick(r, ['blue blocks', 'red cube'])} on the conveyor",
            "sort the red cubes",
            f"put {int(r.integers(1, 4))} blue blocks into the machine",
        ],
    ),
    "MISSING": lambda r: _pick(
        r, ["tend the CNC", "load parts into the CNC", "machine the parts", "put the red cubes into the CNC"]
    ),
    "RANGE": lambda r: _pick(
        r,
        [
            f"machine {int(r.integers(21, 60))} parts",
            f"wait {_pick(r, ['0', '900'])} seconds",
            f"put {int(r.integers(21, 40))} blue blocks into bin A",
        ],
    ),
    "AMBIGUOUS": lambda r: f"put {int(r.integers(1, 4))} blue and green objects into bin {_pick(r, 'AB')}",
    "SYNTAX": lambda r: _pick(
        r,
        [
            "clean up the table",
            "put the blue block next to the green one",
            "move the arm home",
            "open the machine door",
            "stop",
            "stack the blue block on the green one",
            "go faster",
            "check the gripper",
        ],
    ),
}


def negative_utterance(rng, lang: str = "zh") -> tuple[str, str, int]:
    """(句子, 預期錯誤碼, 錯誤子句序號)：隨機合法程式中插入一個不合法子句（各碼等機率）。"""
    neg = _NEG_ZH if lang == "zh" else _NEG_EN
    code = str(rng.choice(list(neg)))
    bad = neg[code](rng)
    good = realize(sample_program(rng), rng, lang) if rng.random() < 0.7 else ""
    if not good:
        return bad, code, 0
    n_good = len(split_clauses(good)[1])
    if rng.random() < 0.5:
        sep = (
            _pick(rng, ["，然後", "，同時", "；"]) if lang == "zh" else _pick(rng, [", then ", " and ", "; "])
        )
        return good + sep + bad, code, n_good
    sep = _pick(rng, ["，然後", "，同時"]) if lang == "zh" else _pick(rng, [", then ", " and "])
    return bad + sep + good, code, 0


_TRAD2SIMP = {v: chr(k) for k, v in _SIMP.items()}


def perturb(text: str, rng, lang: str = "zh") -> str:
    """書寫擾動（語意不變）：全形英數與標點、簡體字、任意空白、大小寫。"""
    out = []
    for ch in text:
        if ch.isascii() and ch.isalnum() and rng.random() < 0.3:
            ch = chr(ord(ch) + 0xFEE0)
        elif lang == "zh" and ch in _TRAD2SIMP and rng.random() < 0.5:
            ch = _TRAD2SIMP[ch]
        elif lang == "en" and ch.isalpha() and rng.random() < 0.2:
            ch = ch.upper()
        out.append(ch)
        if lang == "zh" and _CJK.match(ch) and rng.random() < 0.1:
            out.append(" " * int(rng.integers(1, 3)))
        elif lang == "en" and ch == " " and rng.random() < 0.2:
            out.append(" ")
    return "".join(out)


__all__ = [
    "BIN_CAP",
    "negative_utterance",
    "perturb",
    "CLS",
    "DEFAULT_BIN",
    "Inventory",
    "LANG_CODES",
    "N_POCKETS",
    "OrderError",
    "PLAN_CODES",
    "Plan",
    "StagePlan",
    "expected_final",
    "move",
    "normalize",
    "parse",
    "parse_text",
    "plan_program",
    "realize",
    "sample_program",
    "split_clauses",
    "task_text",
    "tend",
    "to_text",
    "wait",
    "zh_int",
]
