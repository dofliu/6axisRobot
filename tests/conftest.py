"""pytest 共用 fixture 與 T401 測試分層。

分層（互斥，每個測試恰屬一層；選取用 ``-m fast`` ／ ``-m slow`` ／ ``-m model``）：

* ``model``：讀取 ``models/`` 下已訓練模型檔（``*.zip``）的門檻回歸與載入檢查——明確標 ``@pytest.mark.model``。
* ``slow``：測試函式任一項（setup＋call＋teardown）在參考執行中 ≥ ``SLOW_S`` 秒——明確標 ``@pytest.mark.slow``
  （分界由 fast 層總時間 < 5 分鐘的預算反推；量測見 docs/test-reports/2026-12-11_T401.md、
  ``scripts/t401_tiers.py``）。
* ``fast``：其餘。未標 slow/model 的測試由 ``pytest_collection_modifyitems`` 自動加上 ``fast``，
  所以新測試預設進 fast 層；若它 ≥ ``HINT_S`` 秒，本檔的終端摘要會列出並提示改標 slow。

同時標 model 與 slow 時歸 model（模型層本來就是另跑）；明確標 fast 又標 slow/model 視為錯誤。

自我檢查：非 model 層的測試若開啟 ``models/*.zip`` 即在 teardown 報錯
（以 ``sys.addaudithook`` 監看 ``open`` 事件），確保 fast/slow 兩層在沒有已訓練模型檔的 checkout 上
也能執行（例如模型日後移到 Git LFS／Releases）。
訓練紀錄 ``models/*_log.json`` 是文字資料，不受此限。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from sixaxis import SixAxisRobot
from sixaxis.pbsim import PBRobot

TIERS = ("fast", "slow", "model")
SLOW_S = 3.0  # s：參考執行（4 核容器、單行程）中任一項 ≥ 此值的測試函式標 slow（見 T401 報告）
HINT_S = 5.0  # s：fast 測試超過此值才提示（避開 SLOW_S 附近 ±10 % 的量測抖動）
FAST_BUDGET_S = 300.0  # s：fast 層總時間上限（ROADMAP T401：< 5 分鐘）
MODELS_DIR = (Path(__file__).resolve().parents[1] / "models").resolve()


def tier_of(names) -> str:
    """由測試的標記名稱集合決定分層（model > slow > fast）。"""
    names = set(names)
    if "fast" in names and names & {"slow", "model"}:
        raise ValueError(f"測試同時標記 fast 與 {sorted(names & {'slow', 'model'})}")
    if "model" in names:
        return "model"
    if "slow" in names:
        return "slow"
    return "fast"


def _item_tier(item) -> str:
    return tier_of(m.name for m in item.iter_markers())


@pytest.hookimpl(tryfirst=True)  # 須在 -m 選取（mark 外掛的同名 hook）之前加上 fast 標記
def pytest_collection_modifyitems(config, items):
    dump = {}
    for item in items:
        try:
            tier = _item_tier(item)
        except ValueError as e:
            raise pytest.UsageError(f"{item.nodeid}: {e}") from None
        if tier == "fast" and item.get_closest_marker("fast") is None:
            item.add_marker(pytest.mark.fast)
        item.user_properties.append(("tier", tier))  # junit XML 的 <property>，供 scripts/t401_tiers.py 彙整
        dump[item.nodeid] = tier
    path = os.environ.get("SIXAXIS_TIER_DUMP")
    if path:
        Path(path).write_text(json.dumps(dump, ensure_ascii=False, indent=1))


# ---- 非 model 層不得讀取已訓練模型檔 -------------------------------------------------
_MODEL_READS: list[str] = []
_WATCH = {"on": False}


def _audit(event, args):
    """``open`` 稽核事件：記錄測試執行期間開啟的 models/*.zip。稽核 hook 不可拋例外（會中斷原操作）。"""
    if event != "open" or not _WATCH["on"]:
        return
    try:
        p = args[0]
        if isinstance(p, int):
            return
        s = os.fsdecode(p)
        if s.endswith(".zip") and Path(os.path.abspath(s)).parent == MODELS_DIR:
            _MODEL_READS.append(os.path.basename(s))
    except Exception:  # 稽核 hook 必須吞掉所有例外
        pass


sys.addaudithook(_audit)


@pytest.fixture(autouse=True)
def _tier_guard(request):
    tier = _item_tier(request.node)
    _MODEL_READS.clear()
    _WATCH["on"] = True
    yield
    _WATCH["on"] = False
    if tier != "model" and _MODEL_READS:
        names = sorted(set(_MODEL_READS))
        _MODEL_READS.clear()
        pytest.fail(f"{tier} 層測試讀取了已訓練模型檔 {names}；請改標 @pytest.mark.model", pytrace=False)


# ---- 終端摘要：各層項數與時間 ---------------------------------------------------------
_DUR: dict[str, list] = {}


def pytest_runtest_logreport(report):
    tier = dict(report.user_properties).get("tier", "fast")
    rec = _DUR.setdefault(report.nodeid, [tier, 0.0])
    rec[1] += report.duration


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _DUR:
        return
    tr = terminalreporter
    tr.section("T401 測試分層")
    for tier in TIERS:
        d = [v[1] for v in _DUR.values() if v[0] == tier]
        if d:
            tr.write_line(f"{tier:5s}: {len(d):4d} 項、測試時間合計 {sum(d):8.1f} s、最長 {max(d):6.1f} s")
    fast = sorted(((v[1], k) for k, v in _DUR.items() if v[0] == "fast"), reverse=True)
    over = [(t, k) for t, k in fast if t >= HINT_S]
    for t, k in over:
        tr.write_line(f"  提示：fast 測試 {k} 耗時 {t:.1f} s ≥ {HINT_S:.0f} s，考慮改標 @pytest.mark.slow")
    tot = sum(t for t, _ in fast)
    if tot > FAST_BUDGET_S:
        tr.write_line(f"  警告：fast 層合計 {tot:.1f} s 超過 {FAST_BUDGET_S:.0f} s 上限")


# ---- 共用 fixture ---------------------------------------------------------------------
@pytest.fixture(scope="session")
def robot():
    return SixAxisRobot()


@pytest.fixture(scope="session")
def pbr(robot):
    pr = PBRobot(robot)
    yield pr
    pr.close()


@pytest.fixture
def rng():
    return np.random.default_rng(20261101)
