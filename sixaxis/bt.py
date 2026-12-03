"""T208a 行為樹（Behavior Tree）核心：任務層決策用的最小實作。

語意依 Colledanchise & Ögren, *Behavior Trees in Robotics and AI: An Introduction*
(CRC Press, 2018) 第 1–2 章：
* 每次 tick 由根節點往下遞迴，節點回傳 SUCCESS / FAILURE / RUNNING。
* Sequence（→）：子節點由左到右 tick，遇到非 SUCCESS 即回傳該狀態；全部 SUCCESS 才 SUCCESS。
* Fallback（?，又稱 Selector）：子節點由左到右 tick，遇到非 FAILURE 即回傳該狀態；全部 FAILURE 才 FAILURE。
* 本實作為「反應式」（無記憶）版本：每次 tick 都從第一個子節點重新評估條件，
  因此高優先度分支的條件一旦成立（例如加工機完成），下一次 tick 立即搶先（書中 reactive sequence/fallback）。
* Condition：只讀黑板（觀測），回傳 SUCCESS/FAILURE，不得改變世界；Action：呼叫技能，可回傳 RUNNING。
* 黑板（Blackboard）：節點間共享的觀測與記憶（dict）。

技能（pick/place/sort/tend）在物理模擬中為阻塞呼叫（一次 tick 執行完整技能並回傳 SUCCESS/FAILURE）；
等待類動作推進模擬一小段時間後回傳 RUNNING，使樹在下一次 tick 重新評估。
`Tracer` 記錄每次 tick 的動作節點路徑（決策軌跡），供報告與測試檢查「為何選此任務」。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum


class Status(Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING


@dataclass
class Tracer:
    """記錄 tick 中被執行的節點（name, status）。"""

    ticks: list = field(default_factory=list)  # 每次 tick：{"t":…, "path": [(name, status), …], "dt_ms": …}
    _cur: list | None = None

    def begin(self, t: float):
        self._cur = []
        self._t = t
        self._w = time.perf_counter()

    def visit(self, name: str, st: Status):
        if self._cur is not None:
            self._cur.append((name, st.value))

    def end(self, st: Status, t_end: float | None = None):
        if self._cur is not None:
            self.ticks.append({"t": self._t, "t_end": t_end, "status": st.value, "path": self._cur,
                               "dt_ms": (time.perf_counter() - self._w) * 1e3})
        self._cur = None


class Node:
    name: str = "node"

    def tick(self, bb: dict, tr: Tracer | None = None) -> Status:
        st = self._tick(bb, tr)
        if tr is not None:
            tr.visit(self.name, st)
        return st

    def _tick(self, bb, tr) -> Status:  # pragma: no cover - 抽象
        raise NotImplementedError


class Sequence(Node):
    def __init__(self, name: str, children: list[Node]):
        self.name, self.children = name, list(children)

    def _tick(self, bb, tr):
        for c in self.children:
            st = c.tick(bb, tr)
            if st is not S:
                return st
        return S


class Fallback(Node):
    def __init__(self, name: str, children: list[Node]):
        self.name, self.children = name, list(children)

    def _tick(self, bb, tr):
        for c in self.children:
            st = c.tick(bb, tr)
            if st is not F:
                return st
        return F


class Condition(Node):
    def __init__(self, name: str, fn: Callable[[dict], bool]):
        self.name, self.fn = name, fn

    def _tick(self, bb, tr):
        return S if self.fn(bb) else F


class Action(Node):
    """fn(bb) 回傳 Status 或 bool（True → SUCCESS、False → FAILURE）。
    progress=True：技能成功回傳 RUNNING（「任務仍在進行」），使根節點只在目標條件成立時回傳 SUCCESS；
    這是把單次技能嵌入長時程任務樹的慣用做法（書中 2.3 節：動作完成 ≠ 任務完成）。"""

    def __init__(self, name: str, fn: Callable[[dict], Status | bool], progress: bool = False):
        self.name, self.fn, self.progress = name, fn, progress

    def _tick(self, bb, tr):
        r = self.fn(bb)
        if not isinstance(r, Status):
            r = S if r else F
        return R if (self.progress and r is S) else r


class Inverter(Node):
    def __init__(self, name: str, child: Node):
        self.name, self.child = name, child

    def _tick(self, bb, tr):
        st = self.child.tick(bb, tr)
        return {S: F, F: S, R: R}[st]


def run_tree(root: Node, bb: dict, clock: Callable[[], float], max_ticks: int = 1000,
             before_tick: Callable[[dict], None] | None = None, tracer: Tracer | None = None,
             t_limit: float = float("inf")) -> tuple[Status, Tracer]:
    """重複 tick 直到根回傳 SUCCESS／FAILURE，或 tick 數／（模擬）時間上限。
    before_tick(bb)：每次 tick 前更新黑板（觀測）。"""
    tr = tracer or Tracer()
    st = R
    t0 = clock()
    for _ in range(max_ticks):
        if before_tick is not None:
            before_tick(bb)
        tr.begin(clock())
        st = root.tick(bb, tr)
        tr.end(st, clock())
        if st is not R or clock() - t0 > t_limit:
            break
    return st, tr


def leaf_actions(tr: Tracer) -> list[tuple[float, str, str]]:
    """每次 tick 中最後被 tick 的 Action（決策結果）：[(t, name, status)]。
    以名稱前綴 'do_' 辨識動作節點。"""
    out = []
    for tk in tr.ticks:
        acts = [(n, s) for n, s in tk["path"] if n.startswith("do_")]
        if acts:
            out.append((tk["t"], *acts[-1]))
    return out


__all__ = ["Action", "Condition", "Fallback", "Inverter", "Node", "Sequence", "Status", "Tracer",
           "leaf_actions", "run_tree"]
