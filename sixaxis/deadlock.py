"""F007 抓取幾何互相阻擋（死結）的判別、升級建議（只讀相機偵測，純幾何）。

1. 依據：T111 夾爪 2.5D 干涉檢查 `sorting.grasp_candidates(det, others)`——候選 ψ 可行
   ⇔ 寬度可夾、指墊不碰自身輪廓，且指墊/掌體俯視矩形與 others ∪ 靜態體（頂面高於指墊/掌體下緣減餘裕者）
   的距離 ≥ 餘裕（`clear = min(...) ≥ margin`）。
2. 單調性：others 變成其子集 → 每個候選的 clear 只增不減 → 可行候選集合只增不減
   （移走物件不會讓其他物件變得更難夾；T304 `OrderCell.check_blocking` 同一論證）。
3. 貪婪閉包（`closure`）：可取集合 A＝機器人會取走的偵測（一致、存活；班次另要求已累積且靜止）、
   不可取障礙 O＝其餘偵測（不一致/未知障礙/移動中/已放棄者）、靜態體（`extra`：輸送帶護欄/擋料板；
   工作站靜態體由 `grasp_candidates` 自動加入）。反覆取走 A 中任一「在其餘 A ∪ O 存在時可夾」者，
   直到沒有可取者；剩下的不動點 R ⊆ A 與取走順序無關：
   設兩個順序分別取走 d1..dk 到不動點 R1、到不動點 R2。若某 di ∈ R2，取最小的 i；d1..d(i−1) ∉ R2
   ⇒ R2∖{di} ⊆ A∖{d1..di} ⇒ di 在 R2 中的障礙是第 i 步時障礙的子集，由單調性 di 在 R2 中可夾，與不動點矛盾。
   故 R2 ∩ {d1..dk} = ∅ ⇒ R2 ⊆ R1，對稱得 R1 = R2。
   * 目前無候選且 ∉ R ＝ **暫時阻擋**：存在只取走可夾物件的順序使其變為可夾
     （阻擋者自身可抓、會被取走）→ 等待。
   * ∈ R ＝ **永久阻擋**：不論機器人以何種順序取走可夾物件都無法夾取，只能由外力解除（人員）。細分
     （`kind`）：`static`（只有靜態體也無候選：被護欄/擋料板卡住或寬度不可夾）、
     `mutual`（R 內其他件被移走後可夾＝互相阻擋）、`obstacle`（其餘：被不可取障礙 O 擋住）。
4. 人員處置建議（`suggest_removal`）：對 R ∪ O 中每一件 r，假設移走 r 後重算不動點 R'，
   釋放數 = |R ∖ R' ∖ {r}|（r 被移走後變為最終可取的 R 成員數）；取釋放數最大者，
   同分取「單獨存在（只有靜態體）時候選數最少」者（最受治具限制者，例如被推進護欄與擋料板角落的那件），
   再同分取 x 最大（最靠擋料板）者。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sorting import grasp_candidates

# 一件零件連續位於不動點 R（永久阻擋）超過此時間 [s] → 升級 grasp_deadlock（班次；與 F004 BAN_ESC 相同，
# 使迴歸案例的升級時刻可與 F004 的 pretouch_blocked 直接比較）。持續條件濾掉暫態：
# 阻擋者尚在移動（未累積/未靜止的偵測暫時算不可取障礙）時 R 可能短暫非空
DL_ESC = 60.0
# 班末稽核：輸送帶末端（相機 ROI 內）靜止超過此時間、卻沒有任何一致偵測對應的零件 → 異常（hidden）
T_STALE = 60.0


def point_poly_dist(poly, p) -> float:
    """點 p 到凸多邊形 poly（任一繞向）的距離；在內部為 0。"""
    P = np.asarray(poly, float)
    q = np.asarray(p, float)[:2]
    e = np.roll(P, -1, axis=0) - P
    r = q - P
    cr = e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0]
    if np.all(cr >= 0) or np.all(cr <= 0):
        return 0.0
    t = np.clip(np.sum(r * e, axis=1) / np.maximum(np.sum(e * e, axis=1), 1e-30), 0.0, 1.0)
    return float(np.min(np.linalg.norm(r - t[:, None] * e, axis=1)))


def _others(d, scene, extra):
    return [(o.poly, o.top) for o in scene if o is not d] + list(extra)


def graspable(d, scene, extra=(), sweep: bool = False) -> bool:
    """d 在 scene（其餘偵測）＋ extra（靜態俯視多邊形, 頂面）存在時是否有抓取候選。
    sweep：F013 閉合掃掠檢查（同樣對「移走鄰物」單調：每個障礙各自否決候選）。"""
    return bool(grasp_candidates(d, _others(d, scene, extra), sweep=sweep))


def closure(targets: list, obstacles: list, extra=(), sweep: bool = False) -> tuple[list, list]:
    """貪婪閉包：回傳 (取走順序, 不動點 R)。targets 依序掃描（結果與順序無關，見模組說明）。"""
    rem = list(targets)
    order = []
    while True:
        d = next((d for d in rem if graspable(d, rem + list(obstacles), extra, sweep)), None)
        if d is None:
            return order, rem
        rem = [x for x in rem if x is not d]
        order.append(d)


@dataclass
class Analysis:
    status: dict = field(default_factory=dict)  # id(det) → ok / temporary / static / mutual / obstacle
    R: list = field(default_factory=list)  # 不動點（永久阻擋的可取偵測）
    order: list = field(default_factory=list)  # 閉包取走順序
    suggest: object | None = None  # 建議人員移走的偵測（R ∪ O）
    freed: int = 0  # 移走 suggest 後被釋放的 R 成員數
    n_alone: dict = field(default_factory=dict)  # id(det) → 只有靜態體時的候選數


def analyse(targets: list, obstacles: list, extra=(), sweep: bool = False) -> Analysis:
    a = Analysis()
    scene = list(targets) + list(obstacles)
    order, R = closure(targets, obstacles, extra, sweep)
    a.order, a.R = order, R
    inR = {id(d) for d in R}
    for d in targets:
        if id(d) not in inR:
            a.status[id(d)] = "ok" if graspable(d, scene, extra, sweep) else "temporary"
    for d in R:
        a.n_alone[id(d)] = len(grasp_candidates(d, list(extra), sweep=sweep))
        if a.n_alone[id(d)] == 0:
            a.status[id(d)] = "static"
        elif any(graspable(d, [x for x in R if x is not o] + list(obstacles), extra, sweep)
                 for o in R if o is not d):
            a.status[id(d)] = "mutual"
        else:
            a.status[id(d)] = "obstacle"
    if R:
        a.suggest, a.freed = suggest_removal(R, obstacles, extra, a.n_alone, sweep)
    return a


def suggest_removal(R: list, obstacles: list, extra=(), n_alone: dict | None = None, sweep: bool = False):
    """(建議移走的偵測, 釋放數)：見模組說明第 4 點。"""
    n_alone = dict(n_alone or {})
    best, key_best = None, None
    for r in list(R) + list(obstacles):
        rest_R = [x for x in R if x is not r]
        rest_O = [x for x in obstacles if x is not r]
        _, R2 = closure(rest_R, rest_O, extra, sweep)
        freed = len(rest_R) - len(R2)
        if id(r) not in n_alone:
            n_alone[id(r)] = len(grasp_candidates(r, list(extra), sweep=sweep))
        key = (freed, -n_alone[id(r)], float(r.xy[0]))
        if key_best is None or key > key_best:
            best, key_best = r, key
    return best, int(key_best[0])


__all__ = ["DL_ESC", "T_STALE", "Analysis", "analyse", "closure", "graspable", "point_poly_dist",
           "suggest_removal"]
