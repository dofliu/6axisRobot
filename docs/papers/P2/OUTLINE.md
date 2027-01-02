# P2 大綱：同一模型下傳統規劃控制與強化學習的定量比較

- **暫定題目**：Engineered Planning and Control versus Deep Reinforcement Learning under One Arm Model: Success, Cycle Time, Precision, Energy, Failure Boundaries and Cost
- **類型與目標**：期刊論文：Robotics and Autonomous Systems（Elsevier）；備選 IEEE T-ASE（[venues.json](../data/venues.json)）；查證見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)
- **撰寫項目**：T802（相依 T601b、T602、T603、T604）；計畫與缺口分析見 [PLAN 第 4 節](../PLAN.md#4-p2同一模型下傳統規劃控制與強化學習的定量比較)。

## 摘要草稿（英文，數字以出處報告為準；Phase 7 完成後更新）

Comparisons between model-based robot control and reinforcement learning usually change more than one thing at a time.
We compare both on one six-axis arm model, one workcell and the same 200 test scenarios per task, measuring success, cycle time, placement precision,
peak torque use, energy, robustness to perturbations and development and compute cost. Under nominal conditions the engineered methods succeed in 100/100/100/100/99.0 % of scenarios
against 100/94.0/87.5/80.5/7.5 % for the best RL policies, while RL completes reaching faster (0.57 vs 1.19 s) ([T207a](../../test-reports/2026-12-02_T207a.md), [T207c](../../test-reports/2026-12-03_T207c.md)).
Under actuation delay the RL policies fail first (b50 of 94/95 ms vs 166 ms for the scripted controller), and domain randomization outside the tested range brings no robustness
([T303](../../test-reports/2026-12-07_T303.md)). We then test which conclusions survive a larger training budget, a second physics engine and perception in the loop (T601–T604).

## 章節與圖表

| 節 | 內容 | 圖表（既有媒體／待產生） | 出處 |
|---|---|---|---|
| §1 緒論 | 比較研究常同時改變多個因素；本研究固定模型、情境與量測 | — | [PLAN 第 2.3 節](../PLAN.md#23-缺口清單) |
| §2 相關研究 | sim-to-real 與 DR [@tobin2017domain; @peng2018sim]、示範學習 [@nair2018overcoming]、樣本效率與預算 [@hilton2023scaling]、傳統 vs RL [@song2023reaching; @recht2019tour]，以及只做運動規劃／到達時 RL 成功率較高的反例 [@astorquia2025comparative; @albashir2026sim] | — | [T501 文獻回顧](../../literature/T501_trad_vs_rl.md) |
| §3 系統與任務 | 模型（FK/IK、RNE、計算力矩內環）、任務 reach／pick／place／randplace／obstplace、傳統方法（IK＋時間律、T110 規劃＋FSM） | 架構圖 [T404_architecture](../../media/2026-12-16_T404_architecture.png) | [T207a](../../test-reports/2026-12-02_T207a.md) |
| §4 比較協定 | 同一 200 情境、配對 McNemar、Wilson 區間、能耗 ∫\|τ·q̇\|dt、成本帳 | — | [T207a](../../test-reports/2026-12-02_T207a.md)、[T207c](../../test-reports/2026-12-03_T207c.md) |
| §5 標稱結果 | 成功率、週期、精度、力矩、能耗 | [T207a_success](../../media/2026-12-02_T207a_success.png)、[T207a_paired](../../media/2026-12-02_T207a_paired.png) | [T207a](../../test-reports/2026-12-02_T207a.md) |
| §6 擾動與失效邊界 | 單因子擾動、動力學失配、延遲與頻寬；T604 的 DR 對照 | [T303_grid](../../media/2026-12-07_T303_grid.png)、T604 圖（待產生） | [T207b](../../test-reports/2026-12-03_T207b.md)、[T303](../../test-reports/2026-12-07_T303.md) |
| §7 結論的條件 | 預算縮放（T602）、跨引擎（T601b）、感知閉環（T302b、T603） | [T602 縮放曲線](../../media/2027-01-01_T602_scaling.png)、[外推](../../media/2027-01-01_T602_fit.png) | [T602](../../test-reports/2027-01-01_T602.md)、[T302b](../../test-reports/2026-12-07_T302b.md)、[T603b](../../test-reports/2027-01-02_T603b.md) |
| §8 成本與何時用哪一種 | 開發行數、訓練核·時、推論時間、有效產能、混合架構 | [T207c_cost](../../media/2026-12-03_T207c_cost.png)、[T404_trad_vs_rl](../../media/2026-12-16_T404_trad_vs_rl.png) | [T207c](../../test-reports/2026-12-03_T207c.md)、[T208c](../../test-reports/2026-12-05_T208c.md) |
| §9 限制 | 單一工作站、單核 CPU 訓練、共享模擬器的假象 [@kadian2020sim2real; @lelidec2024contact] | — | [T503 文獻回顧](../../literature/T503_sim_repro_agents.md) |

## 待完成

- T601a／T601b（引擎相依性）、T604；T603 已完成，估測時效與動作歷史沒有可重複的效果（[T603b](../../test-reports/2027-01-02_T603b.md)）；T602 已收尾，最多到 3.54 倍（固定方塊）與 4 倍（隨機方位），沒有 8 倍預算點（[T602](../../test-reports/2027-01-01_T602.md)）；每個新實驗 ≥ 3 種子、固定 200 測試情境（[ROADMAP](../../ROADMAP.md)）。
- 統計：預算點之間的比較須先估計所需種子數 [@colas2018how]，報告區間估計與 IQM [@agarwal2021deep]。
- AI 使用揭露（Elsevier）：稿件中獨立的 AI 聲明，且以 AI 撰寫的程式碼須在方法節詳述（見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)）。
