# P1 大綱：主動判斷層與故障注入班次評估

- **暫定題目**：Read-Only Sensing, Rule-Based Recovery and Escalation for a Robotic Workcell: Evaluation by Paired Fault Injection and Faulted Production Shifts
- **類型與目標**：研討會論文：IROS 2027（IEEE 雙欄、IROS 2026 規則為 8 頁含參考文獻、雙匿名；截稿 2027-03-01）；備選 RA-L（[venues.json](../data/venues.json)）；查證見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)
- **撰寫項目**：T801；計畫與缺口分析見 [PLAN 第 3 節](../PLAN.md#3-p1主動判斷層與故障注入班次評估)。

## 摘要草稿（英文，數字以出處報告為準）

Factory robot cells rarely fail loudly: a missed grasp or a pushed part can end in a cell that reports "done" while parts are missing.
We study a task-level decision layer for a simulated machine-tending and sorting workcell that monitors each skill with read-only signals
(finger encoders, drive effort, a generalized-momentum observer and an overhead depth camera), maps each detected failure to a recovery or an escalation,
and leaves nominal behaviour bit-for-bit unchanged. We evaluate it in two ways. Paired fault injection replays the same fault sequence with and without the layer:
across 55 faulted episodes the layer removes all silent failures and undiagnosed stops (16 silent and 17 stops without it) and raises transient-fault success from 50.0 % to 88.6 %
([T208d](../../test-reports/2026-12-06_T208d.md)).
Randomly faulted 30-minute shifts measure availability, automatic recovery (48/55) and human interventions, and an analytical bottleneck-loss model predicts the lost output (23.46 vs 25 parts measured)
([T305b](../../test-reports/2026-12-09_T305b.md)). We also report two artefacts of the evaluation platform itself found by the long-horizon tests.

## 章節與圖表

| 節 | 內容 | 圖表（既有媒體／待產生） | 出處 |
|---|---|---|---|
| I 緒論 | 靜默失敗的問題、貢獻 C1–C4 | — | [PLAN 第 3 節](../PLAN.md#3-p1主動判斷層與故障注入班次評估) |
| II 相關研究 | 行為樹 [@colledanchise2018behavior]、失敗偵測 [@deluca2006collision; @park2018multimodal; @agia2024unpacking]、恢復與求助 [@dilello2013bayesian; @knepper2015recovering]、故障注入 [@natella2016assessing; @jha2019ml; @joy2026alpha]、模擬中的故障處理評估與長時間自動恢復 [@urrea2026hardware; @kristiansen2020novel]、長時程評估 [@heo2023furniturebench] | — | [T502 文獻回顧](../../literature/T502_judgement_safety.md) |
| III 工作站與技能 | PyBullet 工作站、技能、行為樹優先序 | 工作站關鍵畫面 [T404_key_T305b](../../media/2026-12-16_T404_key_T305b.png) | [T208a](../../test-reports/2026-12-04_T208a.md) |
| IV 監控、恢復與升級 | 偵測器（門檻以校正種子設定）、偵測 → 恢復／升級對應表 | 偵測流程圖（待畫） | [T208b](../../test-reports/2026-12-04_T208b.md)、[T208c](../../test-reports/2026-12-05_T208c.md) |
| V 評估方法 | 故障種類與觸發、配對注入、Poisson 故障班次、共同亂數、損失模型 | 故障矩陣 [T301_matrix](../../media/2026-12-05_T301_matrix.png) | [T301](../../test-reports/2026-12-05_T301.md)、[T305b](../../test-reports/2026-12-09_T305b.md) |
| VI 結果 | 配對結果表；班次 KPI；損失模型 vs 量測；T607 參數掃描的模型誤差 | [T208d_outcomes](../../media/2026-12-06_T208d_outcomes.png)、[T305b_kpi](../../media/2026-12-09_T305b_kpi.png)、[T305b_loss](../../media/2026-12-09_T305b_loss.png)、T607 圖（待產生） | [T208d](../../test-reports/2026-12-06_T208d.md)、[T305b](../../test-reports/2026-12-09_T305b.md) |
| VII 評估平台的假象 | 注入器把物件瞬移進治具、接觸流形鎖死：評估平台本身需要驗證 | [F005_eject](../../media/2026-12-10_F005_eject.png) | [F005](../../test-reports/2026-12-10_F005.md)、[F003](../../test-reports/2026-12-09_F003.md) |
| VIII 限制與結論 | 全模擬、假設的修復時間與故障參數、規則式恢復 vs LLM 式恢復 [@liu2023reflect] | — | [T305b](../../test-reports/2026-12-09_T305b.md) |

## 待完成

- T607：故障率 × 人員回應時間掃描、至少十個種子的模型誤差統計（第 VI 節）；T605（建議）：學習式偵測器的 ROC 對照（第 IV 節）。
- 篇幅取捨：SSM 班次（[T306b](../../test-reports/2026-12-11_T306b.md)）預設不放，留作獨立短文或期刊延伸版。
- AI 使用揭露依投稿目標規定寫在致謝（見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)）。
