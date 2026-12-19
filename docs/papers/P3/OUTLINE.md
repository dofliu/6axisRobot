# P3 大綱：AI 代理排程開發研究型系統的實證研究

- **暫定題目**：Weeks of Scheduled Autonomous Development: An Empirical Study of an AI Coding Agent Building a Research Robotics Simulator
- **類型與目標**：期刊論文：Empirical Software Engineering（Springer；結果與討論須由人類作者撰寫）；備選 AIware 2027、ASE 2027、ICSE 2028（[venues.json](../data/venues.json)）；查證見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)
- **撰寫項目**：T803；計畫與缺口分析見 [PLAN 第 5 節](../PLAN.md#5-p3ai-代理排程開發研究型系統的實證研究)。

## 摘要草稿（英文，數字以出處報告為準；T803 由 git 歷史補齊）

Coding agents are usually evaluated on tasks that take minutes to hours. We report on a research robotics simulator developed over several weeks by a scheduled AI coding agent:
each run reads the repository's roadmap and progress log, completes one roadmap item, and may push only if the full test suite passes, while separate scheduled runs re-execute
earlier reports and review the day's work. We describe the trust mechanisms that made the output checkable—test gates, scheduled QA with re-execution,
feature flags that keep old behaviour reproducible, an automatic numeric-provenance check (all 645 numeric tokens in the final report trace to repository files, [T404](../../test-reports/2026-12-16_T404.md))
and per-entry verification of every literature reference—and analyse the defects they caught, including two artefacts of the physics engine and the fault injector
([F003](../../test-reports/2026-12-09_F003.md), [F005](../../test-reports/2026-12-10_F005.md)).

## 章節與圖表

| 節 | 內容 | 圖表（既有媒體／待產生） | 出處 |
|---|---|---|---|
| §1 緒論 | 程式代理評估的時間尺度 [@kwa2025measuring; @jimenez2023swebench]、研究型軟體的可信度問題 [@beel2025evaluating] | — | [T503 文獻回顧](../../literature/T503_sim_repro_agents.md) |
| §2 研究問題 | RQ1 代理如何推進長時程專案；RQ2 哪些機制抓到哪些缺陷；RQ3 數字與文獻的可信度如何被檢查；RQ4 人的角色 | — | [PLAN 第 5 節](../PLAN.md#5-p3ai-代理排程開發研究型系統的實證研究) |
| §3 研究對象與資料 | 排程規則（每次一項、全套測試門檻、QA 執行）、資料來源（git 歷史、PROGRESS、QA 報告、測試報告） | 時間軸（待產生） | [ROADMAP](../../ROADMAP.md)、[PROGRESS](../../PROGRESS.md) |
| §4 推進與規模 | 每項耗時、測試數成長、報告與媒體數量、RL 訓練的跨執行接續 | 測試分層 [T401_tiers](../../media/2026-12-11_T401_tiers.png) | [T401](../../test-reports/2026-12-11_T401.md)、[T404](../../test-reports/2026-12-16_T404.md) |
| §5 可信度機制 | 測試門檻、QA 重跑抽查、旗標保留舊行為、數值溯源＋負對照、文獻逐筆查核 [@walters2023fabrication]；存在性溯源抓不到錯植 [@alfaqeeh2026beyond] | 溯源統計 [T404_audit](../../media/2026-12-16_T404_audit.png)、文獻查核 [T503_overview](../../media/2026-12-19_T503_overview.png) | [T404](../../test-reports/2026-12-16_T404.md)、[T503](../../test-reports/2026-12-19_T503.md) |
| §6 缺陷分析 | F001–F007 的發現途徑與類型；函式庫版本造成的非決定性 [@nagarajan2018deterministic] | F003／F005 關鍵畫面 [F003_bench](../../media/2026-12-09_F003_bench.png) | [F003](../../test-reports/2026-12-09_F003.md)、[F005](../../test-reports/2026-12-10_F005.md)、[T401](../../test-reports/2026-12-11_T401.md) |
| §7 討論 | 與自動化科研系統 [@lu2024ai; @boiko2023autonomous] 的分工差異、測試品質 [@liu2023your; @schafer2024empirical]、生產力不能自評 [@becker2025measuring] | — | [T503 文獻回顧](../../literature/T503_sim_repro_agents.md) |
| §8 效度威脅 | 單一專案、單一代理家族、作者即研究對象的利益衝突、淺層 git 歷史的補齊方式 | — | — |

## 待完成

- T803：取回完整 git 歷史，萃取每項的提交時間、變更行數、測試數、QA 發現；QA 報告逐份分類。
- 雙盲審查時須匿名化 repo 連結（repo 名稱含作者帳號），見 [PLAN 第 6 節](../PLAN.md#6-投稿目標查證)。
- AI 使用揭露是本文的研究內容本身：方法節完整描述代理的角色，並依出版者規定另寫揭露聲明。
