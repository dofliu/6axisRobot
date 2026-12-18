# T503 文獻檢索 C：模擬器接觸模型、可重現性與 AI 代理自動開發

- 範圍：物理模擬器的接觸模型與數值方法（PyBullet／Bullet、MuJoCo、Isaac Gym、Drake 等）、跨引擎比較與模擬保真度驗證、
  模擬器假象與規格漏洞（學習代理利用模擬器缺陷、獎勵駭客、以模擬做測試的實務困難）、機器人學習的可重現性與統計報告
  （多種子、Wilson 區間、McNemar 與配對檢定、多重比較、非決定性）、LLM 程式代理與自動化科研的實證研究。
- 用途：回答 ROADMAP 的問題「[F003](../test-reports/2026-12-09_F003.md)／[F005](../test-reports/2026-12-10_F005.md) 類模擬器假象在文獻中是否已被報告」（第 4.1 節），
  整理本專案統計報告與重現做法（第 4.2 節）及「由 AI 代理排程開發」這個過程（第 4.3 節）在文獻中的定位，
  並為 T601（MuJoCo 跨引擎驗證）、T602（RL 預算縮放）、T604、T609（實機協定）、T709（統計單元）與論文 P2／P3 提供依據（第 5 節）。
- 書目：[refs.bib](refs.bib)（只由權威紀錄產生，與 [T501](T501_trad_vs_rl.md)、[T502](T502_judgement_safety.md) 共用）；候選與查核紀錄：
  [T503_sources.json](data/T503_sources.json)、[T503_verify.json](data/T503_verify.json)；引用格式 `[@key]`。
- 測試報告：[2026-12-19_T503](../test-reports/2026-12-19_T503.md)。

## 1. 查核方法

沿用 T501／T502 的程序（[T501 第 1 節](T501_trad_vs_rl.md#1-查核方法)、[`sixaxis/literature.py`](../../sixaxis/literature.py)）：每筆候選寫下識別碼與「預期的標題／第一作者／年份」，
由 [`scripts/lit_verify.py`](../../scripts/lit_verify.py) 逐一查 Crossref REST API（DOI）、arXiv API、出版頁 `citation_*` 標籤（PMLR、JMLR），
正規化標題比值 ≥ 0.93、第一作者姓氏相同、預期年份 ∈ 紀錄年份三項皆符合才算符合；至少一個權威紀錄符合才列入，BibTeX 只由權威紀錄產生。

本次的補充：

- **識別碼來源與查核前篩除**：候選的 DOI／arXiv 編號一律先以 Crossref 書目搜尋（`query.bibliographic`＋`query.author`）與 arXiv 標題搜尋取得，搜尋結果只當作查詢線索。
  85 筆初選中有 9 筆未送查核：Bonsignorio & del Pobil 2015 的 Crossref 紀錄是客座編輯導言（標題多「[From the Guest Editors]」，非研究論文）、
  Garcia 等 2020 與主題關聯弱，其餘 7 筆與已列文獻主題重疊而移除。另 2 筆只掛載標題相符的版本：Kapoor & Narayanan 的 arXiv 版標題為「…ML-based Science」
  （與期刊版比值 0.892，只用 DOI）；Xia 等 Agentless 的期刊版標題去掉「Agentless:」（比值 0.909，只用 arXiv 編號）。
  查核後再移除 1 筆（Baker 等 2019 hide-and-seek）：通過查核，但其摘要未提及本文要引用的物理漏洞利用（該內容只在正文），依「貢獻句只寫摘要可證的內容」原則移除。
- **多字姓氏**：arXiv／出版頁紀錄只有全名，姓氏取最後一字（「Quentin Le Lidec」→ Lidec）；預期姓氏為多字（Le Lidec）時，改以全名最後 n 個字比對，仍須完全相等（`compare`，單元測試）。
  T501／T502 的預期姓氏都是單字，不受影響（refs.bib 中兩者的條目逐字不變）。
- **內容依據**：有 arXiv 紀錄者，「可比較數據」的英文原句須逐字見於入庫的 arXiv 摘要（附錄 A）；其餘以 OpenAlex 摘要閱讀（未入庫，附錄 B）。
  Anitescu & Potra 1997、Baumgarte 1972 在 OpenAlex 與 Semantic Scholar 都沒有摘要，貢獻句只寫 WebSearch 取得的出版頁首句與後續文獻的一致描述（方法要旨），不寫結果數字。
- **不列入**：引擎使用手冊（PyBullet Quickstart Guide、Bullet 原始碼說明）沒有 Crossref／arXiv 紀錄，依規則不列入 refs.bib；
  F003 的機制依據是 pybullet 3.2.7 原始碼（見 [F003 §2.1](../test-reports/2026-12-09_F003.md)），本文只引用已查核的論文。

## 2. 查核統計與分布

<!-- auto:stats -->
| 項目 | 數量 |
|---|---|
| 候選文獻 | 75 |
| 識別碼查詢（DOI 45／arXiv 49／出版頁 4） | 98 |
| 查詢結果：符合／不符／查無 | 98／0／0 |
| **通過（列入）** | **75** |
| 剔除（整筆不列入） | 0 |
| 通過條目中被剔除的次要識別碼 | 0 |
| 可比較數據原句：逐字見於 arXiv 摘要 | 58/58 |
| 連網查核：HTTP 請求／耗時 | 98／164.4 s |
<!-- /auto:stats -->

**年份 × 類別**（以權威紀錄年份計；2015 年以前者多為接觸數值方法與統計檢定的奠基工作：Wilson 1927、McNemar 1947、Baumgarte 1972、Stewart & Trinkle 1996、Benjamini & Hochberg 1995）：

<!-- auto:years -->
| 類別 | ≤ 2014 | 2015–17 | 2018–20 | 2021–23 | 2024– | 合計 |
|---|---|---|---|---|---|---|
| A 物理模擬器與接觸模型 | 8 | 0 | 1 | 4 | 1 | 14 |
| B 跨引擎比較與模擬保真度驗證 | 0 | 4 | 3 | 5 | 2 | 14 |
| C 模擬器假象、規格漏洞與模擬測試 | 0 | 1 | 1 | 3 | 0 | 5 |
| D 可重現性與統計報告 | 6 | 1 | 7 | 5 | 1 | 20 |
| E LLM 程式代理與自動化科研 | 0 | 0 | 0 | 11 | 11 | 22 |
| 合計 | 14 | 6 | 12 | 28 | 15 | 75 |
<!-- /auto:years -->

## 3. 分類文獻表

### A. 物理模擬器與接觸模型

時間步進互補接觸與約束穩定化的經典方法（Stewart & Trinkle、Anitescu & Potra、Baumgarte、Cline & Pai、Anitescu & Hart）、MuJoCo 與其軟約束、
互動式剛體模擬綜述、RaiSim 的逐接觸迭代、Drake 的凸柔順接觸、GPU 模擬（Isaac Gym），以及接觸模型的比較分析與接觸剛性對學習的影響。

<!-- auto:cat:A -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Todorov et al. 2012 [@todorov2012mujoco] | IROS | 提出為模型式控制設計的 MuJoCo：廣義座標遞迴多關節動力學、以速度步進法計算接觸（避開彈簧–阻尼的困難），正逆動力學皆可算且接觸存在時逆動力學仍有定義。 | T601a 的目標引擎；本專案自寫的逆動力學在 [T002](../test-reports/2026-11-01_T002.md) 以 PyBullet 為獨立實作交叉比對，MuJoCo 提供第三個獨立實作，接觸下的逆動力學可直接對照計算力矩內環。 | — |
| Todorov 2014 [@todorov2014convex] | ICRA | MuJoCo 的完整模擬管線：所有約束軟化以避免早期彈簧–阻尼法的不穩定與不真實穿透，同時保持可解析反算；摩擦接觸含滑動、扭轉與滾動摩擦。 | MuJoCo 的「軟約束」允許小量穿透並以參數控制回復，與 PyBullet 的穿透修正機制不同；T601b 比較 [F005](../test-reports/2026-12-10_F005.md) 類穿透彈出時須同時記錄兩引擎的約束軟化參數。 | — |
| Stewart & Trinkle 1996 [@stewart1996implicit] | Int. J. Numer. Methods Eng. | 提出含庫倫摩擦與非彈性碰撞的剛體時間步進法：不需明確辨識衝量，數值形式保證剛體不互相穿透，並示範步長縮小時收斂。 | 時間步進式互補接觸（PyBullet 所屬的家族）的源頭之一；[F005](../test-reports/2026-12-10_F005.md) 的穿透來自注入器直接設定位姿（不經動力學），任何時間步進法都無法避免，引擎間的差異在於之後如何把物體推出（見 Baumgarte、Cline & Pai）。 | — |
| Anitescu & Potra 1997 [@anitescu1997formulating] | Nonlinear Dynamics | 把含庫倫摩擦的多剛體動態接觸寫成線性互補問題（LCP）並證明可解，成為速度層級時間步進接觸的標準形式之一。 | Bullet 類引擎的接觸求解屬速度層級互補法的近似（迭代投影），此文給出其理論基礎；本專案的接觸結論（[T005](../test-reports/2026-11-03_T005.md) 夾持力轉折、[T109](../test-reports/2026-11-18_T109.md) 倒角滑入）都建立在這類離散化上，T601b 以不同接觸公式的 MuJoCo 對照。 | — |
| Baumgarte 1972 [@baumgarte1972stabilization] | Comput. Methods Appl. Mech. Eng. | 提出以約束及其導數的線性組合回饋抑制約束漂移的穩定化方法（Baumgarte 穩定化），參數選擇決定回復速度與穩健度。 | PyBullet 以 ERP／CFM 類參數設定約束誤差回授，屬此類位置回授穩定化；[F005](../test-reports/2026-12-10_F005.md) 中物件被瞬移到與治具穿透 6.4／17.8 mm 後被彈出撞到鄰件，與「大穿透下修正項注入速度」的機制相符（本專案未逐行檢查 Bullet 的穿透修正原始碼）。 | — |
| Cline & Pai 2003 [@cline2003post] | ICRA | 指出局部 LCP 接觸解不保持原約束、需要穩定化，提出在互補框架內做後穩定化，消除等式與不等式約束的漂移且不需調參，並與 Baumgarte 穩定化比較。 | 說明「穿透修正方式」本身是引擎設計選擇：後穩定化把位置投影回可行集而不注入速度；[F005](../test-reports/2026-12-10_F005.md) 的彈出若改用此類修正可能消失，T601b 可把它當作「引擎相依」的候選結論。 | — |
| Anitescu & Hart 2004 [@anitescu2004constraint] | Int. J. Numer. Methods Eng. | 為含關節、接觸與摩擦的 LCP 時間步進法加入幾何約束穩定化，每步只解一個 LCP，證明速度有界且約束不可行量以步長與目前速度為上界。 | 給出穿透（約束不可行量）隨步長與目前速度縮放的理論界；[F003](../test-reports/2026-12-09_F003.md) 的機制分析中夾持穿透只有 0.01–0.05 mm 且物件與指墊相對靜止，舊接觸點因而不會因距離超限被移除——小穿透正是快取點長期存在的條件。 | — |
| Bender et al. 2014 [@bender2014interactive] | Computer Graphics Forum | 互動式剛體模擬（遊戲引擎與設計工具）的狀態報告：整理 20 年來成熟的物理、模型、數值方法與演算法，並以教學方式呈現數學細節。 | Bullet 屬互動式／遊戲引擎家族；[F003](../test-reports/2026-12-09_F003.md) 的根因是 Bullet 為效能保存的持久接觸流形（依 pybullet 3.2.7 原始碼分析），此綜述提供這類引擎的模型與演算法背景。 | — |
| Hwangbo et al. 2018 [@hwangbo2018per] | IEEE RA-L | 提出逐接觸二分迭代的接觸動力學求解法（RaiSim），在複雜接觸情境明顯優於最常見的投影 Gauss–Seidel（PGS），並嚴守動力學原則使 50 Hz 仍穩定。 | Bullet 的接觸求解屬 PGS 類（sequential impulse）迭代；此文指出 PGS 在多接觸情境的不足，對應本專案夾持（兩指墊多點接觸）結果對求解器的潛在敏感度，T601b 應檢查求解器迭代數與步長。 | — |
| Castro et al. 2023 [@castro2023unconstrained] | IEEE T-RO | 提出柔順摩擦接觸的無約束凸形式（Drake），可暖啟動、全域收斂，含摩擦仍達二階精度，並能精確解析靜摩擦與接觸轉換。 | 靜摩擦（黏著）解析的精度直接影響 [T005](../test-reports/2026-11-03_T005.md) 的夾持力轉折與 [T109](../test-reports/2026-11-18_T109.md) 的倒角滑入；此文的精度指標可作為 T601b 跨引擎比較的量測方法參考。 | 含摩擦接觸仍達二階精度<sup>[E]</sup> |
| Makoviychuk et al. 2021 [@makoviychuk2021isaac] | arXiv:2108.10470 | Isaac Gym 把物理模擬與策略網路都放在 GPU 上、直接以張量交換資料，訓練速度比 CPU 模擬＋GPU 網路的傳統設定快 2–3 個數量級。 | 本專案 RL 訓練以 CPU 單核 PyBullet 為主，[T207c](../test-reports/2026-12-03_T207c.md) 的 RL 合計 24.5 核·時；GPU 平行模擬可改變 T602 預算縮放的成本軸，但接觸模型與 PyBullet 不同，結論需跨引擎確認。 | 比 CPU 模擬＋GPU 網路快 2–3 個數量級<sup>[E]</sup> |
| Liu & Negrut 2021 [@liu2021role] | Annu. Rev. Control Robot. Auton. Syst. | 綜述物理模擬在機器人中的角色：如何模擬機器人（感測與致動）、環境與人員，整理既有工具，並討論限制模擬在智慧機器人設計中角色的因素。 | 本專案全部結果來自 PyBullet 模擬；此文對模擬限制的整理是論文 P2／P3 限制段與 T609 實機驗證協定的背景依據。 | — |
| Le Lidec et al. 2024 [@lelidec2024contact] | IEEE T-RO | 綜述機器人模擬器的接觸模型與數值方法（Signorini 條件、庫倫定律、最大耗散原理在各引擎中的轉寫），逐一指出各引擎的物理鬆弛與數值限制，並建立物理與計算兩面的基準。 | 是 T601b 最直接的方法參照：此文發現常用近似會嚴重擴大 reality gap；本專案 [F003](../test-reports/2026-12-09_F003.md) 的接觸流形假象屬「數值實作」層級的偏差，與此文討論的「模型鬆弛」不同層級，可互補。 | 常用近似會嚴重擴大 reality gap<sup>[E]</sup> |
| Parmar et al. 2021 [@parmar2021fundamental] | IROS | 以改變柔順接觸模擬器的剛性隔離接觸非平滑性的效應，發現即使簡單系統，剛性本身就大幅劣化學習動力學模型的訓練、泛化與資料效率。 | 提醒模擬器的接觸剛性設定會影響學習結果；本專案 RL 結論（[T207a](../test-reports/2026-12-02_T207a.md)）在單一 PyBullet 接觸設定下取得，T601／T602 若換引擎或剛性，學習曲線可能改變。 | 僅剛性就大幅劣化訓練、泛化與資料效率<sup>[E]</sup> |
<!-- /auto:cat:A -->

### B. 跨引擎比較與模擬保真度驗證

同一模型多引擎並排（Erez 等）、在同一求解器下比較接觸模型（Horak & Trinkle）、模擬器綜述與評比（含 PyBullet 的 ROS 2 手臂操作比較），
以及以實機資料檢驗模擬（衝擊、手內操作、推動資料集、伸取與互動任務）與「模擬評估能否預測實機表現」（SRCC、SIMPLER）。

<!-- auto:cat:B -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Erez et al. 2015 [@erez2015simulation] | ICRA | 提出機器人導向的模擬效能量測，並以同一模型在多個引擎（Bullet、Havok、MuJoCo、ODE、PhysX）並排比較：各引擎在其設計目標的系統上最佳，MuJoCo 勝出機器人類測試。 | T601a「同一模型、多引擎並排」的直接先例；本專案已有 RNE 與 PyBullet 的比對（[T002](../test-reports/2026-11-01_T002.md)），加入 MuJoCo 後可沿用此文的精度–速度權衡量測。 | — |
| Horak & Trinkle 2019 [@horak2019similarities] | IEEE RA-L | 在同一個 PGS 求解器下比較四種接觸模型，以避免把求解法差異混入模型差異，並以滑動、楔入、抓取與堆疊實驗展示各模型差異的後果。 | 本專案的抓取（[T005](../test-reports/2026-11-03_T005.md)）、楔入／插入（[T109](../test-reports/2026-11-18_T109.md)）與堆疊正是此文的四類實驗情境；T601b 應同樣區分「模型差異」與「求解器差異」。 | — |
| Collins et al. 2021 [@collins2021review] | IEEE Access | 依機器人研究子領域整理物理模擬器的功能、優點、應用與使用情境，協助研究者選擇模擬器。 | 提供 T601 選擇 MuJoCo 作為第二引擎的背景；本專案選 PyBullet 的理由（開源、DIRECT 離屏渲染、URDF）在 [T002](../test-reports/2026-11-01_T002.md) 已說明。 | — |
| Körber et al. 2021 [@korber2021comparing] | arXiv:2103.04616 | 以工業應用情境為基準，在不同硬體上比較 4 個機器人與 RL 模擬環境的執行效能，發現單核效能最關鍵，多核可平行跑多個模擬。 | 與本專案「每個模擬 1 核、多行程平行」的做法一致（[T207a](../test-reports/2026-12-02_T207a.md) 4 行程）；T602 預算縮放的核·時換算可沿用此設定。 | 單核效能最關鍵<sup>[E]</sup> |
| Audonnet et al. 2022 [@audonnet2022systematic] | ICCAS | 以相同參數、任務與情境比較 ROS 2 相容的模擬軟體在機械手臂操作上的長時間運作、任務成功、重複性與資源用量。 | 此文在手臂取放與堆疊上發現沒有整體最佳者，PyBullet 資源用量低；本專案選 PyBullet 符合資源考量，但穩定性面向需 T601 以第二引擎檢查。 | 無整體最佳；Ignition、Webots 較穩定，PyBullet、CoppeliaSim 資源用量較低<sup>[E]</sup> |
| Kaup et al. 2024 [@kaup2024review] | arXiv:2407.08590 | 依熱門度、功能、品質、易用性與 RL 能力評比 9 個物理引擎／框架，認為 MuJoCo 因效能與彈性領先，並強調 RL 研究的透明度與可重現性。 | 支持 T601 以 MuJoCo 作為跨引擎對照；此文對可重現性的呼籲與本專案的逐位元重現規範（[T401](../test-reports/2026-12-11_T401.md)）一致。 | MuJoCo 因效能與彈性領先，但有易用性挑戰<sup>[E]</sup> |
| Acosta et al. 2022 [@acosta2022validating] | IEEE RA-L | 以實驗資料辨識 Drake、MuJoCo、Bullet 的接觸參數並比較其重現實際衝擊軌跡的能力：方塊拋擲時非彈性衝擊重現良好、彈性衝擊不行；Cassie 落地的整體運動可重現。 | 少數同時比較 Bullet 與 MuJoCo 且對照實機的研究；本專案的接觸情境以準靜態夾持與滑入為主，與此文的高速衝擊互補，T601b 可沿用其參數辨識流程。 | 方塊拋擲：非彈性衝擊可重現、彈性衝擊不行<sup>[E]</sup> |
| Fazeli et al. 2017 [@fazeli2017empirical] | ICRA | 以動作捕捉的實際平面衝擊評估 6 種常用剛體衝擊模型的預測能力，討論幾何與初始條件不確定性，並指出分岔使預測在狀態空間中聚成數區。 | 說明即使參數調好，接觸結果仍對初始條件敏感；本專案以同種子逐位元重現避開這種敏感度，但跨引擎（T601b）或實機（T609）比較時須以分布而非單一軌跡比較。 | — |
| Kolbert et al. 2017 [@kolbert2017experimental] | ISER（SPAR） | 以數千次受控實驗（250 Hz 量測運動與接觸力）評估接觸模型對手內滑動、樞轉、滾動的預測：庫倫摩擦＋最大能量原理只能一階推理，主要限制為多個硬接觸的力解不唯一、接觸柔度與製造缺陷。 | 「多個硬接觸的力解不唯一」與本專案 [F003](../test-reports/2026-12-09_F003.md) 指墊上多個接觸點（含反向舊點）的情況相關：力分配不唯一時，求解器的快取與暖啟動會決定結果。 | 數千次受控試驗、250 Hz 量測運動與接觸力<sup>[E]</sup>；多個硬接觸的力解不唯一是主要限制之一<sup>[E]</sup> |
| Yu et al. 2016 [@yu2016more] | IROS | 提供高保真度平面推動資料集（推動條件 6 個維度：材質、形狀、接觸位置、方向、速度、加速度），量化摩擦的變異並評估推動模型的常見假設。 | 真實摩擦有變異，本專案 [T207b](../test-reports/2026-12-03_T207b.md) 以摩擦擾動檢驗穩健度；此資料集可作為 T609 實機驗證時摩擦參數範圍的參考。 | 推動條件 6 個維度<sup>[E]</sup> |
| Collins et al. 2019 [@collins2019quantifying] | ICRA | 以 Kinova 手臂與動作捕捉建立實機真值，量化多個模擬器在伸取與互動任務的準確度，指出各模擬器的強弱與顯著差異處。 | T609 實機驗證協定的直接參照（同為手臂、同以動作捕捉為真值）；本專案模擬內的 FK 與逆動力學一致性（[T002](../test-reports/2026-11-01_T002.md)）不代表與實機一致。 | 各模擬器有顯著差異之處<sup>[E]</sup> |
| Choi et al. 2021 [@choi2021use] | PNAS | NSF/DoD/NIST 研討會觀點：經充分驗證的模擬可作為機器人的虛擬試驗場，討論機器人動力學、虛擬世界、感測、人機互動與通訊模擬的障礙與建議。 | 此文強調模擬必須「經過驗證」；本專案以解析模型與跨實作比對驗證（[T002](../test-reports/2026-11-01_T002.md)、[T005](../test-reports/2026-11-03_T005.md)），仍缺實機驗證（T609）。 | — |
| Kadian et al. 2020 [@kadian2020sim2real] | IEEE RA-L | 提出以 Sim-vs-Real 相關係數（SRCC）衡量模擬器的預測力；Habitat 導航挑戰的 SRCC 只有 0.18，主因是代理利用碰撞動力學沿牆滑行等模擬器缺陷，調整模擬參數後升到 0.844。 | 是本次檢索中直接報告「學習代理利用模擬器碰撞假象」的研究；本專案 [F003](../test-reports/2026-12-09_F003.md)／[F005](../test-reports/2026-12-10_F005.md) 的假象出現在腳本工作站流程、由 QA 重建回合發現，RL 策略是否利用類似假象未系統檢查，P2 的傳統 vs RL 比較須說明兩者共享同一模擬器。 | 挑戰設定的成功率 SRCC 0.18<sup>[E]</sup>；代理利用碰撞動力學沿牆滑行<sup>[E]</sup>；調整模擬參數後 SRCC 0.18 → 0.844<sup>[E]</sup> |
| Li et al. 2024 [@li2024evaluating] | arXiv:2405.05941 | SIMPLER：不建完整數位分身，只緩解控制與視覺落差，建立常見實機設定的模擬評估環境；配對的模擬–實機評估顯示策略表現強相關。 | 提供「模擬評估能否代表實機」的量化方法（配對評估＋相關）；T609 可用同樣的配對設計檢驗本專案模擬結論的可轉移性。 | 配對評估：模擬與實機的策略表現強相關<sup>[E]</sup> |
<!-- /auto:cat:B -->

### C. 模擬器假象、規格漏洞與模擬測試

最佳化程序暴露程式與模擬器錯誤的紀錄、獎勵駭客的定義與實證、機器學習事故風險，以及機器人開發者以模擬做測試的困難（含可重現性）。

<!-- auto:cat:C -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Lehman et al. 2020 [@lehman2020surprising] | Artificial Life | 群眾撰寫、經事實查核的數位演化軼事集：演化出的演算法與個體常規避設計者意圖、暴露程式中未察覺的錯誤，這些事件過去多以口耳相傳而未發表。 | 「最佳化程序會找出模擬器漏洞」的系統性紀錄；本專案的 [F003](../test-reports/2026-12-09_F003.md)、[F005](../test-reports/2026-12-10_F005.md) 不是由最佳化找到，而是由 QA 重建回合發現，說明假象也會在非學習的腳本流程中出現。 | 演化出的個體暴露程式中未察覺的錯誤<sup>[E]</sup> |
| Amodei et al. 2016 [@amodei2016concrete] | arXiv:1606.06565 | 把機器學習系統的事故風險整理為 5 個實務研究問題：避免副作用、避免獎勵駭客、可擴展監督、安全探索與分布偏移。 | 獎勵駭客與分布偏移是本專案 RL 結論的兩個風險來源：[T204](../test-reports/2026-11-26_T204.md) 的分段獎勵設計與 [T303](../test-reports/2026-12-07_T303.md) 的動態失配掃描分別對應。 | 5 個事故風險研究問題<sup>[E]</sup> |
| Afzal et al. 2021 [@afzal2021simulation] | ICST | 調查 82 位機器人開發者如何在測試中使用模擬：84 % 以模擬測試，歸納 10 項阻礙，包括模擬與現實落差、缺乏可重現性與資源成本。 | 開發者回報的「缺乏可重現性」在本專案以同種子逐位元重現與旗標保留舊行為處理（[F003](../test-reports/2026-12-09_F003.md)–[F007](../test-reports/2026-12-10_F007.md) 各修正皆以旗標重現舊報告）；「模擬與現實落差」則留給 T609。 | — |
| Skalse et al. 2022 [@skalse2022defining] | NeurIPS 35 | 首次形式化定義獎勵駭客（優化代理獎勵反而降低真實獎勵），證明對所有隨機策略而言，兩個獎勵函數只有在其一為常數時才不可駭，並給出確定性策略下的條件。 | 說明以分段塑形獎勵訓練的策略（[T204](../test-reports/2026-11-26_T204.md)）在理論上無法保證與任務目標一致，因此本專案以任務層的成功判據（放置精度、夾爪張開、無接觸）評估而非以回合獎勵評估。 | 所有隨機策略下，只有常數獎勵才不可駭<sup>[E]</sup> |
| Pan et al. 2022 [@pan2022effects] | arXiv:2201.03544 | 在 4 個獎勵設定錯誤的 RL 環境系統性研究獎勵駭客：能力越強的代理越常利用設定錯誤，並在能力門檻出現行為的相變；提出異常策略偵測作為監控。 | 本專案的 RL 預算縮放（T602）會提高代理能力，此文預期可能出現「代理獎勵上升、任務指標下降」的相變，T602 須同時報告任務層指標。 | 能力越強越會利用獎勵設定錯誤<sup>[E]</sup> |
<!-- /auto:cat:C -->

### D. 可重現性與統計報告

深度 RL 的可重現性與種子數、RL 評估方法與可靠度指標、區間估計與 IQM、非決定性來源、ML 基準的變異來源、可重現性計畫與文件化程度、資料洩漏，
以及本專案直接使用的統計方法原始文獻（Wilson 區間、McNemar、Dietterich、Demšar、Benjamini–Hochberg）。

<!-- auto:cat:D -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Henderson et al. 2018 [@henderson2018deep] | AAAI | 檢討深度 RL 的可重現性：標準環境的非決定性加上方法內在變異使結果難以解讀，展示與常見基準比較時指標的變異，並提出報告準則。 | 本專案 RL 結論以 ≥ 3 個種子、固定 200 個測試情境與區間估計報告（[T205](../test-reports/2026-11-29_T205_final.md)、[T207a](../test-reports/2026-12-02_T207a.md)），對應此文的準則；[T401](../test-reports/2026-12-11_T401.md) 進一步發現函式庫版本也是非決定性來源。 | 環境非決定性加上方法變異使結果難以解讀<sup>[E]</sup> |
| Islam et al. 2017 [@islam2017reproducibility] | arXiv:1708.04133 | 研究連續控制策略梯度方法的超參數重要性、演算法變異與已發表結果的可重現性，提出與基準比較時的報告準則。 | 此文強調以一致的基準與超參數報告比較；本專案 [T207c](../test-reports/2026-12-03_T207c.md) 把失敗的訓練組態也計入成本（RL 合計 24.5 核·時），讓比較不只看最佳設定；超參數未做系統掃描，列為 T602 的限制。 | — |
| Colas et al. 2018 [@colas2018how] | arXiv:1806.08295 | 教學論文：說明隨機種子數與統計錯誤機率的關係，給出 t 檢定與 bootstrap 信賴區間所需的種子數，並討論違反檢定假設時的影響。 | 本專案 RL 結論的 3 個種子（[T205](../test-reports/2026-11-29_T205_final.md) 以 t₂ 區間報告）只能偵測大效應；T602 若要比較預算點之間的小差異，需依此文估計所需種子數。 | 說明種子數與統計錯誤機率的關係<sup>[E]</sup> |
| Colas et al. 2019 [@colas2019hitchhiker] | arXiv:1904.06979 | 比較各統計檢定在不同種子數與效應量下的偽陽性率與檢定力，並檢查違反常態、同分布、等變異假設時的穩健度，給出 RL 比較的準則與程式。 | 本專案以 Welch t 檢定比較種子間平均（[T205](../test-reports/2026-11-29_T205_final.md)），此文顯示其在小樣本、變異不等時的偽陽性率表現，可作為 T709 統計單元的教材依據。 | 以種子數與效應量比較各檢定的偽陽性率與檢定力<sup>[E]</sup> |
| Jordan et al. 2020 [@jordan2020evaluating] | ICML（PMLR 119） | 主張 RL 結果不一致源於有缺陷的評估指標，提出能在單一環境與跨環境彙總下產生可靠量測的評估方法。 | 本專案以固定 200 個測試情境評估所有方法（[T207a](../test-reports/2026-12-02_T207a.md)），屬「固定評估集」的做法；跨任務彙總（reach／pick／place／randplace）目前只列表未彙總，P2 可參考此文。 | — |
| Chan et al. 2019 [@chan2019measuring] | arXiv:1912.05663 | 提出量測 RL 可靠度的指標（訓練中與訓練後的變異與風險）與配套統計檢驗，並開源指標函式庫。 | 本專案多報成功率與平均，風險面向（最差情境、分位數）只在 [T207b](../test-reports/2026-12-03_T207b.md) 擾動掃描部分呈現；P2 可補充此文的風險指標。 | — |
| Agarwal et al. 2021 [@agarwal2021deep] | arXiv:2108.13264 | 指出少量訓練回合下只比較點估計會誤導：Atari 100k 案例中點估計與完整統計分析的結論明顯不同，主張報告區間估計、表現剖面與四分位平均（IQM）。 | 本專案成功率以 Wilson 區間、種子間以 t 區間報告（[T205](../test-reports/2026-11-29_T205_final.md)），對應此文的區間估計主張；IQM 與表現剖面尚未使用，可列入 T709 教材。 | 只看點估計與完整統計分析的結論明顯不同<sup>[E]</sup> |
| Patterson et al. 2024 [@patterson2024empirical] | JMLR | RL 實驗設計的完整指引：效能量測的統計假設、表現變異與穩定度、假設檢定、多代理比較、基準建構、超參數與實驗者偏誤，並列出文獻常見錯誤。 | 是 T709「實驗設計與統計推論」單元與 P2 方法段的主要參考；本專案 [T303](../test-reports/2026-12-07_T303.md) 以 Bonferroni 校正 35 個條件，屬此文討論的多重比較處理。 | — |
| Nagarajan et al. 2018 [@nagarajan2018deterministic] | arXiv:1809.05676 | 為深度 Q 學習建立完全決定性的實作，再逐一放開各非決定性來源，量測每個來源對表現變異的影響，發現單一來源即可顯著影響表現。 | 本專案要求同種子逐位元重現；[T401](../test-reports/2026-12-11_T401.md) 發現 numpy 2.4.6 與 2.5.3 之間 13/400 個 RL 回合成敗翻轉，屬此文「單一非決定性來源」的一個新實例（函式庫版本）。 | 單一非決定性來源即可顯著影響表現<sup>[E]</sup> |
| Pineau et al. 2021 [@pineau2021improving] | JMLR | 報告 NeurIPS 2019 可重現性計畫的三個組成（程式碼繳交政策、社群重現挑戰、可重現性檢核表）與其部署經驗。 | 本專案每份報告附可重現指令、JSON 與種子（[T403](../test-reports/2026-12-16_T403.md) 手冊彙整），對應此文的檢核表項目；論文 P1–P3 投稿時可直接對照此檢核表。 | 三個組成：程式碼繳交、重現挑戰、檢核表<sup>[E]</sup> |
| Gundersen & Kjensmo 2018 [@gundersen2018state] | AAAI | 以 6 個可重現性指標調查 IJCAI 與 AAAI 的 400 篇論文：沒有論文記錄全部變數，各因子只記錄 20–30 % 的變數，部分指標隨時間改善。 | 本專案的報告格式（目的、參數、可重現指令、結果 JSON）與 [T404](../test-reports/2026-12-16_T404.md) 的數值溯源檢查，針對的正是此文指出的「記錄不足」。 | — |
| Bouthillier et al. 2021 [@bouthillier2021accounting] | arXiv:2103.03098 | 建模整個基準比較流程，顯示資料抽樣、參數初始化與超參數選擇的變異顯著影響結果；把更多變異來源納入不完美估計量，能以少 51 倍的算力逼近理想估計。 | 本專案 RL 的變異只來自訓練種子與評估情境，超參數固定；此文建議把超參數也當作隨機來源，T602 的預算縮放可據此設計。 | 納入更多變異來源可以少 51 倍算力逼近理想估計<sup>[E]</sup> |
| Wilson 1927 [@wilson1927probable] | JASA | 提出二項比例的 Wilson score 信賴區間（由常態近似反解比例，而非以樣本比例代入標準誤）。 | 本專案所有成功率的區間（[T205](../test-reports/2026-11-29_T205_final.md)、[T207a](../test-reports/2026-12-02_T207a.md)、[T208b](../test-reports/2026-12-04_T208b.md)）用 Wilson score 區間（`sixaxis/stats.py`）；成功率接近 0 或 1 時仍有合理寬度。 | — |
| Brown et al. 2001 [@brown2001interval] | Statistical Science | 指出標準 Wald 區間的覆蓋率行為混亂且比一般認為的更持久，比較多種替代區間後建議小樣本用 Wilson 或 Jeffreys 區間、大樣本用 Agresti–Coull 區間。 | 本專案選用 Wilson 區間的依據（[T205](../test-reports/2026-11-29_T205_final.md) 統計方法段即引用此文）；本專案多數成功率接近 1，正是 Wald 區間覆蓋率失準的範圍。 | — |
| McNemar 1947 [@mcnemar1947note] | Psychometrika | 提出判斷相關（配對）比例差異顯著性的公式，並指出其中一式的卡方等價形式（McNemar 檢定）。 | [T207a](../test-reports/2026-12-02_T207a.md) 以精確 McNemar 檢定比較同一組情境上傳統與 RL 的成敗（只用不一致對），即此文的配對比例檢定。 | — |
| Dietterich 1998 [@dietterich1998approximate] | Neural Computation | 比較 5 種判斷學習演算法優劣的近似檢定的型一錯誤與檢定力：兩比例差檢定與隨機切分配對 t 檢定不應使用；演算法只能跑一次時 McNemar 是唯一型一錯誤可接受的檢定。 | 支持 [T207a](../test-reports/2026-12-02_T207a.md) 在固定測試情境上用 McNemar 而非兩比例檢定比較傳統與 RL；RL 每個訓練種子只評估一次，正是此文「只能執行一次」的情境。 | — |
| Demšar 2006 [@demsar2006statistical] | JMLR | 檢視多演算法、多資料集比較的統計檢定，建議兩演算法用 Wilcoxon 符號秩檢定、多演算法用 Friedman 檢定與事後檢定，並提出臨界差（CD）圖。 | [T207a](../test-reports/2026-12-02_T207a.md) 對週期時間同時報告配對 t 與 Wilcoxon，對應此文的建議；P2 若彙總多個任務比較多種方法，可用 Friedman＋CD 圖。 | — |
| Benjamini & Hochberg 1995 [@benjamini1995controlling] | J. R. Stat. Soc. B | 提出控制偽發現率（FDR，錯誤拒絕假設的期望比例）的逐步程序：所有假設為真時等同 FWER，其餘情況較寬鬆，檢定力明顯提高。 | [T303](../test-reports/2026-12-07_T303.md) 以 Bonferroni（控制 FWER）校正 35 個條件後無任何條件顯著；T604 的多重比較若改控制 FDR 可提高檢定力，但兩種結論的意義不同須分開陳述。 | — |
| Kapoor & Narayanan 2023 [@kapoor2023leakage] | Patterns | 調查採用 ML 的 17 個領域、294 篇論文的資料洩漏，提出 8 類洩漏分類與模型資訊表；修正錯誤後，內戰預測的複雜模型不再顯著優於邏輯迴歸。 | 本專案失敗偵測門檻以校正種子 0–99 設定、在測試種子 1000–1199 評估（[T208b](../test-reports/2026-12-04_T208b.md)），屬此文防止洩漏的做法；T605 學習式偵測器與 T703 課程須沿用同一切分。 | — |
| Dasari et al. 2022 [@dasari2022rb2] | arXiv:2203.08098 | 提出以最先進實作＋任務協定構成的操作基準 RB2，並以跨實驗室資料彙整出全域排名；兩個實驗室的結果顯示開環行為複製等簡單基準勝過較複雜模型。 | 說明不同設定下排名會變動；本專案的傳統 vs RL 排名（[T207a](../test-reports/2026-12-02_T207a.md)）只在單一模擬工作站上成立，P2 須避免把排名一般化到其他設定。 | 開環行為複製等簡單基準勝過較複雜模型<sup>[E]</sup> |
<!-- /auto:cat:D -->

### E. LLM 程式代理與自動化科研

程式生成與軟體工程代理的評估（HumanEval、SWE-bench、SWE-agent、OpenHands、Agentless、EvalPlus）、開發者生產力實驗、長任務時間視野、
程式安全與測試生成、自動化科研系統與其獨立評估（AI Scientist、Coscientist、MLAgentBench、PaperBench、CORE-Bench）、LLM 的引用捏造，以及 LLM 用於機器人開發（獎勵設計、模擬任務生成、策略程式）。

<!-- auto:cat:E -->
| 文獻 | 出處 | 一句話貢獻 | 與本專案的關係 | 可比較數據 |
|---|---|---|---|---|
| Chen et al. 2021 [@chen2021evaluating] | arXiv:2107.03374 | 提出 Codex 與以功能正確性衡量程式合成的 HumanEval：Codex 解 28.8 %（GPT-3 為 0 %），每題取樣 100 次可解 70.2 %，並討論長鏈運算與變數綁定的限制。 | 以單元測試判定功能正確是程式代理評估的基礎；本專案以 pytest 全過為推送條件，但 QA 規則另要求測試檢驗「宣稱的性質」而非只檢查能執行（[T404](../test-reports/2026-12-16_T404.md) 溯源檢查即為一例）。 | HumanEval：Codex 28.8 %、GPT-3 0 %<sup>[E]</sup>；每題取樣 100 次可解 70.2 %<sup>[E]</sup> |
| Jimenez et al. 2023 [@jimenez2023swebench] | arXiv:2310.06770 | 提出 SWE-bench：取自 12 個 Python 專案真實 GitHub issue 的 2,294 題，模型須在整個程式庫中修改程式碼解決問題；當時最佳模型只解 1.96 %。 | 代表「單一 issue 級」的代理評估；本專案由排程代理跨多次 session 連續開發（每次推進一項並全套測試），任務粒度與時間尺度遠大於 SWE-bench 的單題修補，是論文 P3 的定位差異。 | 12 個專案、2,294 題<sup>[E]</sup>；最佳模型只解 1.96 %<sup>[E]</sup> |
| Yang et al. 2024 [@yang2024sweagent] | NeurIPS 37 | 提出 SWE-agent 與專為語言模型代理設計的代理–電腦介面（ACI），顯著提升建立／編輯檔案、瀏覽程式庫與執行測試的能力，SWE-bench pass@1 達 12.5 %。 | 此文顯示介面設計影響代理表現；本專案的 CLAUDE.md（模組地圖、旗標慣例、報告流程）扮演類似「專案層 ACI」的角色，P3 可分析其演進。 | SWE-bench pass@1 12.5 %、HumanEvalFix 87.7 %<sup>[E]</sup> |
| Wang et al. 2024 [@wang2024openhands] | arXiv:2407.16741 | OpenHands：讓 AI 代理以寫程式、命令列與瀏覽網頁和世界互動的開源平台，含沙箱執行、多代理協調與評估基準整合，在 15 個任務上評估代理。 | 本專案在雲端沙箱容器中以排程執行開發，與此類平台的執行模型相同；差異在於本專案以 repo 內文件（ROADMAP、PROGRESS）跨 session 保存狀態。 | 在 15 個具挑戰性的任務上評估代理<sup>[E]</sup> |
| Xia et al. 2024 [@xia2024agentless] | arXiv:2407.01489 | 提出不讓模型自主決策的三階段流程 Agentless（定位、修復、修補驗證），在 SWE-bench Lite 以低成本達到當時開源代理中最高的 32.00 %，並指出部分題目的描述不足或誤導。 | 此文顯示固定流程可勝過自由代理；本專案的每次執行流程（選項 → 實作 → 測試 → 報告 → 推送）由 CLAUDE.md 固定，屬類似「流程約束代理」的設計。 | SWE-bench Lite 32.00 %（96 個修正）、每題 0.70 美元<sup>[E]</sup> |
| Liu et al. 2023 [@liu2023your] | NeurIPS 36 | EvalPlus 以 LLM 與變異式測試產生器把 HumanEval 測試擴充 80 倍，抓出大量先前未偵測的錯誤程式，pass@k 下降最多 19.3–28.9 %，且測試不足會造成排名錯誤。 | 直接支持本專案 QA 的審查重點「測試是否真的檢驗宣稱的性質」：[T404](../test-reports/2026-12-16_T404.md) 的數值溯源與負對照、[T501](../test-reports/2026-12-18_T501.md) 的數字 +1 負對照都屬「加強測試以抓出未偵測錯誤」。 | pass@k 下降最多 19.3–28.9 %<sup>[E]</sup>；測試不足會造成排名錯誤<sup>[E]</sup> |
| Peng et al. 2023 [@peng2023impact] | arXiv:2302.06590 | 受控實驗：有 GitHub Copilot 的開發者以 JavaScript 實作 HTTP 伺服器的完成速度比對照組快 55.8 %，且效果因人而異。 | 此類生產力研究的單位是單一短任務；本專案提供的是長時程、完全由代理執行的開發紀錄（[T207c](../test-reports/2026-12-03_T207c.md) 統計了開發執行次數），可用的指標不同（P3）。 | 實驗組完成任務快 55.8 %<sup>[E]</sup> |
| Becker et al. 2025 [@becker2025measuring] | arXiv:2507.09089 | 隨機對照試驗：16 位有經驗的開源開發者在自己熟悉的成熟專案完成 246 個任務；允許使用 AI 工具反而使完成時間增加 19 %，與開發者自評（快 20 %）及專家預測相反。 | 提醒自評與實測可能相反；P3 對「AI 代理開發效率」的主張必須來自可量測紀錄（git 歷史、PROGRESS、測試數），不能用敘述性自評。 | 16 位開發者、246 個任務<sup>[E]</sup>；允許 AI 反而慢 19 %<sup>[E]</sup>；開發者事後自評快 20 %<sup>[E]</sup> |
| Kwa et al. 2025 [@kwa2025measuring] | NeurIPS 38 | 提出「50 % 任務完成時間視野」指標：前沿模型約 50 分鐘，且自 2019 年起約每 7 個月倍增，主要來自可靠度、錯誤修正、推理與工具使用能力的提升。 | 本專案每次排程執行約為數十分鐘到數小時的工作量，並由 QA 執行檢查前次成果；P3 可把每個 ROADMAP 項目的實際耗時與此文的時間視野對照。 | 前沿模型 50 % 時間視野約 50 分鐘<sup>[E]</sup>；自 2019 年約每 7 個月倍增<sup>[E]</sup> |
| Pearce et al. 2022 [@pearce2022asleep] | IEEE S&P | 以高風險 CWE 情境系統性測試 GitHub Copilot：89 個情境產生 1,689 個程式，約 40 % 含安全漏洞。 | 代理產生的程式需要獨立檢查；本專案以全套測試、ruff 與排程 QA 執行把關，但未做安全性審查（模擬專案的風險不同），P3 的限制段須說明。 | 89 個情境、1,689 個程式，約 40 % 有漏洞<sup>[E]</sup> |
| Hou et al. 2024 [@hou2024large] | ACM TOSEM | 系統性文獻回顧 2017 年 1 月至 2024 年 1 月的 395 篇 LLM 軟體工程研究，整理使用的模型、資料處理、最佳化與評估策略及成功的任務類別。 | 提供 P3 的文獻背景；此文涵蓋的多為單一軟體工程任務（生成、修補、測試），本專案則是整個研究型系統的長時程開發。 | 2017–2024 年 395 篇研究<sup>[E]</sup> |
| Lu et al. 2024 [@lu2024ai] | arXiv:2408.06292 | The AI Scientist：由前沿 LLM 產生研究構想、寫程式、執行實驗、作圖、撰寫完整論文並以自動審稿評估，每篇成本低於 15 美元。 | 與本專案同為「代理執行研究流程」，但本專案的方向由人（Dof）以 ROADMAP 設定、代理執行並由排程 QA 審查，研究問題不是代理自行產生。 | 每篇論文成本低於 15 美元<sup>[E]</sup> |
| Beel et al. 2025 [@beel2025evaluating] | ACM SIGIR Forum | 獨立評估 AI Scientist：新穎性判斷常出錯，42 % 實驗因程式錯誤失敗，部分論文含幻覺數值，引用少且過時；但產出速度與成本前所未見。 | 「幻覺數值」正是本專案 [T404](../test-reports/2026-12-16_T404.md) 數值溯源檢查要防止的錯誤（645 個數值記號全部可溯源）；文獻項目的逐筆查核（[T501](../test-reports/2026-12-18_T501.md)）則對應此文指出的引用問題。 | 42 % 實驗因程式錯誤失敗<sup>[E]</sup>；部分論文含幻覺數值<sup>[E]</sup> |
| Boiko et al. 2023 [@boiko2023autonomous] | Nature | Coscientist：以 GPT-4 驅動、結合網路與文件搜尋、程式執行與實驗自動化，自主設計、規劃並執行化學實驗，在 6 項任務展示（含鈀催化交叉偶聯的反應最佳化）。 | 代理操作實體實驗設備的例子；本專案目前只在模擬中執行，T609 實機驗證的協定需人員把關，不由代理自主操作設備。 | — |
| Huang et al. 2023 [@huang2023mlagentbench] | arXiv:2310.03302 | MLAgentBench：13 個機器學習實驗任務，代理可讀寫檔案、執行程式與檢查輸出；最佳代理平均成功率 37.5 %，舊資料集可達 100 %、新 Kaggle 題目低至 0 %。 | 本專案的 RL 訓練、評估與報告（[T205](../test-reports/2026-11-29_T205_final.md)、[T207a](../test-reports/2026-12-02_T207a.md)）就是代理執行的 ML 實驗；此文顯示新題目成功率低，提醒 P3 區分「依既有流程執行」與「開創新方法」。 | 最佳代理平均成功率 37.5 %<sup>[E]</sup>；舊資料集 100 % 到新 Kaggle 題目 0 %<sup>[E]</sup> |
| Starace et al. 2025 [@starace2025paperbench] | arXiv:2504.01848 | PaperBench：代理須從零重現 20 篇 ICML 2024 論文（8,316 個可評分子任務、與原作者共同制定評分規準），最佳代理平均重現分數 21.0 %，尚未超越人類博士生。 | 此文以「重現已發表研究」評估代理；本專案的排程 QA 執行以「重現自己的舊報告」檢查代理成果，是同一想法用於開發流程中的自我驗證。 | 8,316 個可評分子任務<sup>[E]</sup>；最佳代理平均重現分數 21.0 %<sup>[E]</sup> |
| Siegel et al. 2024 [@siegel2024corebench] | arXiv:2409.11363 | CORE-Bench：以 90 篇論文的 270 個任務評估代理能否用原始碼與資料重現研究結果（計算可重現性），最佳代理在最難級別只有 21 %。 | 本專案的報告都附可重現指令與 JSON，QA 抽查依指令重跑比對數值（例如 [T401](../test-reports/2026-12-11_T401.md) 的逐回合重現），屬此文所測的計算可重現性；P3 可報告抽查的重現成功率。 | 90 篇論文、270 個任務<sup>[E]</sup>；最難級別最佳代理 21 %<sup>[E]</sup> |
| Walters & Wilder 2023 [@walters2023fabrication] | Scientific Reports | 以 ChatGPT 撰寫 42 個主題的短文獻回顧並查核其 636 筆引用：GPT-3.5 有 55 %、GPT-4 有 18 % 為捏造；真實引用中也分別有 43 %、24 % 含實質錯誤。 | 是本專案 Phase 6 規則「每筆文獻以權威來源查核、不得憑記憶補寫」的直接理由；[T501](../test-reports/2026-12-18_T501.md)、[T502](../test-reports/2026-12-18_T502.md) 與本項的查核器只由權威紀錄產生書目。 | — |
| Ma et al. 2023 [@ma2023eureka] | arXiv:2310.12931 | Eureka 以 LLM 寫獎勵程式並以演化最佳化改進，在 29 個 RL 環境（10 種機器人形態）中 83 % 的任務勝過專家設計的獎勵，平均正規化提升 52 %。 | 代理自動化 RL 開發中最費工的獎勵設計；本專案 [T204](../test-reports/2026-11-26_T204.md) 的分階段獎勵由開發代理手寫並以腳本基準比較，未做自動獎勵搜尋。 | 83 % 的任務勝過專家獎勵、平均提升 52 %<sup>[E]</sup> |
| Wang et al. 2023 [@wang2023gensim] | arXiv:2310.01361 | GenSim 以 LLM 產生模擬任務與專家示範（把基準擴充 10 倍到 100 多個任務），多任務預訓練的策略在真實長時程任務比基準好 25 %。 | LLM 產生的模擬程式同樣可能帶入模擬器假象；本專案的經驗是假象由 QA 重建回合才發現（[F003](../test-reports/2026-12-09_F003.md)、[F005](../test-reports/2026-12-10_F005.md)），自動產生的任務更需要這類檢查。 | 實機長時程任務勝過基準 25 %<sup>[E]</sup> |
| Liang et al. 2023 [@liang2023code] | ICRA | Code as Policies：以程式碼 LLM 由自然語言指令產生機器人策略程式（感知處理、控制原語 API 組合），並以階層式程式生成在 HumanEval 解 39.8 %。 | 本專案 [T304](../test-reports/2026-12-07_T304.md) 以受控語言文法而非 LLM 生成程式，T608 計畫加入 LLM 前端但保留文法驗證與執行前預檢；此文代表「LLM 直接產生可執行策略」的另一端。 | 階層式程式生成在 HumanEval 解 39.8 %<sup>[E]</sup> |
| Schäfer et al. 2024 [@schafer2024empirical] | IEEE TSE | TestPilot 以 LLM 為 25 個 npm 套件的 1,684 個 API 函式自動產生單元測試，敘述覆蓋中位數 70.2 %、分支 52.8 %，明顯優於回饋導向的 Nessie。 | 覆蓋率不等於檢驗了正確性質；本專案的測試由代理撰寫，QA 規則要求審查「測試是否真的檢驗宣稱的性質」，P3 可量測測試數成長與 QA 找到的測試缺陷。 | 敘述覆蓋中位數 70.2 %、分支 52.8 %<sup>[E]</sup> |
<!-- /auto:cat:E -->

## 4. 本專案的現象與做法在文獻中的定位

「定位」欄：**沿用**＝方法直接採用文獻；**同類**＝文獻已報告同一現象或同一做法、條件不同；**延伸**＝文獻中有對應元件，本專案的組合或評估方式未見於本次檢索；
**未見報告**＝本次檢索（含 T501 68 篇、T502 70 篇）沒有找到報告同一機制的文獻。

### 4.1 F003／F005 類模擬器假象是否已被報告

| # | 本專案現象（出處） | 文獻中的對應 | 定位 | 說明與差異 |
|---|---|---|---|---|
| 1 | **F003 接觸流形鎖死**：PyBullet 持久接觸流形的世界座標法向不隨持物轉動更新，持物淨轉角 \|Δψ\| > 90° 才出現反向舊點（受控 350/350），兩指皆有且夾角 ≳ 130° 時鬆爪鎖死、只有一指時物件被拖走最大 50.8 mm（[F003](../test-reports/2026-12-09_F003.md)） | [@lelidec2024contact; @horak2019similarities; @kolbert2017experimental; @bender2014interactive; @erez2015simulation] | 未見報告（機制）＋同類（接觸數值近似造成偏差） | 文獻已報告：各引擎的接觸物理鬆弛與數值限制會擴大 reality gap [@lelidec2024contact]、不同接觸模型在抓取與堆疊上給出不同結果 [@horak2019similarities]、多個硬接觸的力解不唯一 [@kolbert2017experimental]。但本次檢索沒有任何文獻報告「快取接觸點的法向不隨物體轉動更新」這個機制；F003 的分析來自引擎原始碼，屬實作層級、可回報引擎開發者的發現。T601b 以 MuJoCo 重做同一受控試驗即可判定是否為 Bullet 特有。 |
| 2 | **F005 注入器把物件瞬移進治具**：推移注入以 `resetBasePositionAndOrientation` 把方塊放到與擋板穿透 6.4／17.8 mm 的位置，下一步接觸求解把它彈出撞到鄰件（[F005](../test-reports/2026-12-10_F005.md)） | [@baumgarte1972stabilization; @cline2003post; @anitescu2004constraint; @todorov2014convex; @stewart1996implicit] | 同類（原理已知）＋未見報告（作為故障注入的假象） | 約束漂移與穿透修正是多體模擬的經典問題：Baumgarte 以回授修正、Cline & Pai 在互補框架內做後穩定化並與 Baumgarte 比較、MuJoCo 以軟約束避免不真實穿透——「瞬移進穿透 → 彈出」可由這些機制預期。T502 收錄的故障注入研究注入的是軟體介面或感測值 [@hutchison2018robustness; @jha2019ml]，未討論「物理層注入本身產生假象」；本專案以純幾何靜態間隙檢查在注入前排除。 |
| 3 | **學習或最佳化利用模擬器缺陷**：本專案的假象出現在腳本工作站流程、由 QA 重建回合發現；RL 策略是否利用類似假象未系統檢查 | [@kadian2020sim2real; @lehman2020surprising; @pan2022effects; @skalse2022defining; @amodei2016concrete] | 同類（文獻已報告）；本專案待檢查 | Kadian 等發現導航代理利用碰撞動力學沿牆滑行，使模擬與實機的 SRCC 只有 0.18；數位演化的個體常暴露程式錯誤 [@lehman2020surprising]；能力越強的代理越會利用設定錯誤 [@pan2022effects]。F003／F005 說明假象不只在被最佳化器利用時出現；T602 提高 RL 預算（能力）時應同時看任務層指標，P2 須說明傳統與 RL 共享同一模擬器。 |
| 4 | **單一引擎的依賴**：本專案只用 PyBullet；自寫 RNE 與 PyBullet 的 FK／逆動力學一致，自由擺動 2 s 後相差 5.40 rad（混沌放大，[T002](../test-reports/2026-11-01_T002.md)） | [@erez2015simulation; @acosta2022validating; @audonnet2022systematic; @collins2019quantifying; @kaup2024review; @korber2021comparing] | 同類（方法既有） | 「同一模型多引擎並排」是既有做法 [@erez2015simulation]；共同結論是沒有整體最佳引擎 [@audonnet2022systematic]、接觸結果隨引擎與參數而變 [@acosta2022validating]。T601b 應先辨識接觸參數再比較，並以分布而非單一軌跡比較 [@fazeli2017empirical]。 |

**小結（回答 ROADMAP 問題）**：F003 的**機制**（持久接觸流形法向不隨持物轉動更新）在本次檢索的文獻中未見報告；文獻報告的是更一般的現象——接觸模型的近似與數值實作會擴大
reality gap、不同引擎給出不同接觸結果、學習代理會利用碰撞假象。F005 的**原理**（大穿透的位置修正注入速度）屬約束穩定化的已知性質，但「故障注入器本身製造物理假象」
未見於本次與 T502 檢索的故障注入文獻。兩者都是在驗證流程（QA 重建回合）而非學習過程中被發現，這是本專案對「模擬器假象」文獻的補充，也是 T601b 與論文 P3 的素材。

### 4.2 可重現性與統計報告

| # | 本專案做法（出處） | 文獻中的對應 | 定位 | 說明與差異 |
|---|---|---|---|---|
| 5 | 成功率一律以 Wilson score 區間報告（`sixaxis/stats.py`，[T205](../test-reports/2026-11-29_T205_final.md)） | [@wilson1927probable; @brown2001interval] | 沿用 | Brown 等建議小樣本用 Wilson 或 Jeffreys 區間；本專案多數成功率接近 1，正是 Wald 區間覆蓋率失準的範圍。 |
| 6 | 同一組 200 個情境上以精確 McNemar 檢定比較傳統與 RL 的成敗、週期時間以配對 t／Wilcoxon（[T207a](../test-reports/2026-12-02_T207a.md)） | [@mcnemar1947note; @dietterich1998approximate; @demsar2006statistical] | 沿用 | Dietterich 指出演算法只能執行一次時 McNemar 是唯一型一錯誤可接受的檢定；Demšar 建議兩方法比較用 Wilcoxon。多方法跨任務彙總（Friedman＋CD 圖）尚未使用。 |
| 7 | RL 結論 ≥ 3 個訓練種子、種子間平均 ± 標準差與 t 區間、Welch 檢定（[T205](../test-reports/2026-11-29_T205_final.md)） | [@henderson2018deep; @colas2018how; @colas2019hitchhiker; @agarwal2021deep; @patterson2024empirical; @jordan2020evaluating] | 同類（種子數偏少） | 3 個種子只能偵測大效應 [@colas2018how]；Agarwal 等建議區間估計、表現剖面與 IQM。本專案以固定 200 個測試情境降低評估變異，但訓練種子的變異仍是主要不確定性來源。 |
| 8 | 多條件掃描以 Bonferroni 校正（35 個條件，[T303](../test-reports/2026-12-07_T303.md)） | [@benjamini1995controlling; @patterson2024empirical] | 沿用 | Bonferroni 控制 FWER、偏保守；T604 若改控制 FDR 可提高檢定力，但兩者的結論意義不同須分開陳述。 |
| 9 | 同種子逐位元重現；numpy 2.4.6 → 2.5.3 使 13/400 個 RL 回合成敗翻轉，以兩版本快照記錄（[T401](../test-reports/2026-12-11_T401.md)） | [@nagarajan2018deterministic; @henderson2018deep; @bouthillier2021accounting; @afzal2021simulation] | 同類＋延伸 | 「單一非決定性來源即可顯著影響表現」[@nagarajan2018deterministic]；本專案的新實例是**數值函式庫版本**在固定種子、單執行緒下仍改變接觸模擬的回合結果。開發者也把「缺乏可重現性」列為以模擬測試的主要困難 [@afzal2021simulation]。 |
| 10 | 失敗偵測門檻以校正種子 0–99 設定、在測試種子 1000–1199 評估（[T208b](../test-reports/2026-12-04_T208b.md)） | [@kapoor2023leakage] | 沿用 | 對應 Kapoor & Narayanan 的訓練／測試分離（防止洩漏）；T605 學習式偵測器與 T703 課程須沿用同一切分。 |
| 11 | 所有結果來自模擬，未與實機配對驗證 | [@kadian2020sim2real; @li2024evaluating; @collins2019quantifying; @choi2021use] | 未驗證（T609） | 文獻以配對的模擬–實機評估量測模擬的預測力（SRCC、相關係數）；本專案的「傳統 vs RL」排名與失效邊界能否轉移到實機，需 T609 的配對設計。 |

### 4.3 由 AI 代理排程開發這個過程

| # | 本專案做法（出處） | 文獻中的對應 | 定位 | 說明與差異 |
|---|---|---|---|---|
| 12 | 排程代理跨多次 session 推進 ROADMAP（每次一項、全套測試通過才推送、PROGRESS 記錄），Phase 1–5 的 54 個已完成項目由此產生（[T404](../test-reports/2026-12-16_T404.md)） | [@jimenez2023swebench; @yang2024sweagent; @wang2024openhands; @xia2024agentless; @kwa2025measuring; @becker2025measuring] | 延伸 | 程式代理的評估多為單一 issue 級任務 [@jimenez2023swebench]；前沿模型的 50 % 時間視野約 50 分鐘 [@kwa2025measuring]。本專案是以 repo 內文件跨 session 保存狀態、持續數週的研究型系統開發，尺度不同；固定流程的設計與 Agentless 的「流程約束」[@xia2024agentless] 同方向。 |
| 13 | 數值溯源檢查：總報告 645 個數值記號全部出現在所引的 repo 檔案中（[T404](../test-reports/2026-12-16_T404.md)） | [@beel2025evaluating; @lu2024ai] | 延伸 | 獨立評估發現 AI Scientist 的部分論文含幻覺數值 [@beel2025evaluating]；本專案把「數字須來自實際執行」做成自動檢查並附負對照。 |
| 14 | 文獻逐筆權威來源查核（本項與 [T501](../test-reports/2026-12-18_T501.md)、[T502](../test-reports/2026-12-18_T502.md)） | [@walters2023fabrication] | 同類 | Walters & Wilder 發現 GPT-3.5／GPT-4 的引用分別有 55 %／18 % 為捏造；本專案的規則與查核器即針對此問題，BibTeX 只由權威紀錄產生。 |
| 15 | QA 執行審查「測試是否真的檢驗宣稱的性質」，並依報告指令重跑抽查（[T401](../test-reports/2026-12-11_T401.md)） | [@liu2023your; @schafer2024empirical; @chen2021evaluating; @siegel2024corebench; @starace2025paperbench] | 同類 | 測試不足會讓錯誤程式通過並造成排名錯誤 [@liu2023your]，覆蓋率不等於檢驗正確性質 [@schafer2024empirical]；以重跑已發表結果評估代理（CORE-Bench、PaperBench）與 QA 抽查是同一想法用於開發流程中的自我驗證。 |
| 16 | 研究方向由人（Dof）以 ROADMAP 設定，代理執行與報告 | [@lu2024ai; @boiko2023autonomous; @huang2023mlagentbench] | 同類（分工不同） | 自動化科研系統讓代理自行產生構想並執行；本專案的代理不決定研究問題。MLAgentBench 顯示代理在新題目的成功率可低至 0 %，P3 須區分「依既有流程執行」與「開創新方法」。 |

## 5. 對 Phase 7、課程與論文的啟示

1. **T601a／T601b 跨引擎驗證**：以「同一模型多引擎並排」[@erez2015simulation] 為框架；比較接觸模型時固定求解器或分開報告求解器差異 [@horak2019similarities]；
   先以本專案已知的解析值辨識接觸參數再比較（[T005](../test-reports/2026-11-03_T005.md) 夾持力轉折 1.226 N、[T109](../test-reports/2026-11-18_T109.md) 倒角滑入力比理論 1.857），流程參照 Acosta 等 [@acosta2022validating]；
   評估準則參照 Le Lidec 等 [@lelidec2024contact]；F003 的受控試驗是「引擎相依」最直接的探針；接觸結果對初始條件敏感，以分布比較 [@fazeli2017empirical]。
2. **T602 RL 預算縮放**：依 Colas 等 [@colas2018how] 估計區分預算點所需的種子數，報告區間估計與 IQM [@agarwal2021deep]；能力提高時注意「代理獎勵上升、任務指標下降」的相變 [@pan2022effects]；
   GPU 平行模擬會改變成本軸 [@makoviychuk2021isaac]，但接觸模型不同，不可直接把核·時換算成 GPU 時間。
3. **T604 延遲／頻寬 DR**：多重比較同時報告 Bonferroni（FWER）與 Benjamini–Hochberg（FDR）[@benjamini1995controlling]，並說明兩者的結論意義。
4. **T609 實機驗證協定**：以配對的模擬–實機評估量測預測力（SRCC 或相關係數）[@kadian2020sim2real; @li2024evaluating]，以動作捕捉為真值 [@collins2019quantifying]；摩擦參數範圍參考推動資料集的實測變異 [@yu2016more]。
5. **T709 統計單元**：Wilson vs Wald 的覆蓋率 [@brown2001interval]、McNemar 與 5×2cv [@dietterich1998approximate]、種子數與檢定力 [@colas2019hitchhiker]、IQM 與表現剖面 [@agarwal2021deep]、資料洩漏 [@kapoor2023leakage]，皆可用本專案報告 JSON 做練習。
6. **論文 P2**：須在限制段說明單一引擎與單一工作站（排名可能隨設定變動 [@dasari2022rb2]），並把 T601 的跨引擎結果與第 4.1 節的假象一併報告。
7. **論文 P3 定位（初步，正式缺口分析在 T504）**：可主張的貢獻候選為「長時程、多 session 的 AI 代理研究型系統開發的實證紀錄」——可信度機制（全套測試門檻、排程 QA、旗標保留舊行為、數值溯源、文獻查核）
   與它們抓到的缺陷（F001–F007 的來源與類型）。需避免的過度主張：單一專案、單一代理家族、方向由人設定；生產力不能用自評 [@becker2025measuring]；與基準任務的時間尺度差異 [@kwa2025measuring] 要以實際紀錄量化。

## 6. 剔除紀錄

<!-- auto:rejects -->
| 候選 | 識別碼 | 結果 | 原因 | 處置 |
|---|---|---|---|---|
<!-- /auto:rejects -->

本次 75 筆候選的 98 個識別碼全部符合，無剔除；送查核前排除的 9 筆與查核後移除的 1 筆見第 1 節。

## 附錄 A：可比較數據原句（arXiv 摘要逐字）

<!-- auto:evidence -->
- [@castro2023unconstrained]（arXiv:2110.10107v2 摘要）
  - 含摩擦接觸仍達二階精度：“Our time stepping scheme includes the midpoint rule, which we demonstrate achieves second order accuracy even with frictional contact”
- [@makoviychuk2021isaac]（arXiv:2108.10470v2 摘要）
  - 比 CPU 模擬＋GPU 網路快 2–3 個數量級：“This leads to blazing fast training times for complex robotics tasks on a single GPU with 2-3 orders of magnitude improvements compared to conventional RL training that uses a CPU based simulator and GPU for neural networks”
- [@lelidec2024contact]（arXiv:2304.06372v3 摘要）
  - 常用近似會嚴重擴大 reality gap：“Our results demonstrate that some approximations or algorithms commonly used in robotics can severely widen the reality gap and impact target applications”
- [@parmar2021fundamental]（arXiv:2103.15406v1 摘要）
  - 僅剛性就大幅劣化訓練、泛化與資料效率：“Even for a simple system, we find that stiffness alone dramatically degrades training processes, generalization, and data-efficiency”
- [@korber2021comparing]（arXiv:2103.04616v1 摘要）
  - 單核效能最關鍵：“We show that the chosen simulation environments benefit the most from single core performance”
- [@audonnet2022systematic]（arXiv:2204.06433v1 摘要）
  - 無整體最佳；Ignition、Webots 較穩定，PyBullet、CoppeliaSim 資源用量較低：“We find that there is no best simulation software overall, but two simulation packages (Ignition and Webots) have higher stability than other while, in terms of resources usage, PyBullet and Coppeliasim consume less than their competitors”
- [@kaup2024review]（arXiv:2407.08590v2 摘要）
  - MuJoCo 因效能與彈性領先，但有易用性挑戰：“Key findings indicate MuJoCo as the leading framework due to its performance and flexibility, despite usability challenges”
- [@acosta2022validating]（arXiv:2110.00541v3 摘要）
  - 方塊拋擲：非彈性衝擊可重現、彈性衝擊不行：“For the simple example of a cube tossed onto a table, simulators capture inelastic impacts well while failing to capture elastic impacts”
- [@kolbert2017experimental]（arXiv:1702.07252v2 摘要）
  - 數千次受控試驗、250 Hz 量測運動與接觸力：“The evaluation is done through thousands of controlled experiments designed to capture the motion of object and gripper, and all contact forces and torques at 250Hz”
  - 多個硬接觸的力解不唯一是主要限制之一：“We attribute the major limitations to 1) the non-uniqueness of force resolution inherent to grasps with multiple hard contacts of complex geometries”
- [@yu2016more]（arXiv:1604.04038v2 摘要）
  - 推動條件 6 個維度：“We vary the push interaction in 6 dimensions: surface material, shape of the pushed object, contact position, pushing direction, pushing speed, and pushing acceleration”
- [@collins2019quantifying]（arXiv:1811.01484v2 摘要）
  - 各模擬器有顯著差異之處：“We show the relative strengths and weaknesses of numerous contemporary simulators, highlighting areas of significant discrepancy”
- [@kadian2020sim2real]（arXiv:1912.06321v2 摘要）
  - 挑戰設定的成功率 SRCC 0.18：“We find that SRCC for Habitat as used for the CVPR19 challenge is low (0.18 for the success metric)”
  - 代理利用碰撞動力學沿牆滑行：“This gap is largely due to AI agents learning to exploit simulator imperfections, abusing collision dynamics to 'slide' along walls”
  - 調整模擬參數後 SRCC 0.18 → 0.844：“improving $SRCC_{Succ}$ from 0.18 to 0.844”
- [@li2024evaluating]（arXiv:2405.05941v1 摘要）
  - 配對評估：模擬與實機的策略表現強相關：“Through paired sim-and-real evaluations of manipulation policies, we demonstrate strong correlation between policy performance in SIMPLER environments and in the real world”
- [@lehman2020surprising]（arXiv:1803.03453v4 摘要）
  - 演化出的個體暴露程式中未察覺的錯誤：“many researchers in the field of digital evolution have observed their evolving algorithms and organisms subverting their intentions, exposing unrecognized bugs in their code”
- [@amodei2016concrete]（arXiv:1606.06565v2 摘要）
  - 5 個事故風險研究問題：“We present a list of five practical research problems related to accident risk”
- [@skalse2022defining]（arXiv:2209.13085v2 摘要）
  - 所有隨機策略下，只有常數獎勵才不可駭：“for the set of all stochastic policies, two reward functions can only be unhackable if one of them is constant”
- [@pan2022effects]（arXiv:2201.03544v2 摘要）
  - 能力越強越會利用獎勵設定錯誤：“More capable agents often exploit reward misspecifications, achieving higher proxy reward and lower true reward than less capable agents”
- [@henderson2018deep]（arXiv:1709.06560v3 摘要）
  - 環境非決定性加上方法變異使結果難以解讀：“non-determinism in standard benchmark environments, combined with variance intrinsic to the methods, can make reported results tough to interpret”
- [@colas2018how]（arXiv:1806.08295v2 摘要）
  - 說明種子數與統計錯誤機率的關係：“we explain how the number of random seeds relates to the probabilities of statistical errors”
- [@colas2019hitchhiker]（arXiv:1904.06979v2 摘要）
  - 以種子數與效應量比較各檢定的偽陽性率與檢定力：“we review the relevant statistical tests and compare them empirically in terms of false positive rate and statistical power as a function of the sample size (number of seeds) and effect size”
- [@agarwal2021deep]（arXiv:2108.13264v4 摘要）
  - 只看點估計與完整統計分析的結論明顯不同：“we find substantial discrepancies between conclusions drawn from point estimates alone versus a more thorough statistical analysis”
- [@nagarajan2018deterministic]（arXiv:1809.05676v5 摘要）
  - 單一非決定性來源即可顯著影響表現：“We find that individual sources of nondeterminism can substantially impact the performance of agent”
- [@pineau2021improving]（arXiv:2003.12206v4 摘要）
  - 三個組成：程式碼繳交、重現挑戰、檢核表：“The program contained three components: a code submission policy, a community-wide reproducibility challenge, and the inclusion of the Machine Learning Reproducibility checklist as part of the paper submission process”
- [@bouthillier2021accounting]（arXiv:2103.03098v1 摘要）
  - 納入更多變異來源可以少 51 倍算力逼近理想估計：“adding more sources of variation to an imperfect estimator approaches better the ideal estimator at a 51 times reduction in compute cost”
- [@dasari2022rb2]（arXiv:2203.08098v2 摘要）
  - 開環行為複製等簡單基準勝過較複雜模型：“extremely simple baselines like open-loop behavior cloning, outperform more complicated models (e.g. closed loop, RNN, Offline-RL, etc.) that are preferred by the field”
- [@chen2021evaluating]（arXiv:2107.03374v2 摘要）
  - HumanEval：Codex 28.8 %、GPT-3 0 %：“our model solves 28.8% of the problems, while GPT-3 solves 0% and GPT-J solves 11.4%”
  - 每題取樣 100 次可解 70.2 %：“we solve 70.2% of our problems with 100 samples per problem”
- [@jimenez2023swebench]（arXiv:2310.06770v3 摘要）
  - 12 個專案、2,294 題：“an evaluation framework consisting of $2,294$ software engineering problems drawn from real GitHub issues and corresponding pull requests across $12$ popular Python repositories”
  - 最佳模型只解 1.96 %：“The best-performing model, Claude 2, is able to solve a mere $1.96$% of the issues”
- [@yang2024sweagent]（arXiv:2405.15793v3 摘要）
  - SWE-bench pass@1 12.5 %、HumanEvalFix 87.7 %：“achieving state-of-the-art performance on both with a pass@1 rate of 12.5% and 87.7%, respectively”
- [@wang2024openhands]（arXiv:2407.16741v3 摘要）
  - 在 15 個具挑戰性的任務上評估代理：“we perform an evaluation of agents over 15 challenging tasks”
- [@xia2024agentless]（arXiv:2407.01489v2 摘要）
  - SWE-bench Lite 32.00 %（96 個修正）、每題 0.70 美元：“achieve both the highest performance (32.00%, 96 correct fixes) and low cost ($0.70)”
- [@liu2023your]（arXiv:2305.01210v3 摘要）
  - pass@k 下降最多 19.3–28.9 %：“reducing the pass@k by up-to 19.3-28.9%”
  - 測試不足會造成排名錯誤：“We also surprisingly found that test insufficiency can lead to mis-ranking”
- [@peng2023impact]（arXiv:2302.06590v1 摘要）
  - 實驗組完成任務快 55.8 %：“The treatment group, with access to the AI pair programmer, completed the task 55.8% faster than the control group”
- [@becker2025measuring]（arXiv:2507.09089v2 摘要）
  - 16 位開發者、246 個任務：“16 developers with moderate AI experience complete 246 tasks in mature projects”
  - 允許 AI 反而慢 19 %：“we find that allowing AI actually increases completion time by 19%”
  - 開發者事後自評快 20 %：“developers estimate that allowing AI reduced completion time by 20%”
- [@kwa2025measuring]（arXiv:2503.14499v4 摘要）
  - 前沿模型 50 % 時間視野約 50 分鐘：“current frontier AI models such as Claude 3.7 Sonnet have a 50% time horizon of around 50 minutes”
  - 自 2019 年約每 7 個月倍增：“frontier AI time horizon has been doubling approximately every seven months since 2019”
- [@pearce2022asleep]（arXiv:2108.09293v3 摘要）
  - 89 個情境、1,689 個程式，約 40 % 有漏洞：“In total, we produce 89 different scenarios for Copilot to complete, producing 1,689 programs. Of these, we found approximately 40% to be vulnerable”
- [@hou2024large]（arXiv:2308.10620v6 摘要）
  - 2017–2024 年 395 篇研究：“We select and analyze 395 research papers from January 2017 to January 2024”
- [@lu2024ai]（arXiv:2408.06292v3 摘要）
  - 每篇論文成本低於 15 美元：“Each idea is implemented and developed into a full paper at a cost of less than $15 per paper”
- [@beel2025evaluating]（arXiv:2502.14297v3 摘要）
  - 42 % 實驗因程式錯誤失敗：“42% of experiments failed due to coding errors, while others produced flawed or misleading results”
  - 部分論文含幻覺數值：“Some papers contained hallucinated numerical results”
- [@huang2023mlagentbench]（arXiv:2310.03302v2 摘要）
  - 最佳代理平均成功率 37.5 %：“It can build compelling ML models over many tasks in MLAgentBench with 37.5% average success rate”
  - 舊資料集 100 % 到新 Kaggle 題目 0 %：“they span from 100% on well-established older datasets to as low as 0% on recent Kaggle challenges”
- [@starace2025paperbench]（arXiv:2504.01848v3 摘要）
  - 8,316 個可評分子任務：“In total, PaperBench contains 8,316 individually gradable tasks”
  - 最佳代理平均重現分數 21.0 %：“achieves an average replication score of 21.0%”
- [@siegel2024corebench]（arXiv:2409.11363v2 摘要）
  - 90 篇論文、270 個任務：“a benchmark consisting of 270 tasks based on 90 scientific papers”
  - 最難級別最佳代理 21 %：“The best agent achieved an accuracy of 21% on the hardest task”
- [@ma2023eureka]（arXiv:2310.12931v2 摘要）
  - 83 % 的任務勝過專家獎勵、平均提升 52 %：“Eureka outperforms human experts on 83% of the tasks, leading to an average normalized improvement of 52%”
- [@wang2023gensim]（arXiv:2310.01361v2 摘要）
  - 實機長時程任務勝過基準 25 %：“outperform baselines by 25%”
- [@liang2023code]（arXiv:2209.07753v4 摘要）
  - 階層式程式生成在 HumanEval 解 39.8 %：“improves state-of-the-art to solve 39.8% of problems on the HumanEval”
- [@schafer2024empirical]（arXiv:2302.06527v4 摘要）
  - 敘述覆蓋中位數 70.2 %、分支 52.8 %：“The generated tests achieve a median statement coverage of 70.2% and branch coverage of 52.8%”
<!-- /auto:evidence -->

## 附錄 B：非 arXiv 摘要的內容依據（未入庫）

<!-- auto:basis -->
- [@todorov2012mujoco]：OpenAlex 摘要（未入庫）
- [@todorov2014convex]：OpenAlex 摘要（未入庫）
- [@stewart1996implicit]：OpenAlex 摘要（未入庫）
- [@anitescu1997formulating]：WebSearch：Springer 出版頁摘要首句與引用此文的後續文獻描述（未入庫）；開放書目庫皆無摘要
- [@baumgarte1972stabilization]：原摘要未取得（開放書目庫皆無，出版社頁對自動請求不可讀）；依 WebSearch 取得的二手描述撰寫，只寫方法要旨
- [@cline2003post]：OpenAlex 摘要（未入庫）
- [@anitescu2004constraint]：OpenAlex 摘要（未入庫）
- [@bender2014interactive]：OpenAlex 摘要（未入庫）
- [@hwangbo2018per]：OpenAlex 摘要（未入庫）
- [@liu2021role]：OpenAlex 摘要（未入庫）
- [@erez2015simulation]：OpenAlex 摘要（未入庫）
- [@horak2019similarities]：OpenAlex 摘要（未入庫）
- [@collins2021review]：OpenAlex 摘要（未入庫）
- [@fazeli2017empirical]：OpenAlex 摘要（未入庫）
- [@choi2021use]：OpenAlex 摘要（未入庫）
- [@afzal2021simulation]：OpenAlex 摘要（未入庫）
- [@gundersen2018state]：OpenAlex 摘要（未入庫）
- [@wilson1927probable]：書目庫只有書目資料、無摘要；依 Brown 等 2001 的摘要與 `sixaxis/stats.py` 實作的公式撰寫
- [@brown2001interval]：OpenAlex 摘要（未入庫）
- [@mcnemar1947note]：OpenAlex 摘要（未入庫；兩句）
- [@dietterich1998approximate]：OpenAlex 摘要（未入庫）
- [@demsar2006statistical]：OpenAlex 摘要（未入庫）
- [@benjamini1995controlling]：OpenAlex 摘要（未入庫）
- [@kapoor2023leakage]：OpenAlex 摘要（未入庫）
- [@boiko2023autonomous]：OpenAlex 摘要（未入庫）
- [@walters2023fabrication]：OpenAlex 摘要（未入庫）
<!-- /auto:basis -->
