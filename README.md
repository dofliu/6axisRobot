# 6axisRobot — 具物理與數學模型基礎的六軸機械手臂模擬系統

UR5 類六軸手臂的模擬平台：自寫運動學與動力學（DH、封閉解 IK、Jacobian、遞迴牛頓–尤拉）、PyBullet 物理與碰撞、
工廠常見製程（搬運、取放、碼垛、輸送帶追蹤、銲接、噴塗、鎖螺絲、拋光、軸孔插入、避障、分類揀選、機台上下料），
強化學習（Gymnasium＋Stable-Baselines3：reach／pick／place／隨機姿態＋domain randomization／有障礙），
以及主動判斷層（行為樹、失敗偵測、恢復、高階指令、30 分鐘班次、人機協作 SSM 安全）。
專案由排程 Routine 逐項開發，進度見 [docs/ROADMAP.md](docs/ROADMAP.md)、[docs/PROGRESS.md](docs/PROGRESS.md)，
每項的量化測試報告與動畫見 [docs/test-reports/INDEX.md](docs/test-reports/INDEX.md)。

**文件網站**（T402）：<https://dofliu.github.io/6axisRobot/>——各任務一句話摘要、關鍵指標（皆附報告原文出處）、動畫與報告連結。
原始檔 [docs/index.html](docs/index.html) 由 `PYTHONPATH=. python3 scripts/t402_site.py` 依 ROADMAP、報告索引與
[docs/site/catalog.json](docs/site/catalog.json) 產生；GitHub Pages 設定為 main 分支 `/docs` 目錄（`docs/.nojekyll` 原樣提供）。
完成新任務後在 catalog.json 加條目並重新產生（`tests/test_docsite.py` 會檢查）。

**技術總報告**（T404）：[docs/FINAL_REPORT.md](docs/FINAL_REPORT.md)——全專案的模型、方法、量化結果（含傳統 vs RL 綜合比較）、限制、圖表索引與參考文獻；報告中的數字由 `sixaxis/finalreport.py` 檢查可溯源到各測試報告（`PYTHONPATH=. python3 scripts/t404_final.py --check`）。

**使用手冊**（T403）：[docs/MANUAL.md](docs/MANUAL.md)——從安裝、下達 JSON 指令、跑製程任務、高階指令與主動判斷、
訓練／評估 RL 到讀報告的完整教學，附 3 個可直接執行的範例：

```bash
PYTHONPATH=. python3 examples/ex1_json_commands.py      # JSON/DSL 指令程式 → dry-run → 物理取放與量測（約 4 s）
PYTHONPATH=. python3 examples/ex2_high_level_order.py   # 「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」（約 50 s）
PYTHONPATH=. python3 examples/ex3_rl_train_eval.py      # 已訓練 RL 取放模型 vs 腳本基準（約 1 分鐘）
```

## 安裝

需要 Python 3.11+。pybullet 3.2.7 沒有現成 wheel，需自行編譯；系統 `pip` 可能對應其他 Python，請一律用 `python3 -m pip`。

```bash
python3 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU 版 torch
python3 -m pip install -r requirements.txt
python3 -m pip install "setuptools<70" wheel
python3 -m pip install --no-build-isolation pybullet==3.2.7
```

直接執行 `scripts/` 下的腳本需 `PYTHONPATH=.`（部分分析腳本需 `PYTHONPATH=.:scripts`，見各報告的「可重現指令」）。
改了手臂參數或外觀後要重新產生 URDF：`python3 -m sixaxis.urdf`。

## 測試（T401 分層）

每個測試恰屬一層（互斥）。分層規則、自動標記與自我檢查在 [tests/conftest.py](tests/conftest.py)，
量測與分界依據見 [docs/test-reports/2026-12-11_T401.md](docs/test-reports/2026-12-11_T401.md)。

<!-- T401:tiers -->
| 層 | 內容 | 項數 | 參考牆鐘 | 指令 |
|---|---|---|---|---|
| `fast` | 單元測試與短模擬（未標記者自動歸入） | 514 | 3.6 分（215 s） | `python3 -m pytest -m fast` |
| `slow` | 參考執行中單項 ≥ 3 s 的整合/班次/迴歸重播/訓練煙霧測試 | 92 | 20.2 分（1215 s） | `python3 -m pytest -m slow` |
| `model` | 已訓練模型（`models/*.zip`）門檻與同種子回歸 | 59 | 3.3 分（197 s） | `python3 -m pytest -m model` |
<!-- /T401:tiers -->

```bash
python3 -m pytest -m fast            # 日常開發：< 5 分鐘
python3 -m pytest -m slow            # 長時間整合與迴歸
python3 -m pytest -m model           # 已訓練模型門檻回歸（需要 models/ 下的模型檔）
python3 -m pytest -m "not model"     # 沒有模型檔的 checkout（fast＋slow）
python3 -m pytest                    # 全部（推送前必跑；ruff check . 也須通過）
```

RL 報告（T205／T207a／T302b）的逐回合重現需用 requirements.txt 的 numpy 2.4.6；容器預裝的 2.5.3 下有 13/400 回合成敗翻轉，
model 層對這兩個版本都以快照逐回合精確比對（見 T401 報告 §5.3）。

參考牆鐘為 4 核容器、單行程（numpy 2.5.3）。執行結束時終端會列出「T401 測試分層」摘要（各層項數、時間），
fast 層若有單項 ≥ 5 s 會提示改標 `@pytest.mark.slow`。

撰寫新測試：預設進 fast 層；量到很慢就加 `@pytest.mark.slow`；讀取 `models/*.zip` 的測試必須加 `@pytest.mark.model`
（否則 teardown 報錯）。新增後可用 `PYTHONPATH=. python3 scripts/t401_tiers.py --propose <junit.xml>` 對照實測耗時檢查分層。

注意：報告腳本與 pytest 不可同時執行的情形見 [CLAUDE.md](CLAUDE.md)（部分模組會重寫 `robots/*.urdf`）。

## 目錄

| 路徑 | 內容 |
|---|---|
| `sixaxis/` | 模型、控制、場景、製程、RL 環境與訓練、任務層（各模組說明見 CLAUDE.md「程式結構」） |
| `robots/` | 由 `sixaxis.urdf` 產生的 URDF 與網格 |
| `models/` | 已訓練 SB3 模型（`*_best.zip`）、訓練紀錄 `*_log.json`、各任務最終模型與門檻 `T20x_best.txt` |
| `scripts/` | 各任務的評估、報告與動畫產生腳本 |
| `examples/` | 使用手冊的 3 個範例腳本與指令程式（`programs/`） |
| `tests/` | pytest（分層見上） |
| `docs/` | ROADMAP、PROGRESS、測試報告 `test-reports/`、驗證紀錄 `qa/`、動畫與圖 `media/`、文件網站 `index.html`＋`site/`（摘要目錄與縮圖） |
| `data/` | 評估結果 JSON 與語料 |
