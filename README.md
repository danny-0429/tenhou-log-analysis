# Tenhou Log Analysis — 天鳳牌譜統計與牌譜檢討台

從 1,696 場天鳳半莊（17,890 局、約 85 萬次切牌）重建每一巡的牌局狀態，統計出放銃率、押し引き、立直判斷等表格，並做成一個**在瀏覽器裡就能跑的牌譜檢討工具**。

- **牌譜檢討台**（`trainer.html`，[線上試用](https://danny-0429.github.io/tenhou-log-analysis/trainer.html)）：丟入 .mjlog 牌譜，重建每一巡的完整狀態，只列出被標記的決策並依代價排序。牌譜只在瀏覽器裡解析，不會上傳。
- **攻防手帳**（`defence_guide.html`，[線上閱讀](https://danny-0429.github.io/tenhou-log-analysis/defence_guide.html)）：把統計結果整理成一份可以直接查表的防守指南。

> 牌譜資料不包含在 repo 裡（來源是天鳳公開牌譜）。統計對象是一位鳳凰卓玩家的對局，文中以「樣本玩家」稱呼。

## 技術重點

**1. 從零寫的牌譜解析與牌理引擎（`mahjong_core.py`，只用標準庫）**
- 逐一解析 mjlog XML 事件，重建四家手牌、副露、捨牌
- 解碼副露的位元欄位（吃 / 碰 / 加槓 / 暗槓 / 明槓）
- 聽牌判定與向聽數：一般型、七對子、國士無雙

**2. 自己抓出來的 bug，以及之後的驗證紀律**
副露解碼裡，碰和槓兩個分支的編碼不同：碰在 `//3` 之後已經是 tile34，槓卻是 tile136、還要再 `//4`。一開始誤把槓的規則套到碰，導致約 93% 的碰被解成錯的牌，非門前玩家的手牌重建也跟著出錯。修正後補了一系列獨立驗證：

| 驗證 | 做法 |
|---|---|
| `verify_meld.py` | 對語料中每一次副露檢查：被拿走的牌是否真的在手上 |
| `verify_shanten.py` | 向聽數 = 0 必須等於 `waits()` 非空；立直家宣言時必須是 0 向聽 |
| `verify_js_engine.py` | 產生 563 組測試向量，確認瀏覽器裡的 JS 引擎和 Python 版本結果一致 |
| `verify_audit.py` | 同一批牌譜分別用 Python 與 JS 跑檢討，逐座位比對每一個計數 |

**3. 統計上的陷阱都寫在表裡**
例如段位與桌別幾乎完全共線（四〜六段只出現在非鳳凰桌，七段以上只出現在鳳凰桌），所以「段位曲線」其實是「段位 × 對手強度」曲線；乾淨的技術梯度只能在鳳凰桌內部的七〜十段比較。主要的表都附上樣本數與信賴區間。

## 專案結構

| 前綴 | 用途 |
|---|---|
| `extract_*.py` | 掃過全部牌譜，每個決策點輸出一列（CSV） |
| `build_*.py` | 讀 CSV，產出對應的 `*_tables.md` 統計表 |
| `verify_*.py` | 對核心函式與 JS 移植做獨立驗證 |
| `*_tables.md` | 已產出的統計結果（例如 `pushfold_tables.md`、`riichi_choice_tables.md`） |
| `fetch_mjlog.py` | 把天鳳牌譜網址轉成可下載的 .mjlog 檔 |

## 使用

```bash
pip install -r requirements.txt

# 不需要牌譜就能跑的單元測試（含 563 組 JS 對照向量）
python -m unittest discover tests

# 下載自己的牌譜，再丟進 trainer.html
python fetch_mjlog.py "https://tenhou.net/0/?log=<牌譜ID>&tw=<座位>"
```

統計腳本需要把 .mjlog 放在 `mjlog_pf4-20_n24/` 後，依 `extract_*` → `build_*` 的順序執行。
