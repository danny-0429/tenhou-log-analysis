# -*- coding: utf-8 -*-
"""某張『條件牌』 -> 立直時聽牌 的同色/異色機率表。

用法:  python build_tables.py [decl|first|last_tedashi] [waits|machi] [--group]
    decl  = 立直宣言牌        first = 該局第一張捨牌（第一打）
    last_tedashi = 宣言牌之前的最後一張手切（摸切不算）
    waits = 全部聽牌（預設）  machi = 只算實際和了牌
    --group 把列合併成 1/9、2/8、3-7、字 四組（第一打的中張樣本很少時用）

表中的數字是「聽牌集合包含這張牌」的機率，一手可聽多張，
所以 waits 模式下每列不會加總成 100%（machi 模式則會）。

異色欄位是「某一個特定的其他花色」的機率（多個異色取平均），
這樣才能和同色欄位做蘋果對蘋果的比較。
"""
import csv
import sys
from pathlib import Path

COLS = [str(i) for i in range(1, 10)] + ["字"]
GROUPS = ["1/9", "2/8", "3-7", "字"]
KEY_LABEL = {"decl": "立直宣言牌", "first": "第一打",
             "last_tedashi": "宣言前最後手切"}


def load():
    with open("riichi_events.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def row_of(t34):
    return "字" if t34 >= 27 else str(t34 % 9 + 1)


def group_of(t34):
    if t34 >= 27:
        return "字"
    num = t34 % 9 + 1
    if num in (1, 9):
        return "1/9"
    if num in (2, 8):
        return "2/8"
    return "3-7"


def tally(data, key="decl", target="waits", row_fn=row_of, rows=COLS):
    """回傳 same/diff 兩張 [hits, opportunities] 表，外加 n 與聽牌數。"""
    same = {r: {c: [0, 0] for c in COLS} for r in rows}
    diff = {r: {c: [0, 0] for c in COLS} for r in rows}
    n = {r: 0 for r in rows}
    nwait = {r: 0 for r in rows}

    for rec in data:
        cond = int(rec[key])
        if cond < 0:
            continue
        wl = [int(x) for x in rec["waits"].split()]
        if target == "machi":
            if rec["won"] != "1":
                continue
            wl = [int(rec["machi"])]
        wset = set(wl)
        row = row_fn(cond)
        n[row] += 1
        nwait[row] += len(wl)

        if cond >= 27:                                   # 條件牌是字牌
            same[row]["字"][1] += 1
            same[row]["字"][0] += any(t >= 27 for t in wset)
            for s in range(3):                           # 三個數字花色都算異色
                for k in range(9):
                    diff[row][str(k + 1)][1] += 1
                    diff[row][str(k + 1)][0] += (s * 9 + k) in wset
            continue

        suit = cond // 9
        for k in range(9):                               # 同色 1-9
            same[row][str(k + 1)][1] += 1
            same[row][str(k + 1)][0] += (suit * 9 + k) in wset
        for s in range(3):                               # 異色 1-9
            if s == suit:
                continue
            for k in range(9):
                diff[row][str(k + 1)][1] += 1
                diff[row][str(k + 1)][0] += (s * 9 + k) in wset
        diff[row]["字"][1] += 1                          # 字牌一律算異色
        diff[row]["字"][0] += any(t >= 27 for t in wset)
    return same, diff, n, nwait


def pct(cell):
    hits, opp = cell
    return "%.1f" % (100.0 * hits / opp) if opp else "—"


def render(title, table, n, nwait, note, label, rows):
    lines = ["", "### " + title, "", note, "",
             "| %s | n | " % label + " | ".join(COLS) + " | 平均聽牌種類 |",
             "|---|---|" + "---|" * len(COLS) + "---|"]
    for r in rows:
        cells = [pct(table[r][c]) for c in COLS]
        avg = "%.2f" % (nwait[r] / n[r]) if n[r] else "—"
        lines.append("| **%s** | %d | %s | %s |" % (r, n[r], " | ".join(cells),
                                                   avg))
    return "\n".join(lines)


def summary(data, key, row_fn, rows):
    """同色任一張 vs 某一異色任一張。"""
    agg = {r: [0, 0, 0, 0] for r in rows}
    for rec in data:
        cond = int(rec[key])
        if cond < 0:
            continue
        wset = {int(x) for x in rec["waits"].split()}
        r = row_fn(cond)
        if cond >= 27:
            agg[r][0] += any(t >= 27 for t in wset)
            agg[r][1] += 1
            for s in range(3):
                agg[r][2] += any(s * 9 + k in wset for k in range(9))
                agg[r][3] += 1
        else:
            suit = cond // 9
            agg[r][0] += any(suit * 9 + k in wset for k in range(9))
            agg[r][1] += 1
            for s in range(3):
                if s == suit:
                    continue
                agg[r][2] += any(s * 9 + k in wset for k in range(9))
                agg[r][3] += 1
    out = ["", "### 摘要：同色 vs 異色", "",
           "| %s | n | 聽同色任一張 | 聽某一異色任一張 | 倍率 |" % KEY_LABEL[key],
           "|---|---|---|---|---|"]
    for r in rows:
        a, b, c, d = agg[r]
        if not b or not d:
            continue
        s_p, d_p = 100.0 * a / b, 100.0 * c / d
        out.append("| **%s** | %d | %.1f%% | %.1f%% | %.2f× |"
                   % (r, b, s_p, d_p, s_p / d_p))
    return "\n".join(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    grouped = "--group" in sys.argv
    key = args[0] if args else "decl"
    target = args[1] if len(args) > 1 else "waits"
    label = KEY_LABEL[key]
    row_fn, rows = (group_of, GROUPS) if grouped else (row_of, COLS)
    stem = key + ("_group" if grouped else "") + ("_machi" if target ==
                                                  "machi" else "")

    data = load()
    same, diff, n, nwait = tally(data, key, target, row_fn, rows)
    total = sum(n.values())
    unit = "實際和了牌" if target == "machi" else "聽牌"

    out = ["# %s → 立直%s 機率表" % (label, unit), "",
           "樣本：1,696 場天鳳四人戰中的 **%d** 個立直（四家全算）。" % total,
           "數字為「%s集合包含該牌」的機率，單位 %%。平均 %.2f 種牌。"
           % (unit, sum(nwait.values()) / total)]
    out.append(render("表一：同色（與%s相同花色）" % label, same, n, nwait,
                      "%s是數字牌時，欄位為**同一花色**的 1-9；"
                      "%s是字牌時，「字」欄為**聽任一字牌**的機率。"
                      % (label, label), label, rows))
    out.append(render("表二：異色（與%s不同花色）" % label, diff, n, nwait,
                      "欄位為**某一個特定異色**的 1-9（多個異色取平均），"
                      "可與表一直接比較；「字」欄為**聽任一字牌**的機率。",
                      label, rows))
    if target == "waits":
        out.append(summary(data, key, row_fn, rows))

    text = "\n".join(out)
    Path("%s_tables.md" % stem).write_text(text, encoding="utf-8")
    print(text)
    for name, tab in (("same", same), ("diff", diff)):
        with open("%s_%s_suit.csv" % (stem, name), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow([label, "n"] + COLS)
            for r in rows:
                w.writerow([r, n[r]] + [pct(tab[r][c]) for c in COLS])


if __name__ == "__main__":
    main()
