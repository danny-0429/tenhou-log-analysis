# -*- coding: utf-8 -*-
"""好型率：早外、宣言牌、第一打這三個訊號，各自能不能預測對手是好型還是愚形？

好型定義（依待ち牌種類數與「自家扣除後張數」= sum(4 - 自己手上該牌張數)）：
    種類 >= 3                      -> 好型（多面張）
    種類 == 2 且 張數 >= 6         -> 好型（兩面 8 張、延べ單騎 6 張）
    其餘                           -> 愚形（雙碰 4、嵌張/邊張 4、單騎 3）
另附「嚴格定義」= 張數 >= 7（把延べ單騎也歸為愚形）做敏感度檢查。

檢定：
    各分類 vs 其餘的兩比例 z 檢定，另加整張表的卡方獨立性檢定。
    每張表都以「一手一個觀測」為單位，所以獨立性成立。
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats as st

from build_tables import load

ROWS9 = [str(i) for i in range(1, 10)] + ["字"]
GROUPS = ["1/9", "2/8", "3-7", "字"]


def good(rec, strict=False):
    k = len(rec["waits"].split())
    wn = int(rec["wait_n_self"])
    if k >= 3:
        return True
    return k == 2 and wn >= (7 if strict else 6)


def row_of(t):
    return "字" if t >= 27 else str(t % 9 + 1)


def group_of(t):
    if t >= 27:
        return "字"
    n = t % 9 + 1
    return "1/9" if n in (1, 9) else ("2/8" if n in (2, 8) else "3-7")


def ztest(a, na, b, nb):
    """兩比例 z 檢定，回傳 (z, p)。"""
    if not na or not nb:
        return float("nan"), float("nan")
    p = (a + b) / (na + nb)
    se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    if se == 0:
        return float("nan"), float("nan")
    z = (a / na - b / nb) / se
    return z, 2 * (1 - st.norm.cdf(abs(z)))


def table(title, note, buckets, order, alpha_n):
    """buckets: name -> [good, total, good_strict]"""
    tot_g = sum(v[0] for v in buckets.values())
    tot_n = sum(v[1] for v in buckets.values())
    out = ["", "### " + title, "", note, "",
           "| 分類 | n | 好型率 | 對全體差 | z | p | 顯著 | 嚴格定義 |",
           "|---|---|---|---|---|---|---|---|"]
    obs = []
    for k in order:
        g, n, gs = buckets.get(k, [0, 0, 0])
        if not n:
            continue
        obs.append([g, n - g])
        z, p = ztest(g, n, tot_g - g, tot_n - n)
        mark = "**是**" if p < 0.05 / alpha_n else ("(是)" if p < 0.05 else "否")
        out.append("| **%s** | %d | %.1f%% | %+.1f pp | %+.2f | %s | %s | "
                   "%.1f%% |"
                   % (k, n, 100 * g / n, 100 * (g / n - tot_g / tot_n), z,
                      "%.1g" % p if p >= 1e-4 else "<1e-4", mark,
                      100 * gs / n))
    chi2, pchi, dof, _ = st.chi2_contingency(np.array(obs))
    v = np.sqrt(chi2 / (tot_n * (len(obs) - 1))) if len(obs) > 1 else 0
    out += ["", "全體好型率 %.1f%%（n=%d）。卡方獨立性檢定：chi2=%.1f, df=%d, "
            "p=%s, Cramer's V=%.3f。"
            % (100 * tot_g / tot_n, tot_n, chi2, dof,
               "%.2g" % pchi if pchi >= 1e-4 else "<1e-4", v)]
    return chr(10).join(out)


def by_tile(data, field, keyfn, order):
    b = {k: [0, 0, 0] for k in order}
    for rec in data:
        t = int(rec[field])
        if t < 0:
            continue
        k = keyfn(t)
        b[k][0] += good(rec)
        b[k][1] += 1
        b[k][2] += good(rec, strict=True)
    return b


def early_discards(data, turn, keyfn, order):
    """第 turn 巡（該玩家自己的第幾張捨牌）切的牌 -> 好型率。一手一觀測。"""
    b = {k: [0, 0, 0] for k in order}
    for rec in data:
        seq = rec["disc_seq"].split()
        L = len(seq)
        j = L - turn + 1                    # disc_seq 是最近的在前
        if j < 1 or j > L:
            continue
        t = int(seq[j - 1].split(":")[0])
        k = keyfn(t)
        b[k][0] += good(rec)
        b[k][1] += 1
        b[k][2] += good(rec, strict=True)
    return b


def sides(num):
    if num == 4:
        return []
    return list(range(0, num)) if num < 4 else list(range(num + 1, 9))


def outside_hit(data, max_turn=6):
    """把立直分成「聽牌落在早巡捨牌的外側」與否，比較好型率。"""
    b = {"外側被聽中": [0, 0, 0], "外側沒被聽中": [0, 0, 0]}
    for rec in data:
        seq = rec["disc_seq"].split()
        L = len(seq)
        region = set()
        for j in range(1, L + 1):
            if L - j + 1 > max_turn:
                continue
            t = int(seq[j - 1].split(":")[0])
            if t >= 27:
                continue
            suit, num = t // 9, t % 9
            region.update(suit * 9 + m for m in sides(num))
        if not region:
            continue
        wset = {int(x) for x in rec["waits"].split()}
        k = "外側被聽中" if wset & region else "外側沒被聽中"
        b[k][0] += good(rec)
        b[k][1] += 1
        b[k][2] += good(rec, strict=True)
    return b


def mid_decay(data, tmax=12):
    """第 t 巡切中張(3-7) 的手，好型率比其餘低多少？這是好型訊號的衰減曲線。"""
    out = ["", "### 五、好型訊號的衰減：第 t 巡切中張 vs 切其他",
           "", "每一列各自獨立（一手在該巡只有一張捨牌），但列與列之間"
           "共用同一批手，所以不要把 12 個 p 值當成獨立檢定。", "",
           "| 第 t 巡 | n(切中張) | 好型率 | n(其餘) | 好型率 | 差 | z | p | "
           "顯著 |", "|---|---|---|---|---|---|---|---|---|"]
    for t in range(1, tmax + 1):
        mg = mn = og = on = 0
        for rec in data:
            seq = rec["disc_seq"].split()
            L = len(seq)
            j = L - t + 1
            if j < 1 or j > L:
                continue
            tile = int(seq[j - 1].split(":")[0])
            g = good(rec)
            if tile < 27 and 2 <= tile % 9 <= 6:
                mg += g
                mn += 1
            else:
                og += g
                on += 1
        if mn < 30 or on < 30:
            continue
        z, p = ztest(mg, mn, og, on)
        mark = "**是**" if p < 0.05 / tmax else ("(是)" if p < 0.05 else "否")
        out.append("| **%d** | %d | %.1f%% | %d | %.1f%% | %+.1f pp | %+.2f | "
                   "%s | %s |"
                   % (t, mn, 100 * mg / mn, on, 100 * og / on,
                      100 * (mg / mn - og / on), z,
                      "%.1g" % p if p >= 1e-4 else "<1e-4", mark))
    return chr(10).join(out)


def main():
    data = load()
    out = ["# 好型率：三個讀牌訊號的比較", "",
           "好型 = 待ち種類 >= 3，或種類 2 且自家扣除後張數 >= 6"
           "（兩面/多面張/延べ單騎）。愚形 = 雙碰、嵌張、邊張、單騎。",
           "「嚴格定義」欄改用張數 >= 7，把延べ單騎也算愚形。",
           "顯著欄：**是** 表示通過 Bonferroni 校正，(是) 表示只達名目 5%。"]

    out.append(table("一、立直宣言牌 → 好型率",
                     "宣言牌本身的牌種。", by_tile(data, "decl", row_of, ROWS9),
                     ROWS9, 10))
    out.append(table("二、第一打 → 好型率",
                     "中張的第一打樣本很少，故併組。",
                     by_tile(data, "first", group_of, GROUPS), GROUPS, 4))
    for t in (3, 6):
        out.append(table("三、第 %d 巡捨牌 → 好型率" % t,
                         "早巡捨牌的牌種。一手只取該巡的一張，觀測獨立。",
                         early_discards(data, t, group_of, GROUPS), GROUPS, 4))
    out.append(table("四、早外命中與否 → 好型率",
                     "把立直分成「聽牌落在自己前 6 巡捨牌的外側」與否。"
                     "這是早外讀失敗的那些手長什麼樣子。",
                     outside_hit(data), ["外側被聽中", "外側沒被聽中"], 1))

    out.append(mid_decay(data))

    text = chr(10).join(out)
    Path("shape_tables.md").write_text(text, encoding="utf-8")
    print(text)

    with open("shape_rates.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["analysis", "category", "n", "good_pct", "good_strict_pct"])
        for name, b in (("decl", by_tile(data, "decl", row_of, ROWS9)),
                        ("first", by_tile(data, "first", group_of, GROUPS)),
                        ("turn3", early_discards(data, 3, group_of, GROUPS)),
                        ("turn6", early_discards(data, 6, group_of, GROUPS)),
                        ("outside_hit", outside_hit(data))):
            for k, (g, n, gs) in b.items():
                if n:
                    w.writerow([name, k, n, "%.2f" % (100 * g / n),
                                "%.2f" % (100 * gs / n)])


if __name__ == "__main__":
    main()
