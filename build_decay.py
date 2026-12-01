# -*- coding: utf-8 -*-
"""讀牌訊號的衰減曲線：倒數第 k 張手切／摸切還帶多少資訊？

對每個立直，取該玩家宣言牌之前的手切序列與摸切序列（最近的在前），
看倒數第 k 張所屬花色的聽牌機率，和「某一個異色」比較。

兩個口徑：
  全 9 張   —— 含被切的那張本身，所以混進了振聽效果（自己切過不能聽）。
  排除自身 —— 兩邊都拿掉同一個數字，剩下 8 個數字比較，
               這才是純粹的「形狀資訊」，振聽的貢獻被扣掉了。

比值 1.00 代表該花色和其他花色一樣危險，也就是這張牌沒有讀牌價值。
"""
import csv
from pathlib import Path

from build_tables import load

K_TED, K_TSU = 8, 6


def idx(hits, n):
    return 100.0 * hits / n if n else float("nan")


def curve(data, field, kmax, min_len=0):
    """回傳每個 k 的統計。min_len > 0 時只取序列長度 >= min_len 的手（平衡樣本）。"""
    rows = []
    for k in range(1, kmax + 1):
        n = 0
        s_all = d_all = s_ex = d_ex = 0      # 期望聽牌種類數（累計）
        s_any = d_any = 0                    # 「聽該色任一張」計數
        d_any_opp = 0
        hon_n = hon_hit = 0
        for rec in data:
            seq = [int(x) for x in rec[field].split()]
            if min_len and len(seq) < min_len:
                continue
            if len(seq) < k:
                continue
            tile = seq[k - 1]
            wset = {int(x) for x in rec["waits"].split()}
            if tile >= 27:
                hon_n += 1
                hon_hit += any(t >= 27 for t in wset)
                continue
            n += 1
            suit, num = tile // 9, tile % 9
            for j in range(9):
                if (suit * 9 + j) in wset:
                    s_all += 1
                    if j != num:
                        s_ex += 1
            s_any += any(suit * 9 + j in wset for j in range(9))
            for s in range(3):
                if s == suit:
                    continue
                for j in range(9):
                    if (s * 9 + j) in wset:
                        d_all += 1
                        if j != num:
                            d_ex += 1
                d_any += any(s * 9 + j in wset for j in range(9))
                d_any_opp += 1
        rows.append(dict(
            k=k, n=n,
            s_all=idx(s_all, n), d_all=idx(d_all, 2 * n),
            s_ex=idx(s_ex, n), d_ex=idx(d_ex, 2 * n),
            s_any=idx(s_any, n), d_any=idx(d_any, d_any_opp),
            hon_n=hon_n, hon=idx(hon_hit, hon_n)))
    return rows


def turn_curve(data, kmax):
    """以「距離立直的捨牌數」為橫軸，手切與摸切放在同一時間軸上比較。"""
    rows = []
    for j in range(1, kmax + 1):
        acc = {1: [0, 0, 0, 0], 0: [0, 0, 0, 0]}   # n, s_ex, d_ex, hon_n
        hon = {1: [0, 0], 0: [0, 0]}
        for rec in data:
            seq = rec["disc_seq"].split()
            if len(seq) < j:
                continue
            tile, flag = (int(x) for x in seq[j - 1].split(":"))
            wset = {int(x) for x in rec["waits"].split()}
            if tile >= 27:
                hon[flag][0] += 1
                hon[flag][1] += any(t >= 27 for t in wset)
                continue
            a = acc[flag]
            a[0] += 1
            suit, num = tile // 9, tile % 9
            for k in range(9):
                if k != num and (suit * 9 + k) in wset:
                    a[1] += 1
            for sn in range(3):
                if sn == suit:
                    continue
                for k in range(9):
                    if k != num and (sn * 9 + k) in wset:
                        a[2] += 1
        row = dict(j=j)
        for flag, name in ((1, "ted"), (0, "tsu")):
            a = acc[flag]
            row[name + "_n"] = a[0]
            row[name + "_s"] = idx(a[1], a[0])
            row[name + "_d"] = idx(a[2], 2 * a[0])
            row[name + "_hn"] = hon[flag][0]
            row[name + "_h"] = idx(hon[flag][1], hon[flag][0])
        rows.append(row)
    return rows


def turn_table(rows):
    out = ["", "### 五、同一時間軸的比較（橫軸 = 距離立直第幾張捨牌）", "",
           "把手切與摸切放在同一個位置上比。指數皆為**排除自身**口徑，"
           "所以振聽的貢獻已扣除，剩下的是純形狀資訊。", "",
           "| 距立直第 j 張 | 手切 n | 手切比值 | 摸切 n | 摸切比值 | 差距 |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        rt = r["ted_s"] / r["ted_d"]
        rs = r["tsu_s"] / r["tsu_d"]
        out.append("| **%d** | %d | **%.2f×** | %d | **%.2f×** | %+.2f |"
                   % (r["j"], r["ted_n"], rt, r["tsu_n"], rs, rt - rs))
    out += ["", "### 六、字牌：同一時間軸的手切 vs 摸切", "",
            "第 j 張捨牌是字牌時，聽字牌的機率。這裡手切與摸切差很多。", "",
            "| 距立直第 j 張 | 手切 n | 手切 聽字牌 | 摸切 n | 摸切 聽字牌 |",
            "|---|---|---|---|---|"]
    for r in rows:
        out.append("| **%d** | %d | %.1f%% | %d | %.1f%% |"
                   % (r["j"], r["ted_hn"], r["ted_h"], r["tsu_hn"],
                      r["tsu_h"]))
    return chr(10).join(out)


def table(title, note, rows):
    out = ["", "### " + title, "", note, "",
           "| 倒數第 k 張 | n | 同色指數 | 異色指數 | 比值 | "
           "同色(排除自身) | 異色(排除自身) | 比值 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| **%d** | %d | %.1f | %.1f | **%.2f×** | %.1f | %.1f | "
                   "**%.2f×** |"
                   % (r["k"], r["n"], r["s_all"], r["d_all"],
                      r["s_all"] / r["d_all"], r["s_ex"], r["d_ex"],
                      r["s_ex"] / r["d_ex"]))
    return chr(10).join(out)


def honor_table(ted, tsu, base):
    out = ["", "### 字牌：倒數第 k 張是字牌時，聽字牌的機率", "",
           "全體基準為 %.1f%%。" % base, "",
           "| 倒數第 k 張 | 手切 n | 手切 聽字牌 | 摸切 n | 摸切 聽字牌 |",
           "|---|---|---|---|---|"]
    for a, b in zip(ted, tsu):
        out.append("| **%d** | %d | %.1f%% | %d | %.1f%% |"
                   % (a["k"], a["hon_n"], a["hon"], b["hon_n"], b["hon"]))
    return chr(10).join(out)


def main():
    data = load()
    base = 100.0 * sum(1 for r in data
                       if any(int(x) >= 27 for x in r["waits"].split())) \
        / len(data)
    ted = curve(data, "ted_seq", K_TED)
    tsu = curve(data, "tsu_seq", K_TSU)
    ted_b = curve(data, "ted_seq", 6, min_len=6)
    tsu_b = curve(data, "tsu_seq", 4, min_len=4)

    out = ["# 讀牌訊號的衰減曲線", "",
           "樣本 %d 個立直。指數 = 該花色 1-9 的聽牌機率總和"
           "（＝聽牌落在該色的期望種類數 × 100），越大越危險。" % len(data),
           "異色指數是兩個異色的平均。**比值 = 同色 ÷ 異色**，"
           "1.00 表示沒有讀牌價值。"]
    out.append(table("一、手切衰減",
                     "倒數第 1 張手切就是宣言牌前的最後一張手切。", ted))
    out.append(table("二、摸切衰減",
                     "摸切數量較少，k 越大樣本越薄。", tsu))
    out.append(table("三、手切（平衡樣本：只取手切數 >= 6 的立直）",
                     "固定同一批手牌，排除「k 越大越只剩換張多的手」這個選擇效應。",
                     ted_b))
    out.append(table("四、摸切（平衡樣本：只取摸切數 >= 4 的立直）",
                     "同上。", tsu_b))
    out.append(turn_table(turn_curve(data, 10)))
    out.append(honor_table(ted, tsu + [dict(k=k, hon_n=0, hon=float("nan"))
                                       for k in range(K_TSU + 1, K_TED + 1)],
                           base))

    text = chr(10).join(out)
    Path("decay_tables.md").write_text(text, encoding="utf-8")
    print(text)
    with open("decay_curve.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "k", "n", "same_idx", "diff_idx", "ratio",
                    "same_idx_ex", "diff_idx_ex", "ratio_ex",
                    "honor_n", "honor_wait_pct"])
        for kind, rows in (("tedashi", ted), ("tsumogiri", tsu),
                           ("tedashi_balanced", ted_b),
                           ("tsumogiri_balanced", tsu_b)):
            for r in rows:
                w.writerow([kind, r["k"], r["n"], "%.2f" % r["s_all"],
                            "%.2f" % r["d_all"],
                            "%.4f" % (r["s_all"] / r["d_all"]),
                            "%.2f" % r["s_ex"], "%.2f" % r["d_ex"],
                            "%.4f" % (r["s_ex"] / r["d_ex"]),
                            r["hon_n"], "%.2f" % r["hon"]])


if __name__ == "__main__":
    main()
