# -*- coding: utf-8 -*-
"""早外驗證：切過的數字牌，其「外側」是不是比較不會被聽？

外側 = 離 5 更遠的那一側。切 4 的外側是 1,2,3；切 6 的外側是 7,8,9。
內側 = 往 5 的方向（含 5），切 4 的內側是 5，切 3 的內側是 4,5。
切出的那張本身兩邊都不算（那是振聽，不是外側效應）。5 沒有明確外側，排除。

比較基準是**其他兩門花色的同號牌**，這樣才控制掉「么九本來就少被聽」。

顯著性：同一手裡的多張外側牌高度相關，不能當獨立樣本。
所以以**每一手為單位**做配對檢定：
    d_i = (該手外側同色的被聽率) - (該手外側異色的被聽率)
各手之間獨立，對 d_i 取平均並用常態近似求 95% 信賴區間。
"""
import csv
from pathlib import Path

import numpy as np

from build_tables import load

JMAX = 14
BIG = 99


def sides(num):
    """num 為 0-indexed 牌號 (0=1筒...8=9筒)。回傳 (外側, 內側) 號碼串列。"""
    if num == 4:                       # 5 沒有外側
        return [], []
    if num < 4:
        return list(range(0, num)), list(range(num + 1, 5))
    return list(range(num + 1, 9)), list(range(4, num))


def collect(data, axis, jmax, kind=None):
    """axis='dist' 距離立直第 j 張；axis='turn' 絕對巡目。
    kind=1 只看手切，0 只看摸切，None 全部。
    回傳 {position: {'out': array(n,2), 'in': array(n,2)}}，每列是該手的
    (同色被聽率, 異色被聽率)。"""
    buckets = {}
    for rec in data:
        seq = rec["disc_seq"].split()
        L = len(seq)
        wset = {int(x) for x in rec["waits"].split()}
        for j, tok in enumerate(seq, 1):
            tile, flag = (int(x) for x in tok.split(":"))
            if kind is not None and flag != kind:
                continue
            if tile >= 27:
                continue
            pos = j if axis == "dist" else L - j + 1
            if pos > jmax:
                continue
            suit, num = tile // 9, tile % 9
            out, ins = sides(num)
            for name, nums in (("out", out), ("in", ins)):
                if not nums:
                    continue
                same = sum(1 for m in nums if suit * 9 + m in wset)
                diff = 0
                for s in range(3):
                    if s == suit:
                        continue
                    diff += sum(1 for m in nums if s * 9 + m in wset)
                buckets.setdefault(pos, {}).setdefault(name, []).append(
                    (same / len(nums), diff / (2 * len(nums))))
    return {p: {k: np.array(v) for k, v in d.items()}
            for p, d in buckets.items()}


def stats(arr):
    """回傳 同色%, 異色%, 比值, 差值(百分點), 95%CI, 顯著?"""
    same, diff = arr[:, 0], arr[:, 1]
    d = same - diff
    n = len(d)
    m = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    lo, hi = m - 1.96 * se, m + 1.96 * se
    ratio = same.mean() / diff.mean() if diff.mean() else float("nan")
    return dict(n=n, same=100 * same.mean(), diff=100 * diff.mean(),
                ratio=ratio, d=100 * m, lo=100 * lo, hi=100 * hi,
                sig=hi < 0 or lo > 0)


def render(title, note, buckets, jmax, label):
    out = ["", "### " + title, "", note, "",
           "| %s | n(手) | 外側同色 | 外側異色 | 比值 | 差值(pp) | "
           "95%% CI | 顯著 | 內側比值 |" % label,
           "|---|---|---|---|---|---|---|---|---|"]
    for p in range(1, jmax + 1):
        if p not in buckets or "out" not in buckets[p]:
            continue
        o = stats(buckets[p]["out"])
        i = stats(buckets[p]["in"]) if "in" in buckets[p] else None
        out.append("| **%d** | %d | %.1f%% | %.1f%% | **%.2f×** | %+.2f | "
                   "[%+.2f, %+.2f] | %s | %.2f× |"
                   % (p, o["n"], o["same"], o["diff"], o["ratio"], o["d"],
                      o["lo"], o["hi"], "**是**" if o["sig"] else "否",
                      i["ratio"] if i else float("nan")))
    return chr(10).join(out)


def by_gap(data):
    """外側效應是不是只有筋(距離3)在撐？依外側距離拆開，取距離立直 1-6 張。"""
    acc = {g: [] for g in (1, 2, 3, 4)}
    for rec in data:
        seq = rec["disc_seq"].split()
        wset = {int(x) for x in rec["waits"].split()}
        for j, tok in enumerate(seq[:6], 1):
            tile = int(tok.split(":")[0])
            if tile >= 27:
                continue
            suit, num = tile // 9, tile % 9
            out, _ = sides(num)
            for m in out:
                g = abs(m - num)
                if g > 4:
                    continue
                diff = sum(1 for s in range(3) if s != suit
                           and s * 9 + m in wset)
                acc[g].append(((suit * 9 + m) in wset, diff / 2))
    lines = ["", "### 外側效應依「離切出牌的距離」拆解", "",
             "只取距離立直 1-6 張的捨牌。距離 3 就是筋，"
             "若只有距離 3 顯著，那所謂外側其實只是筋。", "",
             "| 外側距離 | n(牌) | 同色 | 異色 | 比值 |", "|---|---|---|---|---|"]
    for g in (1, 2, 3, 4):
        a = np.array(acc[g], dtype=float)
        if not len(a):
            continue
        lines.append("| **%d** | %d | %.1f%% | %.1f%% | **%.2f×** |"
                     % (g, len(a), 100 * a[:, 0].mean(), 100 * a[:, 1].mean(),
                        a[:, 0].mean() / a[:, 1].mean()))
    return chr(10).join(lines)


def banded(buckets, bands, label, title, note):
    """把相鄰位置併成區間，讓每格都有足夠檢定力。"""
    out = ["", "### " + title, "", note, "",
           "| %s | n(手) | 外側同色 | 外側異色 | 比值 | 差值(pp) | 95%% CI | "
           "顯著 | 內側比值 |" % label,
           "|---|---|---|---|---|---|---|---|---|"]
    for lo, hi, name in bands:
        o_rows = [buckets[p]["out"] for p in range(lo, hi + 1)
                  if p in buckets and "out" in buckets[p]]
        i_rows = [buckets[p]["in"] for p in range(lo, hi + 1)
                  if p in buckets and "in" in buckets[p]]
        if not o_rows:
            continue
        o = stats(np.concatenate(o_rows))
        i = stats(np.concatenate(i_rows)) if i_rows else None
        out.append("| **%s** | %d | %.1f%% | %.1f%% | **%.2f×** | %+.2f | "
                   "[%+.2f, %+.2f] | %s | %.2f× |"
                   % (name, o["n"], o["same"], o["diff"], o["ratio"], o["d"],
                      o["lo"], o["hi"], "**是**" if o["sig"] else "否",
                      i["ratio"] if i else float("nan")))
    return chr(10).join(out)


def main():
    data = load()
    dist = collect(data, "dist", JMAX)
    turn = collect(data, "turn", JMAX)
    dist_t = collect(data, "dist", JMAX, kind=1)

    out = ["# 早外驗證：切過的數字牌，外側有多安全", "",
           "外側 = 離 5 更遠的一側（切 4 → 1,2,3；切 6 → 7,8,9），"
           "切出的那張本身不算。內側 = 往 5 的方向（含 5）。",
           "同色與異色比的是**同一批號碼**，控制掉么九本來就少被聽的影響。",
           "顯著性以每一手為單位做配對檢定，95% 信賴區間不含 0 才算顯著。"]
    out.append(render("一、橫軸 = 距離立直第幾張捨牌（全部捨牌）",
                      "第 1 張就是宣言牌前一張。", dist, JMAX, "距立直第 j 張"))
    out.append(render("二、橫軸 = 絕對巡目（該玩家自己的第幾張捨牌）",
                      "第 1 張就是第一打。這條對應「早巡」的說法。",
                      turn, JMAX, "第 t 巡"))
    out.append(render("三、只看手切（橫軸 = 距離立直）",
                      "排除摸切，看純手切的外側效應。", dist_t, JMAX,
                      "距立直第 j 張"))
    dist_all = collect(data, "dist", BIG)
    turn_all = collect(data, "turn", BIG)
    bands_d = [(1, 1, "1"), (2, 3, "2-3"), (4, 6, "4-6"), (7, 9, "7-9"),
               (10, 12, "10-12"), (13, BIG, "13 以上")]
    bands_t = [(1, 2, "1-2"), (3, 4, "3-4"), (5, 6, "5-6"), (7, 9, "7-9"),
               (10, 12, "10-12"), (13, BIG, "13 以上")]
    out.append(banded(dist_all, bands_d, "距立直第 j 張",
                      "四、併成區間：距離立直（檢定力足夠的版本）",
                      "把尾端併起來，避免因為樣本太薄而誤判成「不顯著」。"))
    out.append(banded(turn_all, bands_t, "第 t 巡",
                      "五、併成區間：絕對巡目",
                      "對應「早巡外側」的說法。"))
    out.append(by_gap(data))

    text = chr(10).join(out)
    Path("outside_tables.md").write_text(text, encoding="utf-8")
    print(text)

    with open("outside_curve.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["axis", "pos", "n_hands", "out_same", "out_diff",
                    "out_ratio", "diff_pp", "ci_lo", "ci_hi", "significant",
                    "in_ratio"])
        for name, b in (("dist", dist), ("turn", turn), ("dist_tedashi",
                                                         dist_t)):
            for p in sorted(b):
                if "out" not in b[p]:
                    continue
                o = stats(b[p]["out"])
                i = stats(b[p]["in"]) if "in" in b[p] else None
                w.writerow([name, p, o["n"], "%.2f" % o["same"],
                            "%.2f" % o["diff"], "%.4f" % o["ratio"],
                            "%.3f" % o["d"], "%.3f" % o["lo"],
                            "%.3f" % o["hi"], int(o["sig"]),
                            "%.4f" % i["ratio"] if i else ""])


if __name__ == "__main__":
    main()
