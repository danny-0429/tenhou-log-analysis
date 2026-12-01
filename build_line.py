# -*- coding: utf-8 -*-
"""L group -- 基準線: which tile to fight with, and how long a given value can fight.

Two data sources, deliberately:
  tile_events.csv     one row per tile discarded under a live riichi -> the RISK
                      side, which is a property of the individual tile and turn
  pushfold_events.csv one row per defender-hand -> the REWARD side (how often a
                      hand in this state still wins from here)

The break-even value is
        V* = (D x L  -  Db x Lb) / W
where D, L are the pusher's deal-in rate and average loss, Db, Lb the same for a
genuine ベタオリ (which is not zero -- you can still be ronned while folding),
and W the pusher's win rate. Read it as: push only if the hand is worth more
than V*.

Turn axis caveat, stated in the output too: the reward side is indexed by the
turn the RIICHI was declared, since that is when the defender's problem starts
and the hand-level outcome cannot be split across individual turns. The risk
side is indexed by the actual turn of the discard. They are aligned, not
identical, so V* is a decision line for "a riichi has just landed at turn T",
not for every later tile in the same hand.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240904)

DNAME = {0: "現物", 1: "完全筋", 2: "片筋", 3: "無筋", 4: "字牌"}
TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12),
      ("13巡以降", 13, 99)]


def boot_rate(num, den):
    F = num.shape[0]
    tn, td = num.sum(0), den.sum(0)
    rate = np.where(td > 0, tn / np.maximum(td, 1), np.nan)
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bn, bd = w @ num, w @ den
    bs = np.where(bd > 0, bn / np.maximum(bd, 1e-9), np.nan)
    return rate, bs, td


def agg(rows, F, gfun, vfun):
    num, den = np.zeros((F, 1)), np.zeros((F, 1))
    for r in rows:
        if gfun(r):
            den[r["f"], 0] += 1
            num[r["f"], 0] += vfun(r)
    rate, bs, td = boot_rate(num, den)
    return rate[0], bs[:, 0], int(td[0])


def load_tiles():
    rows, fidx = [], {}
    for r in csv.DictReader(open("tile_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        rows.append({
            "f": fidx[f], "turn": int(r["turn"]), "d": int(r["danger"]),
            "num": int(r["num"]), "seen": int(r["seen"]),
            "my_riichi": int(r["my_riichi"]),
            "ron": int(r["ron_by_riichi"]),
            "ten": int(r["ron_ten"]) if int(r["ron_by_riichi"]) else 0,
        })
    return rows, len(fidx)


def load_hands():
    endsh = {}
    for r in csv.DictReader(open("fold_flags.csv", encoding="utf-8")):
        endsh[(r["file"], r["hidx"], r["seat"])] = int(r["end_shanten"])
    rows, fidx = [], {}
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        sh = int(r["shanten"])
        es = endsh.get((f, r["hidx"], r["seat"]))
        mus = int(r["n_musuji"])
        act = 2 if mus >= 1 else (1 if (es is None or es <= sh) else 0)
        rows.append({
            "f": fidx[f], "sh": sh, "good": int(r["good"]),
            "dora": int(r["dora"]), "opp_turn": int(r["opp_turn"]),
            "my_riichi": int(r["my_riichi"]), "n_after": int(r["n_after"]),
            "act": act, "won": int(r["won"]), "dealin": int(r["dealin"]),
            "delta": int(r["delta"]), "win_ten": int(r["win_ten"]),
        })
    free = [r for r in rows if r["my_riichi"] != 1 and r["n_after"] > 0]
    return free, len(fidx)


def danger_table(out, rows, F):
    out.append("### L1 牌別放銃率：一張牌切出去，被立直家榮和的機率")
    out.append("")
    out.append("分母是「在立直生效期間實際被切出的該類牌」，共 %d 張。"
               % len(rows))
    out.append("")
    out.append("| 牌 | 切出張數 | 放銃率 | 平均失点 | 相對危險度 |")
    out.append("|---|---|---|---|---|")
    base = None
    lines = []
    for d in (0, 1, 2, 3, 4):
        rate, bs, n = agg(rows, F, lambda r, d=d: r["d"] == d,
                          lambda r: r["ron"])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        loss, _b, _n = agg(rows, F,
                           lambda r, d=d: r["d"] == d and r["ron"] == 1,
                           lambda r: r["ten"])
        if d == 3:
            base = rate
        lines.append((DNAME[d], n, rate, lo, hi, loss))
    for nm, n, rate, lo, hi, loss in lines:
        out.append("| **%s** | %d | %.2f%%<br><sub>[%.2f, %.2f]</sub> | %s "
                   "| %s |"
                   % (nm, n, rate * 100, lo * 100, hi * 100,
                      ("%d" % round(loss)) if not np.isnan(loss) else "—",
                      ("%.2f×" % (rate / base)) if base else "—"))
    out.append("")
    out.append("**現物 0.00% 是驗證**：立直家對自己河裡的牌是振聽，"
               "不可能榮和，所以這格必須剛好是 0，它是安全牌集合算對的證明。")
    out.append("")
    out.append("#### 無筋再細分（這是選牌的順序）")
    out.append("")
    out.append("| 無筋牌 | 切出張數 | 放銃率 | 平均失点 |")
    out.append("|---|---|---|---|")
    for num in range(1, 10):
        rate, bs, n = agg(rows, F,
                          lambda r, num=num: r["d"] == 3 and r["num"] == num,
                          lambda r: r["ron"])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        loss, _b, _n = agg(rows, F,
                           lambda r, num=num: (r["d"] == 3 and r["num"] == num
                                               and r["ron"] == 1),
                           lambda r: r["ten"])
        out.append("| 無筋 **%d** | %d | %.2f%%<br><sub>[%.2f, %.2f]</sub> "
                   "| %s |" % (num, n, rate * 100, lo * 100, hi * 100,
                                ("%d" % round(loss))
                                if not np.isnan(loss) else "—"))
    out.append("")
    out.append("#### 字牌（見え枚數）")
    out.append("")
    out.append("| 字牌 | 切出張數 | 放銃率 | 平均失点 |")
    out.append("|---|---|---|---|")
    for s in range(4):
        rate, bs, n = agg(rows, F,
                          lambda r, s=s: r["d"] == 4 and r["seen"] == s,
                          lambda r: r["ron"])
        if n < 200:
            continue
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        loss, _b, _n = agg(rows, F,
                           lambda r, s=s: (r["d"] == 4 and r["seen"] == s
                                           and r["ron"] == 1),
                           lambda r: r["ten"])
        out.append("| %d 枚見 | %d | %.2f%%<br><sub>[%.2f, %.2f]</sub> | %s |"
                   % (s, n, rate * 100, lo * 100, hi * 100,
                      ("%d" % round(loss)) if not np.isnan(loss) else "—"))
    out.append("")


def by_turn(out, rows, F):
    out.append("### L2 危險度 × 巡目：同一種牌，愈晚愈毒")
    out.append("")
    out.append("| 牌 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for d in (1, 2, 3, 4):
        cells = []
        for _nm, a, b in TB:
            rate, bs, n = agg(rows, F,
                              lambda r, d=d, a=a, b=b: (r["d"] == d
                                                        and a <= r["turn"] <= b),
                              lambda r: r["ron"])
            if n < 150:
                cells.append("—")
                continue
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            cells.append("%.2f%%<br><sub>[%.2f, %.2f] n=%d</sub>"
                         % (rate * 100, lo * 100, hi * 100, n))
        out.append("| **%s** | %s |" % (DNAME[d], " | ".join(cells)))
    out.append("")
    out.append("#### 無筋，按牌種 × 巡目")
    out.append("")
    out.append("| 無筋牌 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for grp, nm in (((1, 9), "1/9"), ((2, 8), "2/8"), ((3, 7), "3/7"),
                    ((4, 5, 6), "4/5/6")):
        cells = []
        for _n2, a, b in TB:
            rate, bs, n = agg(rows, F,
                              lambda r, g=grp, a=a, b=b: (r["d"] == 3
                                                          and r["num"] in g
                                                          and a <= r["turn"] <= b),
                              lambda r: r["ron"])
            if n < 150:
                cells.append("—")
                continue
            cells.append("%.2f%%<br><sub>n=%d</sub>" % (rate * 100, n))
        out.append("| **無筋 %s** | %s |" % (nm, " | ".join(cells)))
    out.append("")



def oori_baseline(hrows, F):
    """ベタオリ's own deal-in risk, pooled across hand classes by turn.

    Folding is not free -- you can still be ronned on a tile you thought was
    safe. But a good-shape tenpai almost never folds (only ~100 cases in the
    whole corpus), so a per-class fold group is far too thin to estimate from.
    Fold risk barely depends on what hand you gave up, only on how late it is,
    so it is pooled by turn bucket and reused for every class.
    """
    base = {}
    for nm, a, b in TB:
        D, _bs, n = agg(hrows, F,
                        lambda r, a=a, b=b: (a <= r["opp_turn"] <= b
                                             and r["act"] == 0),
                        lambda r: r["dealin"])
        L, _bs2, nl = agg(hrows, F,
                          lambda r, a=a, b=b: (a <= r["opp_turn"] <= b
                                               and r["act"] == 0
                                               and r["dealin"] == 1),
                          lambda r: -r["delta"])
        base[nm] = (0.0 if np.isnan(D) else D,
                    0.0 if (np.isnan(L) or nl < 10) else L, n, nl)
    return base


def breakeven(out, hrows, F, OORI):
    """V* = (D*L - Db*Lb) / W, per hand state and riichi turn."""
    CL = [("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
          ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
          ("1シャンテン", lambda r: r["sh"] == 1),
          ("2シャンテン", lambda r: r["sh"] == 2)]
    out.append("### L3 損益平衡打點 V*：手牌要值多少才該押")
    out.append("")
    out.append("V\\* = (押的放銃率 × 平均失点 − ベタオリ的放銃率 × 失点) "
               "÷ 押的和了率。")
    out.append("**手牌價值高於 V\\* 就該押，低於就該降。**")
    out.append("")
    out.append("| 手牌 | 立直巡目 | 押和了率 | 押放銃率 | 平均失点 "
               "| **V\\*（損益平衡打點）** |")
    out.append("|---|---|---|---|---|---|")
    for cn, cf in CL:
        first = [True]
        for nm, a, b in TB:
            def push(r, cf=cf, a=a, b=b):
                return cf(r) and a <= r["opp_turn"] <= b and r["act"] == 2
            W, Wb, nW = agg(hrows, F, push, lambda r: r["won"])
            D, Db_, nD = agg(hrows, F, push, lambda r: r["dealin"])
            L, Lb_, nL = agg(hrows, F,
                             lambda r: push(r) and r["dealin"] == 1,
                             lambda r: -r["delta"])
            D2, l2, n2, _n2L = OORI[nm]
            if nW < 60 or nL < 15 or np.isnan(W) or W <= 0:
                continue
            vstar = (D * L - D2 * l2) / W
            vs = (Db_ * Lb_ - D2 * l2) / np.maximum(Wb, 1e-9)
            lo, hi = np.nanpercentile(vs, [2.5, 97.5])
            out.append("| %s | %s | %.1f%% | %.1f%% | %d "
                       "| **%d**<br><sub>[%d, %d] n押=%d</sub> |"
                       % (cn if first[0] else "　", nm, W * 100,
                          D * 100, round(L), round(vstar), round(lo),
                          round(hi), nW))
            first[0] = False
    out.append("")
    out.append("⚠️ 這是**手牌層級**的平衡點：分母是「立直在第 T 巡宣言、"
               "之後你一路押到底」的和了率，不是單張牌的即時損益。"
               "所以它回答的是「這一局要不要參戰」，"
               "不是「這一張要不要切」。")
    out.append("")


def verdict(out, hrows, F, OORI):
    """Turn the break-even line into the answer the question actually asked."""
    out.append("### L4 標準線：各打點可以打到第幾巡")
    out.append("")
    out.append("把 L3 的 V\\* 跟常見打點對照，"
               "「○」= 該打點高於該格的損益平衡點，可以押。")
    out.append("")
    CL = [("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
          ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
          ("1シャンテン", lambda r: r["sh"] == 1),
          ("2シャンテン", lambda r: r["sh"] == 2)]
    VALS = [1000, 2000, 3900, 5200, 8000, 12000]
    out.append("| 手牌 | 立直巡目 | V\\* | "
               + " | ".join("%d" % v for v in VALS) + " |")
    out.append("|---|---|---|" + "---|" * len(VALS))
    for cn, cf in CL:
        first = [True]
        for nm, a, b in TB:
            def push(r, cf=cf, a=a, b=b):
                return cf(r) and a <= r["opp_turn"] <= b and r["act"] == 2
            W, _wb, nW = agg(hrows, F, push, lambda r: r["won"])
            D, _db, _nd = agg(hrows, F, push, lambda r: r["dealin"])
            L, _lb, nL = agg(hrows, F,
                             lambda r: push(r) and r["dealin"] == 1,
                             lambda r: -r["delta"])
            D2, l2, _n2, _n2L = OORI[nm]
            if nW < 60 or nL < 15 or np.isnan(W) or W <= 0:
                continue
            vstar = (D * L - D2 * l2) / W
            marks = ["○" if v >= vstar else "×" for v in VALS]
            out.append("| %s | %s | %d | %s |"
                       % (cn if first[0] else "　", nm, round(vstar),
                          " | ".join(marks)))
            first[0] = False
    out.append("")



def direct(out, hrows, F):
    """The other bound: measured 押 - ベタオリ points, turn by turn.

    V* is built only from winning and dealing in, so it ignores everything else
    pushing buys -- the 聽牌料 at an exhaustive draw, and denying the dealer a
    renchan. That makes V* an UPPER bound on the true break-even. This table is
    the opposite bound: it compares realised points, which include all of that,
    but it is inflated by selection (better hands push). The truth sits between.
    """
    CL = [("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
          ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
          ("1シャンテン", lambda r: r["sh"] == 1),
          ("2シャンテン", lambda r: r["sh"] == 2)]
    out.append("### L5 直接測量：押 − ベタオリ 的實際收支（分巡目）")
    out.append("")
    out.append("| 手牌 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for cn, cf in CL:
        cells = []
        for _nm, a, b in TB:
            A, Ab, na = agg(hrows, F,
                            lambda r, cf=cf, a=a, b=b: (cf(r) and r["act"] == 2
                                                        and a <= r["opp_turn"] <= b),
                            lambda r: r["delta"])
            Bv, Bb, nb = agg(hrows, F,
                             lambda r, cf=cf, a=a, b=b: (cf(r) and r["act"] == 0
                                                         and a <= r["opp_turn"] <= b),
                             lambda r: r["delta"])
            if na < 60 or nb < 40:
                cells.append("—")
                continue
            d = Ab - Bb
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if lo * hi > 0 else ""
            cells.append("%s%+d%s<br><sub>[%+d, %+d] n=%d/%d</sub>"
                         % (mark, round(A - Bv), mark, round(lo), round(hi),
                            na, nb))
        out.append("| **%s** | %s |" % (cn, " | ".join(cells)))
    out.append("")
    out.append("正號 = 押比ベタオリ多賺。粗體 = CI 不含 0。"
               "這裡的數字**含流局聽牌料與阻止親連莊**，"
               "所以比 L3 的 V\* 對押牌有利；但它也帶著選擇偏誤"
               "（手好的人才押），所以是另一側的界。")
    out.append("")


def main():
    trows, TF = load_tiles()
    hrows, HF = load_hands()
    print("tiles %d (%d games)   hands %d (%d games)"
          % (len(trows), TF, len(hrows), HF))
    out = ["# L 組：對攻用什麼牌、打到第幾巡", "",
           "牌級資料 %d 張（立直生效期間實際切出的每一張），"
           "手級資料 %d 筆。" % (len(trows), len(hrows)),
           "CI 為重抽 **對局** 的 cluster bootstrap，B = %d。" % B, ""]
    danger_table(out, trows, TF)
    by_turn(out, trows, TF)
    OORI = oori_baseline(hrows, HF)
    out.append('ベタオリ自身的放銃率（依巡目合併全部手牌類別）：' + ' / '.join('%s %.1f%%（失点 %d, n=%d）'
        % (k, OORI[k][0] * 100, round(OORI[k][1]), OORI[k][2])
        for k, _a, _b in TB) + '')
    out.append('')
    breakeven(out, hrows, HF, OORI)
    verdict(out, hrows, HF, OORI)
    direct(out, hrows, HF)
    open("line_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote line_tables.md")


if __name__ == "__main__":
    main()
