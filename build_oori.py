# -*- coding: utf-8 -*-
"""O group -- how deep a fold has to be, and the per-tile risk benchmark.

Two questions this answers:

1. Is ベタオリ all-or-nothing? No. 81% of real folds give up exactly one step of
   shanten. The table shows what folding deeper actually buys.

2. What deal-in rate can a tile have before it is too dangerous? The hand-level
   line (V* in the L group) says whether to commit; this converts that into a
   number attached to the individual tile:

       D* = W x V / L        total deal-in risk the hand can afford
       p* = D* / k           per-tile, where k is how many musuji a pusher in
                             this state actually ends up cutting

   k is measured, not assumed -- pushers cut 1.2-2.0 musuji depending on how
   early the riichi came, so "can I cut this tile" is not the same question as
   "can I afford 20% risk over the whole hand".

p* is then matched against the measured danger of each tile class AT THAT TURN
(from tile_events.csv), which turns the answer into a tile name.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240905)

TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12),
      ("13巡以降", 13, 99)]
VALS = [1000, 2000, 3900, 5200, 8000, 12000]
CL = [("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
      ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
      ("1シャンテン", lambda r: r["sh"] == 1),
      ("2シャンテン", lambda r: r["sh"] == 2)]

# tile classes in increasing danger, for naming the line
LADDER = [("現物", lambda r: r["d"] == 0),
          ("字牌", lambda r: r["d"] == 4),
          ("完全筋", lambda r: r["d"] == 1),
          ("無筋1/9", lambda r: r["d"] == 3 and r["num"] in (1, 9)),
          ("無筋2/8", lambda r: r["d"] == 3 and r["num"] in (2, 8)),
          ("片筋", lambda r: r["d"] == 2),
          ("無筋3/7", lambda r: r["d"] == 3 and r["num"] in (3, 7)),
          ("無筋4/5/6", lambda r: r["d"] == 3 and r["num"] in (4, 5, 6))]


def boot(num, den):
    F = num.shape[0]
    tn, td = num.sum(0), den.sum(0)
    rate = np.where(td > 0, tn / np.maximum(td, 1), np.nan)
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bn, bd = w @ num, w @ den
    bs = np.where(bd > 0, bn / np.maximum(bd, 1e-9), np.nan)
    return rate[0], bs[:, 0], int(td[0])


def agg(rows, F, gfun, vfun):
    num, den = np.zeros((F, 1)), np.zeros((F, 1))
    for r in rows:
        if gfun(r):
            den[r["f"], 0] += 1
            num[r["f"], 0] += vfun(r)
    return boot(num, den)


def load():
    endsh = {}
    for r in csv.DictReader(open("fold_flags.csv", encoding="utf-8")):
        endsh[(r["file"], r["hidx"], r["seat"])] = int(r["end_shanten"])
    rows, fidx = [], {}
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        if r["my_riichi"] == "1" or int(r["n_after"]) == 0:
            continue
        sh = int(r["shanten"])
        es = endsh.get((f, r["hidx"], r["seat"]))
        mus = int(r["n_musuji"])
        rows.append({
            "f": fidx[f], "sh": sh, "good": int(r["good"]),
            "opp_turn": int(r["opp_turn"]), "mus": mus,
            "depth": None if es is None else es - sh,
            "act": 2 if mus >= 1 else (1 if (es is None or es <= sh) else 0),
            "won": int(r["won"]), "dealin": int(r["dealin"]),
            "delta": int(r["delta"]), "n_after": int(r["n_after"]),
            "n_gen": int(r["n_gen"]),
        })
    trows, tfidx = [], {}
    for r in csv.DictReader(open("tile_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in tfidx:
            tfidx[f] = len(tfidx)
        trows.append({"f": tfidx[f], "turn": int(r["turn"]),
                      "d": int(r["danger"]), "num": int(r["num"]),
                      "ron": int(r["ron_by_riichi"])})
    return rows, len(fidx), trows, len(tfidx)


def depth_table(out, rows, F):
    out.append("### O1 「降」有多深？八成只退一步")
    out.append("")
    fold = [r for r in rows if r["act"] == 0]
    out.append("| 退了幾步向聽 | n | 佔ベタオリ | 放銃率 | 平均收支 |")
    out.append("|---|---|---|---|---|")
    for d in (1, 2, 3):
        sel = [r for r in fold if r["depth"] == d] if d < 3 else \
            [r for r in fold if r["depth"] >= 3]
        if len(sel) < 40:
            continue
        di, dbs, n = agg(rows, F,
                         lambda r, d=d: (r["act"] == 0 and
                                         (r["depth"] == d if d < 3
                                          else r["depth"] >= 3)),
                         lambda r: r["dealin"])
        dl, lbs, _n = agg(rows, F,
                          lambda r, d=d: (r["act"] == 0 and
                                          (r["depth"] == d if d < 3
                                           else r["depth"] >= 3)),
                          lambda r: r["delta"])
        lo, hi = np.nanpercentile(dbs, [2.5, 97.5])
        out.append("| **退 %d 步%s** | %d | %.1f%% | %.2f%%"
                   "<br><sub>[%.2f, %.2f]</sub> | %+d |"
                   % (d, "以上" if d == 3 else "", n, 100.0 * n / len(fold),
                      di * 100, lo * 100, hi * 100, round(dl)))
    out.append("")
    out.append("**全棄（退3步以上）只佔 2%，而且沒有比退1步更好。** "
               "多拆一步大約只換到 1 個百分點的放銃率，"
               "代價卻是完全失去和了與聽牌料。")
    out.append("")
    out.append("#### 而且多數時候根本不必拆")
    out.append("")
    out.append("| 起始向聽 | 沒切無筋且**保住手牌** | 沒切無筋但**拆了手** | 維持比例 |")
    out.append("|---|---|---|---|")
    for sh, nm in ((0, "テンパイ"), (1, "1シャンテン"), (2, "2シャンテン"),
                   (3, "3シャンテン以上")):
        k = sum(1 for r in rows if r["act"] == 1
                and (r["sh"] == sh if sh < 3 else r["sh"] >= 3))
        f = sum(1 for r in rows if r["act"] == 0
                and (r["sh"] == sh if sh < 3 else r["sh"] >= 3))
        if k + f < 50:
            continue
        out.append("| **%s** | %d | %d | %.1f%% |"
                   % (nm, k, f, 100.0 * k / (k + f)))
    out.append("")
    out.append("在「這一巡不切無筋」的人裡，聽牌有 68.5%、"
               "一向聽有 63.2% 完全沒有損失手牌 —— "
               "他們手上剛好有安全牌。**所以第一個問題永遠是"
               "「我有沒有安全牌」，不是「要不要降」。**")
    out.append("")


def ladder_table(out, trows, TF):
    """The measured danger of each tile class, per turn -- the reference ruler."""
    out.append("### O2 基準尺：各種牌的放銃率（依巡目）")
    out.append("")
    out.append("| 牌 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    tab = {}
    for nm, f in LADDER:
        cells = []
        for tn, a, b in TB:
            rate, _bs, n = agg(trows, TF,
                               lambda r, f=f, a=a, b=b: (f(r)
                                                         and a <= r["turn"] <= b),
                               lambda r: r["ron"])
            tab[(nm, tn)] = (rate, n)
            cells.append("%.2f%%<br><sub>n=%d</sub>" % (rate * 100, n)
                         if n >= 150 else "—")
        out.append("| **%s** | %s |" % (nm, " | ".join(cells)))
    out.append("")
    return tab


def allowed(out, rows, F, tab):
    """D* = W*V/L over the hand, p* = D*/k for one tile, named against O2."""
    out.append("### O3 容許放銃率：這一張最多可以危險到什麼程度")
    out.append("")
    out.append("D\\* = 和了率 × 打點 ÷ 平均失点（整局可承受的總放銃率），"
               "p\\* = D\\* ÷ k，k 是這個狀態下實際會切出的無筋張數（實測）。")
    out.append("")
    out.append("| 手牌 | 巡目 | 和了率 | k | " +
               " | ".join("%d" % v for v in VALS) + " |")
    out.append("|---|---|---|---|" + "---|" * len(VALS))
    lines = []
    for cn, cf in CL:
        first = True
        for tn, a, b in TB:
            def push(r, cf=cf, a=a, b=b):
                return cf(r) and a <= r["opp_turn"] <= b and r["act"] == 2
            W, _wb, nW = agg(rows, F, push, lambda r: r["won"])
            L, _lb, nL = agg(rows, F,
                             lambda r: push(r) and r["dealin"] == 1,
                             lambda r: -r["delta"])
            k, _kb, _nk = agg(rows, F, push, lambda r: r["mus"])
            if nW < 60 or nL < 15 or np.isnan(W) or np.isnan(L) or k <= 0:
                continue
            ps = [W * v / L / k for v in VALS]
            out.append("| %s | %s | %.1f%% | %.2f | %s |"
                       % (cn if first else "　", tn, W * 100, k,
                          " | ".join("%.1f%%" % (p * 100) for p in ps)))
            lines.append((cn, tn, ps))
            first = False
    out.append("")
    out.append("### O4 把 p\\* 翻譯成牌")
    out.append("")
    out.append("每格 = 在該巡目，放銃率仍低於 p\\* 的**最危險**牌類。"
               "「—」代表連無筋1/9 都超標，只能用筋以下。")
    out.append("")
    out.append("| 手牌 | 巡目 | " + " | ".join("%d" % v for v in VALS) + " |")
    out.append("|---|---|" + "---|" * len(VALS))
    for cn, tn, ps in lines:
        cells = []
        # rank by the danger MEASURED at this turn, not by the nominal order:
        # late in the hand 無筋2/8 overtakes 片筋, so a fixed order would name
        # a tile class that is actually above the threshold
        avail = sorted(((tab[(nm, tn)][0], nm) for nm, _f in LADDER
                        if tab.get((nm, tn), (np.nan, 0))[1] >= 150
                        and not np.isnan(tab[(nm, tn)][0])))
        for p in ps:
            ok = [nm for rate, nm in avail if rate <= p]
            cells.append(ok[-1] if ok else "—")
        out.append("| %s | %s | %s |" % (cn, tn, " | ".join(cells)))
    out.append("")
    out.append("⚠️ p\\* 假設「不切這張就等於放棄這副手牌」。"
               "如果你手上還有現物，那張現物是免費的，"
               "根本不必動用這個門檻 —— 見 O1。")
    out.append("")


def main():
    rows, F, trows, TF = load()
    print("hands %d  tiles %d" % (len(rows), len(trows)))
    out = ["# O 組：降要降多深，牌要安全到什麼程度", "",
           "手級 %d 筆、牌級 %d 張。CI 為重抽對局的 cluster bootstrap，"
           "B = %d。" % (len(rows), len(trows), B), ""]
    depth_table(out, rows, F)
    tab = ladder_table(out, trows, TF)
    allowed(out, rows, F, tab)
    open("oori_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote oori_tables.md")


if __name__ == "__main__":
    main()
