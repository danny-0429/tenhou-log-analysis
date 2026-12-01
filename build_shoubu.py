# -*- coding: utf-8 -*-
"""F group -- 勝負手判斷: where in the game do players start pushing?

Reads hand_events.csv (every player-hand, the denominator) and joins wait
shape from riichi_events.csv on (file, hidx, seat).

The question this answers is "does the shift happen at 南3, at 南4, or does
南場 as a whole already look different from 東場".  Because the answer depends
completely on standing, every behaviour table is round x rank; the marginal
round table averages a leader folding against a last-place player shoving and
mostly cancels out.

Independence: hands inside one game share the same four players and the same
score history, so every CI here comes from a cluster bootstrap that resamples
the 1,696 GAMES, not the 71,560 player-hands.

Caveat kept in the output: in 東1 everyone is on 25000, so "rank" there is a
seat-order tie-break and carries no information.  東1 rank rows are noise by
construction and are excluded from the baseline.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240901)

ROUNDS = ["東1", "東2", "東3", "東4", "南1", "南2", "南3", "南4以降"]
PHASE = ["東場", "南1-2", "南3", "南4以降"]
RANKS = ["1位", "2位", "3位", "4位"]


def rnd(k):
    return min(k, 7)


def phase(k):
    if k <= 3:
        return 0
    if k <= 5:
        return 1
    if k == 6:
        return 2
    return 3


def good(waits_s, wn):
    k = len(waits_s.split())
    if k >= 3:
        return True
    return k == 2 and wn >= 6


def load():
    shape = {}
    for r in csv.DictReader(open("riichi_events.csv", encoding="utf-8")):
        shape[(r["file"], r["kyoku"], r["who"])] = good(r["waits"],
                                                        int(r["wait_n_self"]))
    rows = []
    fidx = {}
    miss = 0
    for r in csv.DictReader(open("hand_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        ten = [int(x) for x in r["ten_all"].split(",")]
        me = int(r["ten"])
        rank = int(r["rank"])
        above = sorted(ten, reverse=True)[rank - 2] if rank > 1 else me
        d = {
            "f": fidx[f],
            "k": int(r["kyoku"]),
            "seat": int(r["seat"]),
            "hero": int(r["is_hero"]),
            "oya": int(r["is_oya"]),
            "rank": rank,
            "need": (above - me) * 100,
            "riichi": int(r["riichi"]),
            "rturn": int(r["riichi_turn"]),
            "rorder": int(r["riichi_order"]),
            "nr": int(r["n_riichi"]),
            "opened": int(r["opened"]),
            "won": int(r["won"]),
            "dealin": int(r["dealin"]),
            "delta": int(r["delta"]) * 100,
        }
        if d["riichi"]:
            key = (f, r["hidx"], r["seat"])
            if key in shape:
                d["good"] = shape[key]
            else:
                d["good"] = None
                miss += 1
        else:
            d["good"] = None
        rows.append(d)
    print("player-hands %d   games %d   riichi unmatched %d"
          % (len(rows), len(fidx), miss))
    return rows, len(fidx)


def boot(num, den):
    """num/den are (F, G) per-game sums. Returns rate, lo, hi per group."""
    F = num.shape[0]
    tot_n, tot_d = num.sum(0), den.sum(0)
    rate = np.where(tot_d > 0, tot_n / np.maximum(tot_d, 1), np.nan)
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bn, bd = w @ num, w @ den
    bs = np.where(bd > 0, bn / np.maximum(bd, 1e-9), np.nan)
    lo = np.nanpercentile(bs, 2.5, axis=0)
    hi = np.nanpercentile(bs, 97.5, axis=0)
    return rate, lo, hi, tot_d, bs


def cell(rows, F, G, gfun, nfun, dfun):
    num = np.zeros((F, G))
    den = np.zeros((F, G))
    for r in rows:
        g = gfun(r)
        if g is None:
            continue
        if not dfun(r):
            continue
        den[r["f"], g] += 1
        num[r["f"], g] += nfun(r)
    return num, den


def fmt(rate, lo, hi, n, pct=True):
    if n == 0 or np.isnan(rate):
        return "—"
    if pct:
        return "%.1f%%<br><sub>[%.1f, %.1f]</sub>" % (rate * 100, lo * 100,
                                                      hi * 100)
    return "%.2f<br><sub>[%.2f, %.2f]</sub>" % (rate, lo, hi)


def grid(out, rows, F, title, nfun, dfun, note="", pct=True, minn=80):
    """One round x rank table for a single behaviour."""
    G = len(ROUNDS) * 4

    def gfun(r):
        return rnd(r["k"]) * 4 + (r["rank"] - 1)
    num, den = cell(rows, F, G, gfun, nfun, dfun)
    rate, lo, hi, tot, _ = boot(num, den)
    out.append("### " + title)
    if note:
        out.append("")
        out.append(note)
    out.append("")
    out.append("| 局 | " + " | ".join(RANKS) + " | 全體 |")
    out.append("|---|" + "---|" * 5)
    mnum = num.reshape(F, len(ROUNDS), 4).sum(2)
    mden = den.reshape(F, len(ROUNDS), 4).sum(2)
    mr, mlo, mhi, mtot, _ = boot(mnum, mden)
    for i, rl in enumerate(ROUNDS):
        cells = []
        for j in range(4):
            g = i * 4 + j
            cells.append(fmt(rate[g], lo[g], hi[g],
                             tot[g] if tot[g] >= minn else 0, pct))
        out.append("| **%s** | %s | %s |"
                   % (rl, " | ".join(cells),
                      fmt(mr[i], mlo[i], mhi[i], mtot[i], pct)))
    out.append("")
    out.append("樣本數（人×局）：" + " / ".join(
        "%s %d" % (ROUNDS[i], int(mden.sum(0)[i])) for i in range(len(ROUNDS))))
    out.append("")
    return num, den


def contrast(out, rows, F, title, nfun, dfun, pct=True):
    """東場 baseline vs 南1-2 / 南3 / 南4以降, separately per rank.

    東1 is dropped from the baseline: everyone is on 25000 there so rank is a
    tie-break, not a standing.
    """
    G = 4 * 4

    def gfun(r):
        if r["k"] == 0:
            return None
        return phase(r["k"]) * 4 + (r["rank"] - 1)
    num, den = cell(rows, F, G, gfun, nfun, dfun)
    rate, lo, hi, tot, bs = boot(num, den)
    out.append("### " + title)
    out.append("")
    out.append("| 名次 | 東場（東2-4，基準） | 南1-2 | 南3 | 南4以降 |")
    out.append("|---|---|---|---|---|")
    for j in range(4):
        base = j
        cells = [fmt(rate[base], lo[base], hi[base], tot[base], pct)]
        for p in range(1, 4):
            g = p * 4 + j
            if tot[g] < 80:
                cells.append("—")
                continue
            d = bs[:, g] - bs[:, base]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if dlo * dhi > 0 else ""
            unit = 100 if pct else 1
            shown = ("%.1f%%" % (rate[g] * 100)) if pct else ("%.2f"
                                                              % rate[g])
            cells.append("%s%s%s<br><sub>Δ %+.1f [%+.1f, %+.1f]</sub>"
                         % (mark, shown, mark, (rate[g] - rate[base]) * unit,
                            dlo * unit, dhi * unit))
        out.append("| **%s** | %s |" % (RANKS[j], " | ".join(cells)))
    out.append("")
    out.append("粗體 = 與東場基準的差異 95% bootstrap CI 不含 0。")
    out.append("")



def stepwise(out, rows, F, title, nfun, dfun, only=None, pct=True):
    """Adjacent-step tests: each phase against the PREVIOUS one.

    contrast() only asks "is this different from 東場", which cannot separate
    "the shift happened at 南3" from "it happened at 南1 and merely persisted".
    This asks where the jump actually is.
    """
    G = 4 * 4

    def gfun(r):
        if r["k"] == 0:
            return None
        if only is not None and r["oya"] != only:
            return None
        return phase(r["k"]) * 4 + (r["rank"] - 1)
    num, den = cell(rows, F, G, gfun, nfun, dfun)
    rate, lo, hi, tot, bs = boot(num, den)
    out.append("### " + title)
    out.append("")
    out.append("| 名次 | 東2-4 | 南1-2 vs 東場 | 南3 vs 南1-2 | 南4以降 vs 南3 |")
    out.append("|---|---|---|---|---|")
    for j in range(4):
        cells = [fmt(rate[j], lo[j], hi[j], tot[j], pct)]
        for p in range(1, 4):
            g, gp = p * 4 + j, (p - 1) * 4 + j
            if tot[g] < 80 or tot[gp] < 80:
                cells.append("—")
                continue
            d = bs[:, g] - bs[:, gp]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if dlo * dhi > 0 else ""
            u = 100 if pct else 1
            cells.append("%s%+.1f%s<br><sub>[%+.1f, %+.1f]</sub>"
                         % (mark, (rate[g] - rate[gp]) * u, mark,
                            dlo * u, dhi * u))
        out.append("| **%s** | %s |" % (RANKS[j], " | ".join(cells)))
    out.append("")
    out.append("每格是**與左邊那一欄的差**（百分點），"
               "粗體 = 95% bootstrap CI 不含 0。"
               "差異出現在哪一欄，轉折就在那裡。")
    out.append("")


def oorasu(out, rows, F):
    """南4以降 only, by rank x how far behind the player directly above."""
    BUCK = ["領先（1位）", "差 ≤2900", "3000-7900", "8000-11900", "12000+"]

    def bucket(r):
        if r["rank"] == 1:
            return 0
        n = r["need"]
        if n <= 2900:
            return 1
        if n <= 7900:
            return 2
        if n <= 11900:
            return 3
        return 4

    def gfun(r):
        if r["k"] < 7:
            return None
        return bucket(r)
    G = 5
    out.append("### F5 南4以降：與上一名的分差")
    out.append("")
    specs = [("立直率", lambda r: r["riichi"], lambda r: True, True),
             ("副露率", lambda r: r["opened"], lambda r: True, True),
             ("愚形立直率", lambda r: r["good"] is False,
              lambda r: r["good"] is not None, True),
             ("追立直率", lambda r: r["rorder"] >= 2,
              lambda r: r["nr"] >= 1 and r["rorder"] != 1, True),
             ("放銃率", lambda r: r["dealin"], lambda r: True, True)]
    out.append("| 狀況 | " + " | ".join(BUCK) + " |")
    out.append("|---|" + "---|" * G)
    ns = None
    for name, nf, df, pc in specs:
        num, den = cell(rows, F, G, gfun, nf, df)
        rate, lo, hi, tot, _ = boot(num, den)
        if ns is None:
            ns = tot
        out.append("| **%s** | %s |" % (name, " | ".join(
            fmt(rate[g], lo[g], hi[g], tot[g] if tot[g] >= 80 else 0, pc)
            for g in range(G))))
    out.append("")
    out.append("樣本數：" + " / ".join("%s %d" % (BUCK[i], int(ns[i]))
                                      for i in range(G)))
    out.append("")



def dealer_split(out, rows, F):
    """南4以降 riichi rate, rank x dealer.

    F15 (child-only) diverged from F12 for 4位, which is not noise: an オーラス
    dealer sitting last MUST keep winning to extend the game at all, so 親 and
    子 face completely different incentives in the same seat-and-rank cell.
    """
    out.append("### F16 南4以降：親 vs 子的立直率")
    out.append("")
    out.append("| 名次 | 親 | 子 |")
    out.append("|---|---|---|")
    for j in range(4):
        cells = []
        for oy in (1, 0):
            num, den = cell(
                rows, F, 1,
                lambda r, o=oy, jj=j: 0 if (r["k"] >= 7 and r["oya"] == o
                                            and r["rank"] == jj + 1) else None,
                lambda r: r["riichi"], lambda r: True)
            rate, lo, hi, tot, _ = boot(num, den)
            cells.append(fmt(rate[0], lo[0], hi[0], tot[0])
                         + "<br><sub>n=%d</sub>" % int(tot[0]))
        out.append("| **%s** | %s | %s |" % (RANKS[j], cells[0], cells[1]))
    out.append("")
    out.append("オーラス的親不連莊就沒有下一局，所以親、子在同一個名次下"
               "面對的是完全不同的問題。1位是唯一沒差的 —— 領先者無論親子"
               "都想結束比賽。")
    out.append("")


def third_gap(out, rows, F):
    """Why 3位 breaks exactly at 南4: the gap only starts to matter there."""
    BK = [("追2位 <4000", 0, 3900), ("4000-7900", 4000, 7900),
          ("8000+", 8000, 10 ** 9)]
    out.append("### F17 3位的立直率：南3 與 南4 對「追2位分差」的敏感度")
    out.append("")
    out.append("| 局 | " + " | ".join(b[0] for b in BK) + " |")
    out.append("|---|" + "---|" * len(BK))
    for k, lab in ((6, "南3"), (7, "南4以降")):
        cells = []
        for _nm, lo_, hi_ in BK:
            num, den = cell(
                rows, F, 1,
                lambda r, kk=k, a=lo_, b=hi_: 0 if (
                    (r["k"] == kk if kk == 6 else r["k"] >= 7)
                    and r["rank"] == 3 and a <= r["need"] <= b) else None,
                lambda r: r["riichi"], lambda r: True)
            rate, lo, hi, tot, _ = boot(num, den)
            cells.append(fmt(rate[0], lo[0], hi[0], tot[0])
                         + "<br><sub>n=%d</sub>" % int(tot[0]))
        out.append("| **%s** | %s |" % (lab, " | ".join(cells)))
    out.append("")
    out.append("南3 的三格幾乎一樣（分差不影響行為），南4 才開始隨分差變化 —— "
               "3位在南3還在打「普通麻將」，到南4才切換成計算模式。")
    out.append("")


def main():
    rows, F = load()
    out = ["# F 組：勝負手判斷（局數 × 名次）", "",
           "資料：1,696 場半莊、17,890 個局、71,560 個「人×局」觀測。",
           "所有 CI 皆為重抽 **對局**（而非人×局）的 cluster bootstrap，"
           "B = %d。" % B, "",
           "注意：東1 四家都是 25000 點，那裡的「名次」只是座次 tie-break，"
           "不帶資訊；顯著性比較的基準因此取東2-4。", ""]

    allr = lambda r: True
    riichi_only = lambda r: r["good"] is not None
    chase_den = lambda r: r["nr"] >= 1 and r["rorder"] != 1

    grid(out, rows, F, "F1 立直率",
         lambda r: r["riichi"], allr,
         "最直接的攻擊意願指標。分母是每個人的每一局。")
    grid(out, rows, F, "F2 愚形立直率（立直手當中愚形的佔比）",
         lambda r: r["good"] is False, riichi_only,
         "分母只有立直手。愚形也照立 = 把不夠好的手當勝負手。")
    grid(out, rows, F, "F3 追立直率",
         lambda r: r["rorder"] >= 2, chase_den,
         "分母：本局已經有別人先立直、而且自己不是第一家的人×局。"
         "別人先宣言了還敢跟 —— 最乾淨的「押 vs 降」指標。")
    grid(out, rows, F, "F4 副露率",
         lambda r: r["opened"], allr,
         "副露有兩種相反的動機（搶速度 / 湊打點），要跟立直率一起看。")
    grid(out, rows, F, "F6 放銃率",
         lambda r: r["dealin"], allr,
         "行為改變的後果。")
    grid(out, rows, F, "F7 平均立直巡目",
         lambda r: r["rturn"], lambda r: r["riichi"] == 1,
         "越晚才立直，代表越晚仍不放棄。", pct=False)

    out.append("---")
    out.append("")
    out.append("## 顯著性：南場是從哪一局開始不一樣的")
    out.append("")
    contrast(out, rows, F, "F8 立直率 vs 東場基準",
             lambda r: r["riichi"], allr)
    contrast(out, rows, F, "F9 愚形立直率 vs 東場基準",
             lambda r: r["good"] is False, riichi_only)
    contrast(out, rows, F, "F10 追立直率 vs 東場基準",
             lambda r: r["rorder"] >= 2, chase_den)
    contrast(out, rows, F, "F11 副露率 vs 東場基準",
             lambda r: r["opened"], allr)

    out.append("---")
    out.append("")
    out.append("## 轉折點：每一階段與「前一階段」相比")
    out.append("")
    stepwise(out, rows, F, "F12 立直率（逐段比較）",
             lambda r: r["riichi"], allr)
    stepwise(out, rows, F, "F13 追立直率（逐段比較）",
             lambda r: r["rorder"] >= 2, chase_den)
    stepwise(out, rows, F, "F14 副露率（逐段比較）",
             lambda r: r["opened"], allr)
    stepwise(out, rows, F, "F15 立直率（逐段比較，**只看子**）",
             lambda r: r["riichi"], allr, only=0)
    out.append("F15 是穩健性檢查：親的立直率本來就跟子不同，"
               "而且連莊會讓親和名次相關，排除親之後結論若不變，"
               "上面的型態就不是親家分布造成的。")
    out.append("")

    out.append("---")
    out.append("")
    oorasu(out, rows, F)

    dealer_split(out, rows, F)
    third_gap(out, rows, F)

    out.append("---")
    out.append("")
    out.append("## 樣本玩家自己 vs 其他三家")
    out.append("")
    hero = [r for r in rows if r["hero"]]
    oth = [r for r in rows if not r["hero"]]
    out.append("| 指標 | 場合 | 樣本玩家 | 其他三家 |")
    out.append("|---|---|---|---|")
    specs = [("立直率", lambda r: r["riichi"], allr),
             ("愚形立直率", lambda r: r["good"] is False, riichi_only),
             ("追立直率", lambda r: r["rorder"] >= 2, chase_den),
             ("副露率", lambda r: r["opened"], allr)]
    for name, nf, df in specs:
        for pl, plname in ((0, "東場"), (3, "南4以降")):
            vals = []
            for grp in (hero, oth):
                num, den = cell(grp, F, 1,
                                lambda r: 0 if phase(r["k"]) == pl else None,
                                nf, df)
                rate, lo, hi, tot, _ = boot(num, den)
                vals.append(fmt(rate[0], lo[0], hi[0], tot[0]))
            out.append("| %s | %s | %s | %s |" % (name, plname, vals[0],
                                                  vals[1]))
    out.append("")

    open("shoubu_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote shoubu_tables.md")


if __name__ == "__main__":
    main()
