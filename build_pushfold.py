# -*- coding: utf-8 -*-
"""G group -- 攻防判斷: the push/fold rule in 東場 and how 南場 revises it.

Reads pushfold_events.csv (one row per defender facing an opponent riichi).

Two halves, kept apart on purpose:
  descriptive  -- what threshold do players actually use, and how does it move
  normative    -- what did pushing cost, in points and in final placement

The normative half is CONDITIONAL, not causal: players push when their hand is
good, so "pushers finish higher" is partly selection. Conditioning on shanten
and dora removes the largest part of it but not all, and the tables say so.

Unit of analysis is one defender-hand; CIs are a cluster bootstrap over GAMES.

Rows where the defender had already declared riichi themselves (my_riichi == 1)
are dropped from every behaviour table -- a player in riichi has no choice to
measure. Rows where they never got another discard are dropped too.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240902)

PHASE = ["東場", "南1-2", "南3", "南4以降"]
SH = ["テンパイ", "1シャンテン", "2シャンテン", "3シャンテン以上"]
RANKS = ["1位", "2位", "3位", "4位"]


def phase(k):
    if k <= 3:
        return 0
    if k <= 5:
        return 1
    if k == 6:
        return 2
    return 3


def load():
    rows = []
    fidx = {}
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        st = int(r["shanten"])
        rows.append({
            "f": fidx[f], "k": int(r["kyoku"]), "ph": phase(int(r["kyoku"])),
            "hero": int(r["is_hero"]), "oya": int(r["is_oya"]),
            "rank": int(r["rank"]), "sh": st, "shb": min(st, 3),
            "dora": int(r["dora"]), "open": int(r["open"]),
            "my_riichi": int(r["my_riichi"]), "n_after": int(r["n_after"]),
            "opp_turn": int(r["opp_turn"]),
            "musuji": int(r["n_musuji"]), "gen": int(r["n_gen"]),
            "dealin": int(r["dealin"]), "won": int(r["won"]),
            "delta": int(r["delta"]), "frank": int(r["final_rank"]),
        })
    free = [r for r in rows if r["my_riichi"] != 1 and r["n_after"] > 0]
    print("rows %d  games %d  decision rows %d" % (len(rows), len(fidx),
                                                   len(free)))
    return free, len(fidx)


def boot(num, den):
    F = num.shape[0]
    tn, td = num.sum(0), den.sum(0)
    rate = np.where(td > 0, tn / np.maximum(td, 1), np.nan)
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bn, bd = w @ num, w @ den
    bs = np.where(bd > 0, bn / np.maximum(bd, 1e-9), np.nan)
    return (rate, np.nanpercentile(bs, 2.5, axis=0),
            np.nanpercentile(bs, 97.5, axis=0), td, bs)


def cell(rows, F, G, gfun, vfun, dfun=None):
    num, den = np.zeros((F, G)), np.zeros((F, G))
    for r in rows:
        g = gfun(r)
        if g is None:
            continue
        if dfun is not None and not dfun(r):
            continue
        den[r["f"], g] += 1
        num[r["f"], g] += vfun(r)
    return num, den


def fmt(rate, lo, hi, n, pct=True, dec=2):
    if n < 40 or np.isnan(rate):
        return "—"
    if pct:
        return "%.1f%%<br><sub>[%.1f, %.1f]</sub>" % (rate * 100, lo * 100,
                                                      hi * 100)
    f = "%." + str(dec) + "f"
    return (f + "<br><sub>[" + f + ", " + f + "]</sub>") % (rate, lo, hi)


def by_shanten(out, rows, F, title, vfun, note="", pct=True, dec=2,
               dfun=None):
    """shanten x phase, with each phase tested against the 東場 baseline."""
    G = 4 * 4
    num, den = cell(rows, F, G,
                    lambda r: r["shb"] * 4 + r["ph"], vfun, dfun)
    rate, lo, hi, tot, bs = boot(num, den)
    out.append("### " + title)
    if note:
        out.append("")
        out.append(note)
    out.append("")
    out.append("| 自分の手 | 東場 | 南1-2 | 南3 | 南4以降 |")
    out.append("|---|---|---|---|---|")
    for i, sl in enumerate(SH):
        base = i * 4
        cells = [fmt(rate[base], lo[base], hi[base], tot[base], pct, dec)]
        for p in range(1, 4):
            g = base + p
            if tot[g] < 40:
                cells.append("—")
                continue
            d = bs[:, g] - bs[:, base]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if dlo * dhi > 0 else ""
            u = 100 if pct else 1
            shown = ("%.1f%%" % (rate[g] * 100)) if pct else \
                (("%." + str(dec) + "f") % rate[g])
            cells.append("%s%s%s<br><sub>Δ %+.2f [%+.2f, %+.2f]</sub>"
                         % (mark, shown, mark, (rate[g] - rate[base]) * u,
                            dlo * u, dhi * u))
        out.append("| **%s** | %s |" % (sl, " | ".join(cells)))
    out.append("")
    out.append("樣本數：" + " / ".join(
        "%s %d" % (SH[i], int(den.reshape(F, 4, 4).sum(0)[i].sum()))
        for i in range(4)))
    out.append("　粗體 = 與東場的差 95% bootstrap CI 不含 0。")
    out.append("")


def push_by_rank(out, rows, F):
    """The correction that matters: 押し率 by rank, 東場 vs 南場, per state."""
    out.append("### G3 押し率：名次 × 東場/南場（分手牌狀態）")
    out.append("")
    out.append("| 名次 | テンパイ東場 | テンパイ南場 | Δ | 1シャンテン東場 "
               "| 1シャンテン南場 | Δ |")
    out.append("|---|---|---|---|---|---|---|")
    G = 4 * 2 * 2
    num, den = cell(
        rows, F, G,
        lambda r: (None if r["shb"] > 1 else
                   (r["rank"] - 1) * 4 + r["shb"] * 2 + (1 if r["ph"] else 0)),
        lambda r: 1 if r["musuji"] >= 1 else 0)
    rate, lo, hi, tot, bs = boot(num, den)
    for j in range(4):
        cells = []
        for s in range(2):
            a, b = j * 4 + s * 2, j * 4 + s * 2 + 1
            cells.append(fmt(rate[a], lo[a], hi[a], tot[a]))
            cells.append(fmt(rate[b], lo[b], hi[b], tot[b]))
            if tot[a] < 40 or tot[b] < 40:
                cells.append("—")
                continue
            d = bs[:, b] - bs[:, a]
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if dlo * dhi > 0 else ""
            cells.append("%s%+.1f%s<br><sub>[%+.1f, %+.1f]</sub>"
                         % (mark, (rate[b] - rate[a]) * 100, mark,
                            dlo * 100, dhi * 100))
        out.append("| **%s** | %s |" % (RANKS[j], " | ".join(cells)))
    out.append("")
    out.append("粗體 = 南場與東場的差顯著。")
    out.append("")


def outcome(out, rows, F):
    """Normative half: what pushing actually bought, 東場 vs 南場."""
    out.append("### G5 押した結果：放銃率 / 平均收支 / 平均終局順位")
    out.append("")
    out.append("同一個手牌狀態下，比較「有切無筋」與「完全沒切無筋」。"
               "**這是條件比較不是因果** —— 手好的人才會押，"
               "固定向聽數只吸收掉一部分選擇效應。")
    out.append("")
    out.append("| 狀態 | 場合 | 押/降 | n | 放銃率 | 平均收支 | 平均終局順位 |")
    out.append("|---|---|---|---|---|---|---|")
    for s, sl in ((0, "テンパイ"), (1, "1シャンテン"), (2, "2シャンテン")):
        for ph, pl in ((0, "東場"), (1, "南場")):
            for pu, pl2 in ((1, "押"), (0, "降")):
                sel = [r for r in rows if r["shb"] == s
                       and (r["ph"] > 0) == bool(ph)
                       and (r["musuji"] >= 1) == bool(pu)]
                if len(sel) < 40:
                    continue
                vals = []
                for vf, pc, dc in ((lambda r: r["dealin"], True, 2),
                                   (lambda r: r["delta"], False, 0),
                                   (lambda r: r["frank"], False, 3)):
                    num, den = cell(sel, F, 1, lambda r: 0, vf)
                    rate, lo, hi, tot, _ = boot(num, den)
                    vals.append(fmt(rate[0], lo[0], hi[0], tot[0], pc, dc))
                out.append("| %s | %s | **%s** | %d | %s | %s | %s |"
                           % (sl, pl, pl2, len(sel), vals[0], vals[1],
                              vals[2]))
    out.append("")



def outcome_by_rank(out, rows, F):
    """G5 stratified by standing -- without this the headline is not safe.

    In 南場 the last-place player both pushes far more (G3) and finishes 4th
    far more, for reasons that have nothing to do with the push. That single
    confound could manufacture the whole "pushing costs placement" result, so
    the comparison has to happen inside each rank.
    """
    out.append("### G5b 平均終局順位：押 vs 降，**固定名次**（南場、1-2シャンテン）")
    out.append("")
    out.append("| 名次 | 押 n | 押 平均順位 | 降 n | 降 平均順位 | 差（押-降） |")
    out.append("|---|---|---|---|---|---|")
    for j in range(4):
        sel = [r for r in rows if r["ph"] > 0 and r["rank"] == j + 1
               and r["shb"] in (1, 2)]
        num, den = cell(sel, F, 2,
                        lambda r: 1 if r["musuji"] >= 1 else 0,
                        lambda r: r["frank"])
        rate, lo, hi, tot, bs = boot(num, den)
        if min(tot) < 40:
            continue
        d = bs[:, 1] - bs[:, 0]
        dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
        mark = "**" if dlo * dhi > 0 else ""
        out.append("| **%s** | %d | %s | %d | %s | %s%+.3f%s"
                   "<br><sub>[%+.3f, %+.3f]</sub> |"
                   % (RANKS[j], int(tot[1]),
                      fmt(rate[1], lo[1], hi[1], tot[1], False, 3),
                      int(tot[0]),
                      fmt(rate[0], lo[0], hi[0], tot[0], False, 3),
                      mark, rate[1] - rate[0], mark, dlo, dhi))
    out.append("")
    out.append("順位越小越好，所以**正號代表押比較差**。"
               "粗體 = 95% bootstrap CI 不含 0。")
    out.append("")


def outcome_east_by_rank(out, rows, F):
    out.append("### G5c 同一張表，但看**東場**（對照組）")
    out.append("")
    out.append("| 名次 | 押 n | 押 平均順位 | 降 n | 降 平均順位 | 差（押-降） |")
    out.append("|---|---|---|---|---|---|")
    for j in range(4):
        sel = [r for r in rows if r["ph"] == 0 and r["rank"] == j + 1
               and r["shb"] in (1, 2)]
        num, den = cell(sel, F, 2,
                        lambda r: 1 if r["musuji"] >= 1 else 0,
                        lambda r: r["frank"])
        rate, lo, hi, tot, bs = boot(num, den)
        if min(tot) < 40:
            continue
        d = bs[:, 1] - bs[:, 0]
        dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
        mark = "**" if dlo * dhi > 0 else ""
        out.append("| **%s** | %d | %s | %d | %s | %s%+.3f%s"
                   "<br><sub>[%+.3f, %+.3f]</sub> |"
                   % (RANKS[j], int(tot[1]),
                      fmt(rate[1], lo[1], hi[1], tot[1], False, 3),
                      int(tot[0]),
                      fmt(rate[0], lo[0], hi[0], tot[0], False, 3),
                      mark, rate[1] - rate[0], mark, dlo, dhi))
    out.append("")
    out.append("東場的名次多半還沒定型，這裡若沒有差、南場有差，"
               "才能說是「南場才要修正」而不是「押本來就不好」。")
    out.append("")


def turn_table(out, rows, F):
    out.append("### G6 押し率：對手立直的巡目")
    out.append("")
    BK = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12),
          ("13巡以降", 13, 99)]
    out.append("| 對手立直巡目 | テンパイ東場 | テンパイ南場 | "
               "1シャンテン東場 | 1シャンテン南場 |")
    out.append("|---|---|---|---|---|")
    for nm, a, b in BK:
        cells = []
        for s in range(2):
            for ph in range(2):
                num, den = cell(
                    rows, F, 1,
                    lambda r, s=s, ph=ph, a=a, b=b: 0 if (
                        r["shb"] == s and (1 if r["ph"] else 0) == ph
                        and a <= r["opp_turn"] <= b) else None,
                    lambda r: 1 if r["musuji"] >= 1 else 0)
                rate, lo, hi, tot, _ = boot(num, den)
                cells.append(fmt(rate[0], lo[0], hi[0], tot[0]))
        out.append("| **%s** | %s |" % (nm, " | ".join(cells)))
    out.append("")


def main():
    rows, F = load()
    out = ["# G 組：攻防判斷（押し引き）", "",
           "資料：1,696 場中每一次「對手立直、我還有牌可切」的場面，"
           "共 %d 筆防守者觀測。" % len(rows),
           "已經自己先立直的人被排除（沒有選擇可以測量）。",
           "CI 為重抽 **對局** 的 cluster bootstrap，B = %d。" % B, "",
           "押 = 立直後至少切過一張**無筋**數字牌。"
           "現物、完全筋、字牌都不算押；4-5-6 只有單邊通的片筋算無筋。", ""]

    push = lambda r: 1 if r["musuji"] >= 1 else 0

    by_shanten(out, rows, F, "G1 押し率（東場的基準線，以及南場如何修正）",
               push,
               "這張表就是「攻防判斷」本身：手牌到什麼程度才值得押。")
    by_shanten(out, rows, F, "G2 平均無筋切り枚數",
               lambda r: r["musuji"],
               "押/不押是二元的，這張看**押多深**。", pct=False, dec=2)
    push_by_rank(out, rows, F)
    by_shanten(out, rows, F, "G4 放銃率", lambda r: r["dealin"],
               "行為改變的後果。")
    turn_table(out, rows, F)
    outcome(out, rows, F)
    outcome_by_rank(out, rows, F)
    outcome_east_by_rank(out, rows, F)

    out.append("### G7 ドラ的影響（只看テンパイ）")
    out.append("")
    out.append("| 手上ドラ | 東場押し率 | 南場押し率 |")
    out.append("|---|---|---|")
    for d, dl in ((0, "0 枚"), (1, "1 枚"), (2, "2 枚"), (3, "3 枚以上")):
        cells = []
        for ph in range(2):
            num, den = cell(
                rows, F, 1,
                lambda r, d=d, ph=ph: 0 if (
                    r["shb"] == 0 and (1 if r["ph"] else 0) == ph
                    and min(r["dora"], 3) == d) else None, push)
            rate, lo, hi, tot, _ = boot(num, den)
            cells.append(fmt(rate[0], lo[0], hi[0], tot[0]))
        out.append("| **%s** | %s |" % (dl, " | ".join(cells)))
    out.append("")

    out.append("### G8 樣本玩家 vs 其他三家")
    out.append("")
    out.append("| 狀態 | 場合 | 樣本玩家 | 其他三家 |")
    out.append("|---|---|---|---|")
    hero = [r for r in rows if r["hero"]]
    oth = [r for r in rows if not r["hero"]]
    for s, sl in ((0, "テンパイ"), (1, "1シャンテン"), (2, "2シャンテン")):
        for ph, pl in ((0, "東場"), (1, "南場")):
            vals = []
            for grp in (hero, oth):
                num, den = cell(
                    grp, F, 1,
                    lambda r, s=s, ph=ph: 0 if (
                        r["shb"] == s
                        and (1 if r["ph"] else 0) == ph) else None, push)
                rate, lo, hi, tot, _ = boot(num, den)
                vals.append(fmt(rate[0], lo[0], hi[0], tot[0]))
            out.append("| %s | %s | %s | %s |" % (sl, pl, vals[0], vals[1]))
    out.append("")

    open("pushfold_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote pushfold_tables.md")


if __name__ == "__main__":
    main()
