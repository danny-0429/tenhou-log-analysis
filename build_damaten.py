# -*- coding: utf-8 -*-
"""M group -- 默聽 (damaten): the unannounced threat, and when it is worth respecting.

Reads damaten_events.csv (one row per discard, with who was silently tenpai).

Three things have to be separated, and conflating them is the whole difficulty:
  * how OFTEN a damaten exists          -- M1, the prior
  * how dangerous a tile is GIVEN one   -- M3, the conditional
  * what you can actually SEE           -- M4, the tell

A defender never observes M1 or M3 directly. What they see is a discard
pattern, so the usable number is M5 = P(tenpai | tell) x P(deal-in | tenpai),
which is the only one comparable to the riichi ladder in the L/O groups.

Rows where a riichi is live are excluded from the danger tables: there the
riichi dominates the decision and the damaten risk is not the binding one.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240906)

DN = {0: "現物（在他河裡）", 1: "筋", 2: "無筋", 3: "字牌"}
TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12),
      ("13巡以降", 13, 99)]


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


def pct(rate, bs, n, minn=200):
    if n < minn or np.isnan(rate):
        return "—"
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return "%.2f%%<br><sub>[%.2f, %.2f] n=%d</sub>" % (rate * 100, lo * 100,
                                                       hi * 100, n)


def load():
    rows, fidx = [], {}
    for r in csv.DictReader(open("damaten_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        rows.append({
            "f": fidx[f], "turn": int(r["turn"]), "seat": int(r["seat"]),
            "hero": int(r["is_hero"]),
            "ten_self": int(r["tenpai_self"]), "menzen": int(r["menzen_self"]),
            "riichi_self": int(r["riichi_self"]), "streak": int(r["streak"]),
            "tedashi": int(r["tedashi"]), "n_dama": int(r["n_dama"]),
            "n_open": int(r["n_open_ten"]), "rlive": int(r["riichi_live"]),
            "dg": int(r["dama_danger"]), "num": int(r["num"]),
            "ron": int(r["ron"]), "ten": int(r["ron_ten"]),
            "kind": r["ron_kind"],
        })
    return rows, len(fidx)


def prevalence(out, rows, F):
    out.append("### M1 威脅有多常在：每一巡有沒有人默聽")
    out.append("")
    out.append("| 巡目 | 至少一家**默聽** | 至少一家立直 | 至少一家副露聽牌 |")
    out.append("|---|---|---|---|")
    for t in range(1, 17):
        cells = []
        for key in ("n_dama", "rlive", "n_open"):
            rate, bs, n = agg(rows, F,
                              lambda r, t=t: r["turn"] == t,
                              lambda r, k=key: 1 if r[k] >= 1 else 0)
            cells.append("%.1f%%" % (rate * 100) if n >= 200 else "—")
        n = sum(1 for r in rows if r["turn"] == t)
        out.append("| %d | %s | %s | %s |" % (t, cells[0], cells[1], cells[2]))
    out.append("")
    out.append("這是**從一個切牌者的角度**看出去：其他三家裡有沒有人已經默聽。")
    out.append("")


def sources(out, rows, F):
    out.append("### M2 放銃都放給了誰")
    out.append("")
    tot = sum(1 for r in rows if r["ron"])
    out.append("| 和了型態 | 放銃次數 | 佔比 | 平均打點 |")
    out.append("|---|---|---|---|")
    for k, nm in (("riichi", "立直"), ("dama", "默聽（門前無立直）"),
                  ("open", "副露")):
        sel = [r for r in rows if r["ron"] and r["kind"] == k]
        if not sel:
            continue
        out.append("| **%s** | %d | %.1f%% | %d |"
                   % (nm, len(sel), 100.0 * len(sel) / tot,
                      round(sum(r["ten"] for r in sel) / len(sel))))
    out.append("")


def danger(out, rows, F):
    """Per-tile risk vs damaten, with no riichi on the table to confound it."""
    sel = [r for r in rows if r["rlive"] == 0 and r["n_dama"] >= 1]
    out.append("### M3 對默聽的牌別放銃率（場上沒有立直時）")
    out.append("")
    out.append("分母：場上沒有立直、且**至少一家默聽**時切出的牌，共 %d 張。"
               % len(sel))
    out.append("")
    out.append("| 牌 | 全部 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * (len(TB) + 1))
    for d in (0, 1, 2, 3):
        cells = []
        rate, bs, n = agg(sel, F, lambda r, d=d: r["dg"] == d,
                          lambda r: 1 if r["kind"] == "dama" else 0)
        cells.append(pct(rate, bs, n))
        for _nm, a, b in TB:
            rate, bs, n = agg(sel, F,
                              lambda r, d=d, a=a, b=b: (r["dg"] == d
                                                        and a <= r["turn"] <= b),
                              lambda r: 1 if r["kind"] == "dama" else 0)
            cells.append(pct(rate, bs, n))
        out.append("| **%s** | %s |" % (DN[d], " | ".join(cells)))
    out.append("")
    out.append("⚠️ 默聽家**只對自己河裡的牌永久振聽**。"
               "立直家對每一張通過的牌都永久振聽，安全牌會一路累積；"
               "默聽家不會 —— 這一巡通過的牌，下一巡又活過來了。"
               "所以「現物」對默聽只有他自己打過的牌算數，"
               "而「筋」的推論基礎也弱得多。")
    out.append("")
    out.append("#### 對照：同樣的牌對立直家（L 組）")
    out.append("")
    out.append("| | 現物 | 筋 | 無筋 | 字牌 |")
    out.append("|---|---|---|---|---|")
    vals = []
    for d in (0, 1, 2, 3):
        rate, _bs, n = agg(sel, F, lambda r, d=d: r["dg"] == d,
                           lambda r: 1 if r["kind"] == "dama" else 0)
        vals.append("%.2f%%" % (rate * 100) if n >= 200 else "—")
    out.append("| **對默聽** | %s |" % " | ".join(vals))
    out.append("| **對立直** | 0.00% | 2.97% | 9.13% | 1.52% |")
    out.append("")


def tell(out, rows, F):
    """P(menzen tenpai) given what an opponent can actually see."""
    out.append("### M4 訊號：連續摸切幾巡 = 已經聽牌了？")
    out.append("")
    out.append("每一列是「這個人門前、目前連續摸切了 k 巡」，"
               "格內是他**其實已經聽牌**的機率。"
               "這是把牌譜裡的真相拿來校準你在桌上看得到的東西。")
    out.append("")
    men = [r for r in rows if r["menzen"] and not r["riichi_self"]]
    out.append("| 連續摸切 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for k in (0, 1, 2, 3, 4):
        cells = []
        for _nm, a, b in TB:
            rate, bs, n = agg(men, F,
                              lambda r, k=k, a=a, b=b: (
                                  (r["streak"] == k if k < 4
                                   else r["streak"] >= 4)
                                  and a <= r["turn"] <= b),
                              lambda r: r["ten_self"])
            cells.append("%.1f%%<br><sub>n=%d</sub>" % (rate * 100, n)
                         if n >= 200 else "—")
        out.append("| **%s** | %s |"
                   % ("%d 巡" % k if k < 4 else "4 巡以上", " | ".join(cells)))
    out.append("")
    out.append("#### 另一個訊號：這一張是手切還是摸切")
    out.append("")
    out.append("| | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for td, nm in ((1, "手切"), (0, "摸切")):
        cells = []
        for _n2, a, b in TB:
            rate, bs, n = agg(men, F,
                              lambda r, td=td, a=a, b=b: (r["tedashi"] == td
                                                          and a <= r["turn"] <= b),
                              lambda r: r["ten_self"])
            cells.append("%.1f%%<br><sub>n=%d</sub>" % (rate * 100, n)
                         if n >= 200 else "—")
        out.append("| **%s** | %s |" % (nm, " | ".join(cells)))
    out.append("")


def combined(out, rows, F):
    """The only number a defender can act on: risk given the visible tell."""
    out.append("### M5 你實際面對的風險：訊號 × 條件危險度")
    out.append("")
    men = [r for r in rows if r["menzen"] and not r["riichi_self"]]
    sel = [r for r in rows if r["rlive"] == 0 and r["n_dama"] >= 1]
    # the conditional musuji rate must be taken at the SAME turn, not pooled:
    # it runs 2.99% early to 6.44% late, so a pooled figure understates the
    # late cells by a third
    musT = {}
    for nm, a, b in TB:
        rate, _b, _n = agg(sel, F,
                           lambda r, a=a, b=b: (r["dg"] == 2
                                                and a <= r["turn"] <= b),
                           lambda r: 1 if r["kind"] == "dama" else 0)
        musT[nm] = rate
    out.append("對某一家切一張無筋的實際放銃率 = "
               "P(他聽牌 | 你看到的訊號) × 該巡目的無筋條件放銃率"
               "（%s）。"
               % " / ".join("%s %.2f%%" % (nm, musT[nm] * 100)
                            for nm, _a, _b in TB))
    out.append("")
    out.append("| 對手狀態 | " + " | ".join(t[0] for t in TB) + " |")
    out.append("|---|" + "---|" * len(TB))
    for k, nm in ((0, "剛手切過（連續摸切 0 巡）"), (2, "連續摸切 2 巡"),
                  (4, "連續摸切 4 巡以上")):
        cells = []
        for _n2, a, b in TB:
            rate, _bs, n = agg(men, F,
                               lambda r, k=k, a=a, b=b: (
                                   (r["streak"] == k if k < 4
                                    else r["streak"] >= 4)
                                   and a <= r["turn"] <= b),
                               lambda r: r["ten_self"])
            cells.append("%.2f%%" % (rate * musT[_n2] * 100)
                         if n >= 200 else "—")
        out.append("| **%s** | %s |" % (nm, " | ".join(cells)))
    out.append("")
    out.append("拿這些數字跟 O 組的基準尺比：對立直家切一張完全筋是 **3.0%**。"
               "上表只要低於 3%，這張牌對這個默聽家就比「對立直切筋」還安全。")
    out.append("")


def main():
    rows, F = load()
    print("rows %d  games %d" % (len(rows), F))
    out = ["# M 組：默聽（黙聴）—— 什麼時候該防看不見的聽牌", "",
           "資料：全部 %d 次切牌，每一次都重建了四家手牌並判定聽牌狀態。" % len(rows),
           "CI 為重抽對局的 cluster bootstrap，B = %d。" % B, ""]
    prevalence(out, rows, F)
    sources(out, rows, F)
    danger(out, rows, F)
    tell(out, rows, F)
    combined(out, rows, F)
    open("damaten_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote damaten_tables.md")


if __name__ == "__main__":
    main()
