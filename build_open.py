# -*- coding: utf-8 -*-
"""N group -- 副露: is a called hand worth special defence, and which kind?

Reads open_events.csv, one row per (discard, opponent who has called).

Rates here are **per single opponent per tile**: "if I throw this tile and that
one player has these melds, how often does it come back". That makes them
directly comparable to the riichi ladder in the L group (現物 0.00 / 筋 2.97 /
無筋 9.13 / 字牌 1.52) and to the damaten one in M (0.00 / 2.12 / 5.09 / 0.85).

The three questions asked, in order:
  N3  已知副露寶牌 -- does visible dora in the melds change the risk, the price,
      or only the price?
  N4  染手 -- is the suspect suit actually more dangerous, and do the honours
      come along with it (the C group said they do not, for menzen hands)?
  N5  役滿 -- how often does the table show a real yakuman shape, and what does
      it cost when it lands?

Rows where a riichi is also live are dropped from the danger tables: there the
riichi is the binding threat and the called hand is not what drove the discard.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240907)
DN = {0: "現物（在他河裡）", 1: "筋", 2: "無筋", 3: "字牌"}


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


def pc(rate, bs, n, minn=300):
    if n < minn or np.isnan(rate):
        return "—"
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return "%.2f%%<br><sub>[%.2f, %.2f] n=%d</sub>" % (rate * 100, lo * 100,
                                                       hi * 100, n)


def load():
    rows, fidx = [], {}
    for r in csv.DictReader(open("open_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        rows.append({
            "f": fidx[f], "turn": int(r["turn"]),
            "nm": int(r["n_melds"]), "md": int(r["meld_dora"]),
            "yh": int(r["yakuhai"]), "sn": int(r["suit_n"]),
            "sus": int(r["suspect"]), "dis": int(r["disc_in_suit"]),
            "ym": int(r["yakuman"]), "ten": int(r["tenpai"]),
            "rlive": int(r["riichi_live"]), "dg": int(r["danger"]),
            "insuit": int(r["in_suit"]), "num": int(r["num"]),
            "ron": int(r["ron"]), "val": int(r["ron_ten"]),
            "hidx": r["hidx"], "tgt": r["target"],
            "w": [int(r["w0"]), int(r["w1"]), int(r["w2"]), int(r["wh"])],
            "nnum": int(r["n_num_melds"]), "mask": int(r["msuit_mask"]),
        })
    clean = [r for r in rows if r["rlive"] == 0]
    print("rows %d  games %d  no-riichi rows %d" % (len(rows), len(fidx),
                                                    len(clean)))
    return rows, clean, len(fidx)


def ladder(out, rows, F):
    out.append("### N1 副露家的基準危險度（場上沒有立直）")
    out.append("")
    out.append("每一格 = 對**這一家**切這種牌，被他榮和的機率。")
    out.append("")
    out.append("| 牌 | 對副露家 | 對立直家(L組) | 對默聽家(M組) |")
    out.append("|---|---|---|---|")
    REF = {0: ("0.00%", "0.00%"), 1: ("2.97%", "2.12%"),
           2: ("9.13%", "5.09%"), 3: ("1.52%", "0.85%")}
    for d in (0, 1, 2, 3):
        rate, bs, n = agg(rows, F, lambda r, d=d: r["dg"] == d,
                          lambda r: r["ron"])
        out.append("| **%s** | %s | %s | %s |"
                   % (DN[d], pc(rate, bs, n), REF[d][0], REF[d][1]))
    out.append("")
    out.append("⚠️ 立直/默聽的分母是「三家中有人聽牌時的切牌」，"
               "副露的分母是「對某一位有副露的人切牌」，"
               "而有副露的人不一定聽牌 —— 所以這一欄天生偏低，"
               "要看的是**欄內各列的相對關係**和後面依副露內容的分層。")
    out.append("")
    out.append("#### 他到底聽了沒：依副露數")
    out.append("")
    out.append("| 副露數 | 聽牌率 | 每張無筋放銃率 | 榮和平均打點 |")
    out.append("|---|---|---|---|")
    for nm in (1, 2, 3):
        t, _b, n = agg(rows, F, lambda r, nm=nm: r["nm"] == nm,
                       lambda r: r["ten"])
        rate, bs, n2 = agg(rows, F,
                           lambda r, nm=nm: r["nm"] == nm and r["dg"] == 2,
                           lambda r: r["ron"])
        v, _b2, nv = agg(rows, F,
                         lambda r, nm=nm: r["nm"] == nm and r["ron"] == 1,
                         lambda r: r["val"])
        out.append("| **%d 副露** | %.1f%% | %s | %s |"
                   % (nm, t * 100, pc(rate, bs, n2),
                      "%d" % round(v) if nv >= 30 else "—"))
    out.append("")


def dora(out, rows, F):
    out.append("### N3 副露寶牌：改變的是**打點**，不是命中率")
    out.append("")
    out.append("寶牌含赤ドラ（副露牌的實際牌 id 可還原，赤 5 看得見）。")
    out.append("")
    out.append("| 副露內寶牌 | 佔比 | 聽牌率 | 每張無筋放銃率 | 榮和平均打點 "
               "| **每張無筋期望失点** |")
    out.append("|---|---|---|---|---|---|")
    tot = len(rows)
    for md, nm in ((0, "0 枚"), (1, "1 枚"), (2, "2 枚"), (3, "3 枚以上")):
        def sel(r, md=md):
            return r["md"] == md if md < 3 else r["md"] >= 3
        share = sum(1 for r in rows if sel(r))
        t, _b, _n = agg(rows, F, sel, lambda r: r["ten"])
        rate, bs, n2 = agg(rows, F, lambda r: sel(r) and r["dg"] == 2,
                           lambda r: r["ron"])
        v, _b2, nv = agg(rows, F, lambda r: sel(r) and r["ron"] == 1,
                         lambda r: r["val"])
        exp = rate * v if (nv >= 30 and not np.isnan(rate)) else float("nan")
        out.append("| **%s** | %.1f%% | %.1f%% | %s | %s | %s |"
                   % (nm, 100.0 * share / tot, t * 100, pc(rate, bs, n2),
                      "%d" % round(v) if nv >= 30 else "—",
                      "%d 點" % round(exp) if not np.isnan(exp) else "—"))
    out.append("")


def yakuhai(out, rows, F):
    out.append("### N2 役牌副露")
    out.append("")
    out.append("| 役牌副露數 | 佔比 | 聽牌率 | 每張無筋放銃率 | 榮和平均打點 |")
    out.append("|---|---|---|---|---|")
    tot = len(rows)
    for y, nm in ((0, "0"), (1, "1"), (2, "2 以上")):
        def sel(r, y=y):
            return r["yh"] == y if y < 2 else r["yh"] >= 2
        share = sum(1 for r in rows if sel(r))
        t, _b, _n = agg(rows, F, sel, lambda r: r["ten"])
        rate, bs, n2 = agg(rows, F, lambda r: sel(r) and r["dg"] == 2,
                           lambda r: r["ron"])
        v, _b2, nv = agg(rows, F, lambda r: sel(r) and r["ron"] == 1,
                         lambda r: r["val"])
        out.append("| **%s** | %.1f%% | %.1f%% | %s | %s |"
                   % (nm, 100.0 * share / tot, t * 100, pc(rate, bs, n2),
                      "%d" % round(v) if nv >= 30 else "—"))
    out.append("")


def honitsu(out, rows, F):
    out.append("### N4 染手：該防的到底是哪些牌")
    out.append("")
    out.append("染疑 = **兩個以上含數牌的副露、且全部集中在同一門**。"
               "（只用「副露只出現一門」會把「役牌碰＋一個吃」也算進來，"
               "那是普通手不是染手 —— 那個定義下待牌只有 31% 在該門。）")
    out.append("")
    sus = [r for r in rows if r["nnum"] >= 2 and r["sn"] == 1]
    oth = [r for r in rows if r["nnum"] >= 2 and r["sn"] >= 2]
    out.append("| 對手 | 樣本 | 聽牌率 | 榮和平均打點 |")
    out.append("|---|---|---|---|")
    for nm, g in (("**染疑**（2+副露同一門）", sus),
                  ("對照（2+副露跨門）", oth)):
        t, _b, n = agg(g, F, lambda r: True, lambda r: r["ten"])
        v, _b2, nv = agg(g, F, lambda r: r["ron"] == 1, lambda r: r["val"])
        out.append("| %s | %d | %.1f%% | %s |"
                   % (nm, len(g), t * 100,
                      "%d" % round(v) if nv >= 30 else "—"))
    out.append("")
    out.append("#### 對染疑家，各種牌的放銃率")
    out.append("")
    out.append("| 牌 | 放銃率 | 對照組（跨門副露）|")
    out.append("|---|---|---|")
    CATS = [("該門的牌（無筋）",
             lambda r: r["insuit"] == 1 and r["dg"] == 2),
            ("該門的牌（筋）",
             lambda r: r["insuit"] == 1 and r["dg"] == 1),
            ("其他兩門（無筋）",
             lambda r: r["insuit"] == 0 and r["num"] > 0 and r["dg"] == 2),
            ("字牌", lambda r: r["num"] == 0 and r["dg"] != 0)]
    for nm, f in CATS:
        rate, bs, n = agg(sus, F, f, lambda r: r["ron"])
        r2, b2, n2 = agg(oth, F, f, lambda r: r["ron"])
        out.append("| **%s** | %s | %s |"
                   % (nm, pc(rate, bs, n), pc(r2, b2, n2)))
    out.append("")
    out.append("#### 確認訊號：他自己丟了幾張那一門")
    out.append("")
    out.append("| 他打出該門的張數 | 聽牌率 | 該門無筋放銃率 |")
    out.append("|---|---|---|")
    for lo, hi, nm in ((0, 0, "0 張"), (1, 2, "1-2 張"), (3, 99, "3 張以上")):
        t, _b, n = agg(sus, F, lambda r, lo=lo, hi=hi: lo <= r["dis"] <= hi,
                       lambda r: r["ten"])
        rate, bs, n2 = agg(sus, F,
                           lambda r, lo=lo, hi=hi: (lo <= r["dis"] <= hi
                                                    and r["insuit"] == 1
                                                    and r["dg"] == 2),
                           lambda r: r["ron"])
        out.append("| **%s** | %.1f%% | %s |" % (nm, t * 100, pc(rate, bs, n2)))
    out.append("")



def wait_shape(out, rows, F):
    """What a 染手 hand actually waits on -- free of discard selection.

    The deal-in table below cannot answer this: defenders already avoid the
    suspect suit, so the in-suit tiles that DO get thrown are pre-screened as
    safe, and the rate comes out level with the other suits. The wait set is
    what the hand really wants and nobody gets to select on it.

    One observation per (hand, player): their wait the first time they reached
    tenpai, so a long hand does not get counted many times over.
    """
    seen = {}
    for r in rows:
        if not r["ten"] or sum(r["w"]) == 0:
            continue
        key = (r["f"], r["hidx"], r["tgt"])
        if key in seen:
            continue
        seen[key] = r
    sus = [r for r in seen.values() if r["nnum"] >= 2 and r["sn"] == 1]
    oth = [r for r in seen.values() if r["nnum"] >= 2 and r["sn"] >= 2]
    out.append("#### 染疑家實際在聽什麼（不受切牌選擇影響）")
    out.append("")
    out.append("「副露門」= 他副露裡出現過的門。染疑家只有一門，"
               "對照組有兩門，所以取**每一門的平均佔比**才公平；"
               "若待牌與副露無關，這一欄應該是 1/3 左右。")
    out.append("")
    out.append("| 對手 | 手數 | 每個副露門佔待牌 | 字牌 | 平均待牌種類 |")
    out.append("|---|---|---|---|---|")
    for nm, g in (("**染疑**（2+數牌副露同一門）", sus),
                  ("對照（2+數牌副露跨門）", oth)):
        if len(g) < 50:
            continue
        tot = sum(sum(r["w"]) for r in g)
        share = 0.0
        for r in g:
            suits = [i for i in range(3) if r["mask"] >> i & 1]
            if not suits:
                continue
            share += sum(r["w"][i] for i in suits) / float(len(suits))
        h = sum(r["w"][3] for r in g)
        out.append("| %s | %d | **%.1f%%** | %.1f%% | %.2f |"
                   % (nm, len(g), 100.0 * share / tot, 100.0 * h / tot,
                      tot / len(g)))
    out.append("")
    out.append("#### 訊號其實不在副露，在他的捨牌")
    out.append("")
    out.append("同樣是染疑家，依「他自己打了幾張該門」再分：")
    out.append("")
    out.append("| 染疑家 | 手數 | 該門佔待牌 | 字牌 | **該門+字牌** |")
    out.append("|---|---|---|---|---|")
    for lo, hi, lab in ((0, 0, "**一張該門都沒打**"), (1, 2, "打了 1-2 張"),
                        (3, 99, "打了 3 張以上"), (-1, 99, "全部染疑（平均）")):
        g2 = [r for r in sus if lo <= r["dis"] <= hi] if lo >= 0 else sus
        if len(g2) < 40:
            continue
        tot2 = sum(sum(r["w"]) for r in g2)
        a = sum(r["w"][r["sus"]] for r in g2)
        h2 = sum(r["w"][3] for r in g2)
        out.append("| %s | %d | **%.1f%%** | %.1f%% | **%.1f%%** |"
                   % (lab, len(g2), 100.0 * a / tot2, 100.0 * h2 / tot2,
                      100.0 * (a + h2) / tot2))
    g3 = [r for r in sus if r["nnum"] >= 3]
    if len(g3) >= 40:
        tot3 = sum(sum(r["w"]) for r in g3)
        a3 = sum(r["w"][r["sus"]] for r in g3)
        h3 = sum(r["w"][3] for r in g3)
        out.append("| **3 個數牌副露全同門** | %d | **%.1f%%** | %.1f%% "
                   "| **%.1f%%** |"
                   % (len(g3), 100.0 * a3 / tot3, 100.0 * h3 / tot3,
                      100.0 * (a3 + h3) / tot3))
    out.append("")
    out.append("隨機基準：該門約 29%，字牌約 10%。"
               "**副露本身幾乎沒有訊息（35% vs 29%）；"
               "訊息全在「他有沒有把那一門丟出來」。** "
               "這跟 C 組在門前立直手上得到的結論一致 —— "
               "有價值的是捨牌，不是牌型。")
    out.append("")


def yakuman(out, rows, F):
    out.append("### N5 役滿型")
    out.append("")
    ym = [r for r in rows if r["ym"] == 1]
    out.append("**先講結論：全 corpus 17,890 局裡役滿只出現 14 次"
               "（每 1,278 局一次、每 121 場半莊一次），其中只有 4 次是榮和 "
               "—— 平均每 424 場半莊才會放銃一次役滿。**"
               "為它調整常規打法在期望值上幾乎沒有意義。")
    out.append("")
    out.append("下表的「役滿型」是**牌面看起來像**役滿的副露，"
               "不是真的役滿；它的平均打點只有滿貫級，"
               "說明這個牌型絕大多數最後是役牌+寶牌的大手而非役滿。")
    out.append("")
    out.append("役滿型 = 2 個以上三元牌刻子 / 3 個以上風牌刻子 / "
               "副露全是字牌。全 corpus 出現 **%d** 次（人×切牌），"
               "佔副露場面的 %.2f%%。" % (len(ym), 100.0 * len(ym) / len(rows)))
    out.append("")
    if len(ym) >= 300:
        t, _b, n = agg(ym, F, lambda r: True, lambda r: r["ten"])
        rate, bs, n2 = agg(ym, F, lambda r: r["dg"] == 2, lambda r: r["ron"])
        v, _b2, nv = agg(ym, F, lambda r: r["ron"] == 1, lambda r: r["val"])
        out.append("| 指標 | 役滿型 | 一般副露 |")
        out.append("|---|---|---|")
        t0, _b3, _n = agg(rows, F, lambda r: r["ym"] == 0, lambda r: r["ten"])
        r0, b0, n0 = agg(rows, F,
                         lambda r: r["ym"] == 0 and r["dg"] == 2,
                         lambda r: r["ron"])
        v0, _b4, nv0 = agg(rows, F,
                           lambda r: r["ym"] == 0 and r["ron"] == 1,
                           lambda r: r["val"])
        out.append("| 聽牌率 | %.1f%% | %.1f%% |" % (t * 100, t0 * 100))
        out.append("| 每張無筋放銃率 | %s | %s |"
                   % (pc(rate, bs, n2), pc(r0, b0, n0)))
        out.append("| 榮和平均打點 | %s | %s |"
                   % ("%d" % round(v) if nv >= 30 else "—",
                      "%d" % round(v0) if nv0 >= 30 else "—"))
        out.append("")
    else:
        out.append("樣本太少，無法給出可靠的危險度估計 —— "
                   "**這本身就是答案**：役滿型稀有到不值得為它調整常規打法。")
        out.append("")


def main():
    _all, rows, F = load()
    out = ["# N 組：副露威脅 —— 染手、役滿、副露寶牌", "",
           "資料：%d 筆「切牌 × 有副露的對手」配對（已排除場上有立直的情況）。"
           % len(rows),
           "CI 為重抽對局的 cluster bootstrap，B = %d。" % B, ""]
    ladder(out, rows, F)
    yakuhai(out, rows, F)
    dora(out, rows, F)
    honitsu(out, rows, F)
    wait_shape(out, rows, F)
    yakuman(out, rows, F)
    open("open_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote open_tables.md")


if __name__ == "__main__":
    main()
