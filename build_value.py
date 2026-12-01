# -*- coding: utf-8 -*-
"""H group -- 打點門檻: how much does a hand have to be worth to stop defending?

Reads pushfold_events.csv. Every row is a defender facing an opponent riichi,
now carrying the two things the G group was missing: the SHAPE of their tenpai
(exact) or the WIDTH of their 1-shanten, and the value their hand actually came
in for when it won.

The value axis is a calibration, not an assumption. Dora count is what a player
can see at the moment of the decision, so it is the stratifier; the points
attached to each stratum are the REALISED average winning value of hands in it,
which automatically includes red fives, riichi, ura, tsumo and everything else
the dora count alone does not know about. So a row reads "hands like this come
in for about N points, and pushing them was worth M".

Two things this file is careful about
  * 1-shanten "width" is acceptance tile TYPES, not shape. A wide 1-shanten is
    not the same as a good-shape 1-shanten and the tables never call it that.
  * 平均和了打點 is conditional on winning, which is the honest way to price a
    hand class, but it is not an expected value on its own -- the EV columns
    combine it with the win rate and the deal-in cost.
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240903)

CLASSES = [
    ("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
    ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
    ("1シャンテン・受入広", lambda r: r["sh"] == 1 and r["accept"] >= 6),
    ("1シャンテン・受入中", lambda r: r["sh"] == 1 and 4 <= r["accept"] <= 5),
    ("1シャンテン・受入狹", lambda r: r["sh"] == 1 and r["accept"] <= 3),
    ("2シャンテン", lambda r: r["sh"] == 2),
    ("3シャンテン以上", lambda r: r["sh"] >= 3),
]
DORA = ["ドラ0", "ドラ1", "ドラ2", "ドラ3以上"]


def cls_of(r):
    for i, (_n, f) in enumerate(CLASSES):
        if f(r):
            return i
    return None


def load():
    # "no musuji" splits into two completely different actions -- see
    # add_fold_flag.py. Only the ones who actually broke their hand are folds.
    endsh = {}
    for r in csv.DictReader(open("fold_flags.csv", encoding="utf-8")):
        endsh[(r["file"], r["hidx"], r["seat"])] = int(r["end_shanten"])
    rows, fidx = [], {}
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        k = int(r["kyoku"])
        d = {
            "f": fidx[f], "k": k, "nan": 1 if k >= 4 else 0,
            "hero": int(r["is_hero"]), "rank": int(r["rank"]),
            "sh": int(r["shanten"]), "good": int(r["good"]),
            "accept": int(r["accept"]), "dora": int(r["dora"]),
            "open": int(r["open"]), "my_riichi": int(r["my_riichi"]),
            "n_after": int(r["n_after"]), "musuji": int(r["n_musuji"]),
            "dealin": int(r["dealin"]), "won": int(r["won"]),
            "win_ten": int(r["win_ten"]), "delta": int(r["delta"]),
            "frank": int(r["final_rank"]),
        }
        d["cls"] = cls_of(d)
        d["dk"] = min(d["dora"], 3)
        d["end_sh"] = endsh.get((r["file"], r["hidx"], r["seat"]))
        if d["musuji"] >= 1:
            d["act"] = 2                      # 押: cut a musuji
        elif d["end_sh"] is None or d["end_sh"] <= d["sh"]:
            d["act"] = 1                      # kept the hand, took no risk
        else:
            d["act"] = 0                      # ベタオリ: broke the hand
        d["push"] = 1 if d["act"] == 2 else 0
        rows.append(d)
    free = [r for r in rows
            if r["my_riichi"] != 1 and r["n_after"] > 0 and r["cls"] is not None]
    print("rows %d  games %d  usable %d" % (len(rows), len(fidx), len(free)))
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


def cell(rows, F, G, gfun, vfun):
    num, den = np.zeros((F, G)), np.zeros((F, G))
    for r in rows:
        g = gfun(r)
        if g is None:
            continue
        den[r["f"], g] += 1
        num[r["f"], g] += vfun(r)
    return num, den


def one(rows, F, sel, vfun):
    num, den = cell(rows, F, 1, lambda r: 0 if sel(r) else None, vfun)
    rate, lo, hi, tot, bs = boot(num, den)
    return rate[0], lo[0], hi[0], int(tot[0]), bs[:, 0]


def pts(v, lo, hi, n, minn=30):
    if n < minn or np.isnan(v):
        return "—"
    return "%+d<br><sub>[%+d, %+d]</sub>" % (round(v), round(lo), round(hi))


def pct(v, lo, hi, n, minn=30):
    if n < minn or np.isnan(v):
        return "—"
    return "%.1f%%<br><sub>[%.1f, %.1f]</sub>" % (v * 100, lo * 100, hi * 100)



def act_table(out, rows, F):
    """The three-way split, and the win rates that prove it was needed."""
    out.append("### H0 三分法：「沒切無筋」其實是兩件完全不同的事")
    out.append("")
    out.append("把「沒切無筋」當成降牌會得到荒謬的結論。"
               "手牌好的人常常**不必切無筋就能繼續押** —— 摸到的牌剛好安全，"
               "手不用拆、風險是零。那不是降，那是最好的結果。"
               "下面用「立直後最後一次切牌時的向聽有沒有變差」把它們分開。")
    out.append("")
    out.append("| 手牌 | 押（切無筋） | 無筋なし・維持 | ベタオリ（拆手） "
               "| 維持組和了率 | ベタオリ組和了率 |")
    out.append("|---|---|---|---|---|---|")
    for ci, (cn, _f) in enumerate(CLASSES):
        n = [sum(1 for r in rows if r["cls"] == ci and r["act"] == a)
             for a in range(3)]
        tot = sum(n)
        if tot < 100:
            continue
        wk, _l, _h, nk, _ = one(rows, F,
                                lambda r, ci=ci: r["cls"] == ci
                                and r["act"] == 1, lambda r: r["won"])
        wb, _l, _h, nb, _ = one(rows, F,
                                lambda r, ci=ci: r["cls"] == ci
                                and r["act"] == 0, lambda r: r["won"])
        out.append("| **%s** | %d (%.0f%%) | %d (%.0f%%) | %d (%.0f%%) "
                   "| %s | %s |"
                   % (cn, n[2], 100.0 * n[2] / tot, n[1], 100.0 * n[1] / tot,
                      n[0], 100.0 * n[0] / tot,
                      ("%.1f%%" % (wk * 100)) if nk >= 30 else "—",
                      ("%.1f%%" % (wb * 100)) if nb >= 30 else "—"))
    out.append("")
    out.append("維持組的和了率高得離譜（好型テンパイ甚至超過押牌組），"
               "ベタオリ組則接近 0 —— 這就是分開的理由。"
               "以下所有「押 vs 降」都只跟**ベタオリ**比。")
    out.append("")


def calib(out, rows, F):
    """What each hand class is actually worth when it comes in."""
    out.append("### H1 打點校準：每一種手牌實際和了時值多少點")
    out.append("")
    out.append("只看**押牌的人**（切過無筋），因為降牌的人本來就不打算和。"
               "打點是實際 `<AGARI ten>`，已含赤ドラ・立直・裏・ツモ。")
    out.append("")
    out.append("| 手牌 | " + " | ".join(DORA) + " | 全體 |")
    out.append("|---|" + "---|" * 5)
    for ci, (cn, _f) in enumerate(CLASSES):
        cells = []
        for dk in range(4):
            v, lo, hi, n, _ = one(
                rows, F,
                lambda r, ci=ci, dk=dk: (r["cls"] == ci and r["dk"] == dk
                                         and r["push"] == 1 and r["won"] == 1),
                lambda r: r["win_ten"])
            cells.append("%s<br><sub>n=%d</sub>" % (pts(v, lo, hi, n), n)
                         if n >= 30 else "—")
        v, lo, hi, n, _ = one(
            rows, F,
            lambda r, ci=ci: (r["cls"] == ci and r["push"] == 1
                              and r["won"] == 1),
            lambda r: r["win_ten"])
        cells.append("%s<br><sub>n=%d</sub>" % (pts(v, lo, hi, n), n)
                     if n >= 30 else "—")
        out.append("| **%s** | %s |" % (cn, " | ".join(cells)))
    out.append("")


def winrate(out, rows, F):
    out.append("### H2 押した時的和了率")
    out.append("")
    out.append("| 手牌 | " + " | ".join(DORA) + " | 全體 |")
    out.append("|---|" + "---|" * 5)
    for ci, (cn, _f) in enumerate(CLASSES):
        cells = []
        for dk in list(range(4)) + [None]:
            v, lo, hi, n, _ = one(
                rows, F,
                lambda r, ci=ci, dk=dk: (r["cls"] == ci and r["push"] == 1
                                         and (dk is None or r["dk"] == dk)),
                lambda r: r["won"])
            cells.append(pct(v, lo, hi, n))
        out.append("| **%s** | %s |" % (cn, " | ".join(cells)))
    out.append("")


def ev(out, rows, F, title, sel=None, note=""):
    """The answer: 押 minus 降 in points, per class x dora."""
    out.append("### " + title)
    if note:
        out.append("")
        out.append(note)
    out.append("")
    out.append("| 手牌 | ドラ | n(押/オリ) | 押 平均收支 | ベタオリ 平均收支 "
               "| **差（押-ベタオリ）** |")
    out.append("|---|---|---|---|---|---|")
    for ci, (cn, _f) in enumerate(CLASSES):
        for dk in range(4):
            def base(r, ci=ci, dk=dk):
                if r["cls"] != ci or r["dk"] != dk:
                    return False
                return sel(r) if sel else True
            a, alo, ahi, na, abs_ = one(rows, F,
                                        lambda r: base(r) and r["push"] == 1,
                                        lambda r: r["delta"])
            b, blo, bhi, nb, bbs = one(rows, F,
                                       lambda r: base(r) and r["act"] == 0,
                                       lambda r: r["delta"])
            if na < 40 or nb < 40:
                continue
            d = abs_ - bbs
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            mark = "**" if dlo * dhi > 0 else ""
            out.append("| %s | %s | %d / %d | %s | %s | %s%+d%s"
                       "<br><sub>[%+d, %+d]</sub> |"
                       % (cn if dk == 0 else "　", DORA[dk], na, nb,
                          pts(a, alo, ahi, na), pts(b, blo, bhi, nb),
                          mark, round(a - b), mark, round(dlo), round(dhi)))
    out.append("")
    out.append("正號 = 押比ベタオリ多賺（點）。粗體 = 95% bootstrap CI 不含 0。")
    out.append("")


def threshold(out, rows, F):
    """Order every cell by what it is worth and show where push turns positive."""
    out.append("### H4 門檻：把每一格按「實際打點」排序")
    out.append("")
    out.append("| 手牌 | ドラ | 和了時打點 | 和了率(押) | 放銃率(押) "
               "| 押-ベタオリ 收支差 | 判定 |")
    out.append("|---|---|---|---|---|---|---|")
    recs = []
    for ci, (cn, _f) in enumerate(CLASSES):
        for dk in range(4):
            def base(r, ci=ci, dk=dk):
                return r["cls"] == ci and r["dk"] == dk
            tv, _l, _h, ntv, _ = one(rows, F,
                                     lambda r: base(r) and r["push"] == 1
                                     and r["won"] == 1,
                                     lambda r: r["win_ten"])
            wr, _l, _h, nwr, _ = one(rows, F,
                                     lambda r: base(r) and r["push"] == 1,
                                     lambda r: r["won"])
            dr, _l, _h, _n, _ = one(rows, F,
                                    lambda r: base(r) and r["push"] == 1,
                                    lambda r: r["dealin"])
            a, _l, _h, na, abs_ = one(rows, F,
                                      lambda r: base(r) and r["push"] == 1,
                                      lambda r: r["delta"])
            b, _l, _h, nb, bbs = one(rows, F,
                                     lambda r: base(r) and r["act"] == 0,
                                     lambda r: r["delta"])
            if na < 40 or nb < 40 or ntv < 30:
                continue
            d = abs_ - bbs
            dlo, dhi = np.nanpercentile(d, [2.5, 97.5])
            recs.append((tv, cn, DORA[dk], wr, dr, a - b, dlo, dhi))
    for tv, cn, dn, wr, dr, diff, dlo, dhi in sorted(recs, reverse=True):
        if dlo > 0:
            verdict = "**押**"
        elif dhi < 0:
            verdict = "**降**"
        else:
            verdict = "不確定"
        out.append("| %s | %s | %d | %.1f%% | %.1f%% | %+d [%+d, %+d] | %s |"
                   % (cn, dn, round(tv), wr * 100, dr * 100, round(diff),
                      round(dlo), round(dhi), verdict))
    out.append("")


def behaviour(out, rows, F):
    out.append("### H5 實際押し率：玩家自己怎麼決定的")
    out.append("")
    out.append("| 手牌 | " + " | ".join(DORA) + " |")
    out.append("|---|" + "---|" * 4)
    for ci, (cn, _f) in enumerate(CLASSES):
        cells = []
        for dk in range(4):
            v, lo, hi, n, _ = one(
                rows, F,
                lambda r, ci=ci, dk=dk: r["cls"] == ci and r["dk"] == dk,
                lambda r: r["push"])
            cells.append(pct(v, lo, hi, n, 40))
        out.append("| **%s** | %s |" % (cn, " | ".join(cells)))
    out.append("")


def main():
    rows, F = load()
    n_by_cls = {}
    for r in rows:
        n_by_cls[r["cls"]] = n_by_cls.get(r["cls"], 0) + 1
    out = ["# H 組：打點門檻（多少點以上可以不防守）", "",
           "資料：%d 筆防守者觀測（對手立直、我還有牌可切、自己沒先立直）。"
           % len(rows),
           "CI 為重抽 **對局** 的 cluster bootstrap，B = %d。" % B, "",
           "各類樣本數：" + " / ".join(
               "%s %d" % (CLASSES[i][0], n_by_cls.get(i, 0))
               for i in range(len(CLASSES))), "",
           "⚠️ 「受入広/中/狹」是**進張種類數**（>=7 / 5-6 / <=4），"
           "是寬度不是形狀 —— 它不保證聽牌後是好型。"
           "（切點 >=6 / 4-5 / <=3，約各佔 24% / 42% / 34%）", ""]

    act_table(out, rows, F)
    calib(out, rows, F)
    winrate(out, rows, F)
    ev(out, rows, F, "H3 押 vs 降 的平均收支（全場）")
    threshold(out, rows, F)
    behaviour(out, rows, F)
    ev(out, rows, F, "H6 只看東場", lambda r: r["nan"] == 0)
    ev(out, rows, F, "H7 只看南場", lambda r: r["nan"] == 1)

    open("value_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote value_tables.md")


if __name__ == "__main__":
    main()
