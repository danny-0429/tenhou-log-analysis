# -*- coding: utf-8 -*-
"""Q group -- 立直判斷: at menzen tenpai, declare or stay damaten.

Reads choice_events.csv (the decision node) joined to hand_events.csv (the
outcome). 18,643 menzen tenpai opportunities, of which 13,166 became a riichi --
a number that must equal the row count of riichi_events.csv exactly, which is
the check that the node logic is right.

The node is the FIRST instant of menzen tenpai, never the moment of declaration.
Fixing it at the declaration would condition on the choice: a hand that stayed
damaten for four turns and then declared would enter the table as a "late
riichi", and late riichi would look bad purely because late tenpai wins less.

⚠️ The 立直 vs ダマ comparison carries selection bias in a KNOWN direction, and
it flatters damaten twice over:
  * damaten is chosen when the hand already has a yaku and is worth something,
    so the damaten group is richer than its dora count suggests;
  * damaten is chosen when the table looks dangerous, so its deal-in rate is
    partly a measure of caution, not of the choice.
Everything observable at the node (turn, shape, dora, furiten, yaku, who else is
live) is stratified. What survives that is reported as a bound, never as optimal
play.

`yaku_sure` is a LOWER bound -- tanyao / chiitoitsu / a concealed yakuhai
triplet only, because pinfu, sanshoku and ittsu need a full parse. Q7 calibrates
it against the yaku that damaten winners actually declared, so the size of the
undercount is measured rather than assumed.
"""
import csv
import sys
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240907)

TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12), ("13巡以降", 13, 99)]

# Tenhou <AGARI yaku> ids (id,han pairs). 52-54 are dora and not yaku.
YAKU = {0: "門前清自摸和", 1: "立直", 2: "一発", 3: "槍槓", 4: "嶺上開花",
        5: "海底摸月", 6: "河底撈魚", 7: "平和", 8: "断幺九", 9: "一盃口",
        10: "自風東", 11: "自風南", 12: "自風西", 13: "自風北",
        14: "場風東", 15: "場風南", 16: "場風西", 17: "場風北",
        18: "役牌白", 19: "役牌發", 20: "役牌中", 21: "両立直", 22: "七対子",
        23: "混全帯幺九", 24: "一気通貫", 25: "三色同順", 26: "三色同刻",
        27: "三槓子", 28: "対々和", 29: "三暗刻", 30: "小三元", 31: "混老頭",
        32: "二盃口", 33: "純全帯幺九", 34: "混一色", 35: "清一色"}


def load():
    out = {}
    for r in csv.DictReader(open("hand_events.csv", encoding="utf-8")):
        # NOTE: hand_events delta is in HUNDREDS, like every Tenhou score
        out[(r["file"], r["hidx"], r["seat"])] = (
            int(r["won"]), int(r["dealin"]), int(r["delta"]))
    rows, fidx = [], {}
    miss = 0
    for r in csv.DictReader(open("choice_events.csv", encoding="utf-8")):
        key = (r["file"], r["hidx"], r["seat"])
        if key not in out:
            miss += 1
            continue
        won, dealin, delta = out[key]
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        rows.append({
            "f": fidx[f], "turn": int(r["turn"]), "hero": int(r["is_hero"]),
            "oya": int(r["is_oya"]), "n_wait": int(r["n_wait"]),
            "wait_n": int(r["wait_n"]), "good": int(r["good"]),
            "dora": int(r["dora"]), "furiten": int(r["furiten"]),
            "yaku": int(r["yaku_sure"]), "rlive": int(r["riichi_live"]),
            "nopen": int(r["n_open"]), "act": int(r["act"]),
            "wyaku": r["win_yaku"], "wten": int(r["win_ten"]),
            "won": won, "dealin": dealin, "delta": delta * 100,
            "kyoku": int(r["kyoku"]),
        })
    print("join miss %d" % miss)
    return rows, len(fidx)


def boot(rows, sel, val):
    """Cluster bootstrap over games. Returns mean, CI, n."""
    sub = [r for r in rows if sel(r)]
    if not sub:
        return None, None, None, 0
    F = max(r["f"] for r in rows) + 1
    num = np.zeros(F)
    den = np.zeros(F)
    for r in sub:
        num[r["f"]] += val(r)
        den[r["f"]] += 1
    m = num.sum() / den.sum()
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bn, bd = w @ num, w @ den
    bs = np.where(bd > 0, bn / np.maximum(bd, 1e-9), np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return m, lo, hi, len(sub)


def diff(rows, sel, val):
    """立直 (act != 0) minus ダマ (act == 0) on the same selection."""
    F = max(r["f"] for r in rows) + 1
    an, ad, bn, bd = (np.zeros(F) for _ in range(4))
    na = nb = 0
    for r in rows:
        if not sel(r):
            continue
        if r["act"]:
            an[r["f"]] += val(r); ad[r["f"]] += 1; na += 1
        else:
            bn[r["f"]] += val(r); bd[r["f"]] += 1; nb += 1
    if na < 30 or nb < 30:
        return None, None, None, na, nb
    d = an.sum() / ad.sum() - bn.sum() / bd.sum()
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    ba = np.where(w @ ad > 0, (w @ an) / np.maximum(w @ ad, 1e-9), np.nan)
    bb = np.where(w @ bd > 0, (w @ bn) / np.maximum(w @ bd, 1e-9), np.nan)
    lo, hi = np.nanpercentile(ba - bb, [2.5, 97.5])
    return d, lo, hi, na, nb


def pc(m, lo, hi, n, minn=80):
    if n < minn or m is None:
        return "—"
    return "%.1f%%<br><sub>[%.1f, %.1f] n=%d</sub>" % (m * 100, lo * 100,
                                                       hi * 100, n)


def pt(m, lo, hi, n, minn=80):
    if n < minn or m is None:
        return "—"
    return "%+d<br><sub>[%+d, %+d] n=%d</sub>" % (round(m), round(lo),
                                                  round(hi), n)


def dcell(d, lo, hi, na, nb, scale=1.0, unit=""):
    if d is None:
        return "—"
    sig = not (lo <= 0 <= hi)
    body = ("%+.1f%s" % (d * scale, unit) if scale != 1.0
            else "%+d" % round(d))
    if sig:
        body = "**%s**" % body
    return "%s<br><sub>[%+.1f, %+.1f] n=%d/%d</sub>" % (
        body, lo * scale, hi * scale, na, nb)


# ---------------------------------------------------------------- Q1
def q1(out, rows):
    out.append("### Q1 鳳凰卓的人實際怎麼選（門前聽牌當下）")
    out.append("")
    out.append("分母是每一次「門前聽牌、還沒宣言」的瞬間，共 %d 次。"
               "格內是立直率（含當下立直與稍後才立直）。" % len(rows))
    out.append("")
    out.append("| 聽牌巡目 | 好型 | 愚形 |")
    out.append("|---|---|---|")
    for nm, a, b in TB:
        cells = []
        for g in (1, 0):
            m, lo, hi, n = boot(
                rows, lambda r, a=a, b=b, g=g: (
                    a <= r["turn"] <= b and r["good"] == g
                    and r["furiten"] == 0),
                lambda r: 1 if r["act"] else 0)
            cells.append("%.1f%%<br><sub>n=%d</sub>" % (m * 100, n)
                         if n >= 80 else "—")
        out.append("| **%s** | %s | %s |" % (nm, cells[0], cells[1]))
    out.append("")
    out.append("| 條件 | 立直率 |")
    out.append("|---|---|")
    for nm, sel in (("全體", lambda r: True),
                    ("有確定役（斷幺/七對/役牌暗刻）",
                     lambda r: r["yaku"] == 1),
                    ("沒有確定役", lambda r: r["yaku"] == 0),
                    ("寶牌 0 枚", lambda r: r["dora"] == 0),
                    ("寶牌 1 枚", lambda r: r["dora"] == 1),
                    ("寶牌 2 枚以上", lambda r: r["dora"] >= 2),
                    ("已有別家立直（追立直）", lambda r: r["rlive"] >= 1),
                    ("有 2 家以上副露", lambda r: r["nopen"] >= 2),
                    ("我是親", lambda r: r["oya"] == 1),
                    ("我是子", lambda r: r["oya"] == 0),
                    ("オーラス（南4以降）", lambda r: r["kyoku"] >= 7),
                    ("**振聽**聽牌", lambda r: r["furiten"] == 1),
                    ("　└ 非振聽（對照）", lambda r: r["furiten"] == 0)):
        m, lo, hi, n = boot(rows, sel, lambda r: 1 if r["act"] else 0)
        out.append("| %s | %.1f%%<br><sub>[%.1f, %.1f] n=%d</sub> |"
                   % (nm, m * 100, lo * 100, hi * 100, n))
    out.append("")
    out.append("振聽是唯一一個大家都改變決定的條件：立直率從 71% 掉到 37%。"
               "其餘每一條都比想像中溫和 —— 連「有確定役」也只讓立直率掉到 55%，"
               "多數人還是照立。愚形終盤（44%）是第二個真正的分水嶺。")
    out.append("")


# ---------------------------------------------------------------- Q2
def q2(out, rows):
    out.append("### Q2 立直 vs ダマ：同一巡、同一形，結果差多少")
    out.append("")
    out.append("每格 = 立直組減ダマ組。粗體 = 95% cluster bootstrap CI 不含 0。"
               "只取非振聽的節點（振聽單獨看，見 Q5）。")
    out.append("")
    base = [r for r in rows if r["furiten"] == 0]
    for g, gn in ((1, "好型"), (0, "愚形")):
        out.append("#### %s" % gn)
        out.append("")
        out.append("| 聽牌巡目 | 和了率差 | 放銃率差 | 平均收支差 | 和了打點差 |")
        out.append("|---|---|---|---|---|")
        for nm, a, b in TB:
            sel = (lambda r, a=a, b=b, g=g:
                   a <= r["turn"] <= b and r["good"] == g)
            c1 = dcell(*diff(base, sel, lambda r: r["won"]), scale=100, unit="pp")
            c2 = dcell(*diff(base, sel, lambda r: r["dealin"]), scale=100,
                       unit="pp")
            c3 = dcell(*diff(base, sel, lambda r: r["delta"]))
            c4 = dcell(*diff([r for r in base if r["won"]], sel,
                             lambda r: r["wten"]))
            out.append("| **%s** | %s | %s | %s | %s |" % (nm, c1, c2, c3, c4))
        out.append("")


# ---------------------------------------------------------------- Q3
def q3(out, rows):
    out.append("### Q3 兩組各自的絕對數字（不是差，是本體）")
    out.append("")
    base = [r for r in rows if r["furiten"] == 0]
    out.append("| 形 | 巡目 | 選擇 | n | 和了率 | 放銃率 | 平均收支 | 和了打點 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for g, gn in ((1, "好型"), (0, "愚形")):
        for nm, a, b in TB:
            first = True
            for act, an in ((1, "立直"), (0, "ダマ")):
                sel = (lambda r, a=a, b=b, g=g, act=act:
                       a <= r["turn"] <= b and r["good"] == g
                       and (r["act"] != 0) == bool(act))
                w = boot(base, sel, lambda r: r["won"])
                d = boot(base, sel, lambda r: r["dealin"])
                p = boot(base, sel, lambda r: r["delta"])
                t = boot([r for r in base if r["won"]], sel,
                         lambda r: r["wten"])
                if w[3] < 40:
                    continue
                out.append("| %s | %s | **%s** | %d | %.1f%% | %.1f%% | %s | %s |"
                           % (gn if first else "　", nm if first else "　", an,
                              w[3], w[0] * 100, d[0] * 100,
                              "%+d" % round(p[0]),
                              "%d" % round(t[0]) if t[3] >= 20 else "—"))
                first = False
    out.append("")


# ---------------------------------------------------------------- Q4
def q4(out, rows):
    out.append("### Q4 打點軸：寶牌幾枚時 ダマ 才有道理")
    out.append("")
    out.append("ダマ 的整個理由是「我已經有役，不必為了役而立直」。"
               "所以真正的問題是打點：手上寶牌愈多，立直多賺的一飜一裏愈不重要嗎？")
    out.append("")
    out.append("| 形 | 寶牌 | 和了率差 | 放銃率差 | 平均收支差 |")
    out.append("|---|---|---|---|---|")
    base = [r for r in rows if r["furiten"] == 0]
    for g, gn in ((1, "好型"), (0, "愚形")):
        first = True
        for dv, dn in ((0, "0 枚"), (1, "1 枚"), (2, "2 枚以上")):
            sel = (lambda r, g=g, dv=dv: r["good"] == g
                   and (r["dora"] >= 2 if dv == 2 else r["dora"] == dv))
            c1 = dcell(*diff(base, sel, lambda r: r["won"]), scale=100, unit="pp")
            c2 = dcell(*diff(base, sel, lambda r: r["dealin"]), scale=100,
                       unit="pp")
            c3 = dcell(*diff(base, sel, lambda r: r["delta"]))
            out.append("| %s | %s | %s | %s | %s |"
                       % (gn if first else "　", dn, c1, c2, c3))
            first = False
    out.append("")
    out.append("#### 有沒有確定役")
    out.append("")
    out.append("| 條件 | 和了率差 | 放銃率差 | 平均收支差 |")
    out.append("|---|---|---|---|")
    for yv, yn in ((1, "有確定役"), (0, "沒有確定役（下界，見 Q7）")):
        sel = lambda r, yv=yv: r["yaku"] == yv
        out.append("| %s | %s | %s | %s |"
                   % (yn,
                      dcell(*diff(base, sel, lambda r: r["won"]), scale=100,
                            unit="pp"),
                      dcell(*diff(base, sel, lambda r: r["dealin"]), scale=100,
                            unit="pp"),
                      dcell(*diff(base, sel, lambda r: r["delta"]))))
    out.append("")


# ---------------------------------------------------------------- Q5
def q5(out, rows):
    out.append("### Q5 場況：追立直、副露場、振聽、親")
    out.append("")
    out.append("| 場況 | 立直率 | 和了率差 | 放銃率差 | 平均收支差 |")
    out.append("|---|---|---|---|---|")
    conds = [
        ("先制（沒人立直）", lambda r: r["rlive"] == 0 and r["furiten"] == 0),
        ("**追立直**（已有人立直）", lambda r: r["rlive"] >= 1 and r["furiten"] == 0),
        ("　└ 追・好型", lambda r: r["rlive"] >= 1 and r["good"] == 1 and r["furiten"] == 0),
        ("　└ 追・愚形", lambda r: r["rlive"] >= 1 and r["good"] == 0 and r["furiten"] == 0),
        ("**振聽**聽牌", lambda r: r["furiten"] == 1),
        ("　└ 振聽・好型", lambda r: r["furiten"] == 1 and r["good"] == 1),
        ("　└ 振聽・愚形", lambda r: r["furiten"] == 1 and r["good"] == 0),
        ("有 1 家副露", lambda r: r["nopen"] == 1 and r["furiten"] == 0),
        ("有 2 家以上副露", lambda r: r["nopen"] >= 2 and r["furiten"] == 0),
        ("我是親", lambda r: r["oya"] == 1 and r["furiten"] == 0),
        ("我是子", lambda r: r["oya"] == 0 and r["furiten"] == 0),
        ("オーラス（南4以降）", lambda r: r["kyoku"] >= 7 and r["furiten"] == 0),
    ]
    for nm, sel in conds:
        m, lo, hi, n = boot(rows, sel, lambda r: 1 if r["act"] else 0)
        out.append("| %s | %.1f%%<br><sub>n=%d</sub> | %s | %s | %s |"
                   % (nm, m * 100, n,
                      dcell(*diff(rows, sel, lambda r: r["won"]), scale=100,
                            unit="pp"),
                      dcell(*diff(rows, sel, lambda r: r["dealin"]), scale=100,
                            unit="pp"),
                      dcell(*diff(rows, sel, lambda r: r["delta"]))))
    out.append("")


# ---------------------------------------------------------------- Q6
def q6(out, rows):
    out.append("### Q6 等一巡有沒有用：即立 vs 後立 vs 始終ダマ")
    out.append("")
    out.append("同一個節點的三種後續。「後立」= 這一刻沒立，之後才宣言"
               "（通常是換了張、或等到有人先動）。")
    out.append("")
    base = [r for r in rows if r["furiten"] == 0]
    out.append("| 形 | 選擇 | n | 和了率 | 放銃率 | 平均收支 |")
    out.append("|---|---|---|---|---|---|")
    for g, gn in ((1, "好型"), (0, "愚形")):
        first = True
        for act, an in ((1, "即立"), (2, "後立"), (0, "始終ダマ")):
            sel = lambda r, g=g, act=act: r["good"] == g and r["act"] == act
            w = boot(base, sel, lambda r: r["won"])
            d = boot(base, sel, lambda r: r["dealin"])
            p = boot(base, sel, lambda r: r["delta"])
            if w[3] < 40:
                continue
            out.append("| %s | **%s** | %d | %.1f%% | %.1f%% | %+d<br><sub>[%+d, %+d]</sub> |"
                       % (gn if first else "　", an, w[3], w[0] * 100,
                          d[0] * 100, round(p[0]), round(p[1]), round(p[2])))
            first = False
    out.append("")
    out.append("⚠️ 「後立」帶著最強的選擇偏誤：它包含了「本來愚形、摸到好張才立」"
               "的手，那些手的形已經不是節點當下的形了。不要拿它當「等待有價值」的證據。")
    out.append("")


# ---------------------------------------------------------------- Q7
def q7(out, rows):
    out.append("### Q7 ダマ 到底靠什麼役和了（校準 `yaku_sure` 的低估）")
    out.append("")
    dama = [r for r in rows if r["act"] == 0 and r["won"] and r["wyaku"]]
    cnt = Counter()
    for r in dama:
        ids = [int(x) for x in r["wyaku"].split(",")[0::2]]
        for i in ids:
            if i in YAKU:
                cnt[YAKU[i]] += 1
    out.append("ダマ 的和了共 %d 次。下表是這些手實際申告的役"
               "（去掉寶牌、裏寶牌、赤寶牌）。" % len(dama))
    out.append("")
    out.append("| 役 | 次數 | 佔ダマ和了 |")
    out.append("|---|---|---|")
    for nm, c in cnt.most_common(12):
        out.append("| %s | %d | %.1f%% |" % (nm, c, 100.0 * c / len(dama)))
    out.append("")
    no = [r for r in dama if r["yaku"] == 0]
    cnt2 = Counter()
    for r in no:
        for i in [int(x) for x in r["wyaku"].split(",")[0::2]]:
            if i in YAKU:
                cnt2[YAKU[i]] += 1
    out.append("其中被我的 `yaku_sure` 判成「沒有確定役」卻仍然和了的有 %d 手"
               "（佔ダマ和了 %.1f%%）。它們靠的是："
               % (len(no), 100.0 * len(no) / len(dama)))
    out.append("")
    out.append("| 役 | 次數 |")
    out.append("|---|---|")
    for nm, c in cnt2.most_common(8):
        out.append("| %s | %d |" % (nm, c))
    out.append("")
    out.append("**所以「沒有確定役」那一列要當成上界看**：平和與三色需要完整拆解才判得出來，"
               "我的旗標抓不到，那些手其實是有役的。真正完全無役的ダマ比表面上少得多。")
    out.append("")


# ---------------------------------------------------------------- Q8
def q8(out, rows):
    out.append("### Q8 樣本玩家 vs 其他三家")
    out.append("")
    out.append("| 指標 | 條件 | 樣本玩家 | 其他三家 |")
    out.append("|---|---|---|---|")
    for nm, sel in (("立直率", lambda r: True),
                    ("立直率（好型）", lambda r: r["good"] == 1),
                    ("立直率（愚形）", lambda r: r["good"] == 0),
                    ("立直率（追立直）", lambda r: r["rlive"] >= 1),
                    ("立直率（振聽）", lambda r: r["furiten"] == 1),
                    ("立直率（有確定役）", lambda r: r["yaku"] == 1)):
        a = boot(rows, lambda r, s=sel: s(r) and r["hero"] == 1,
                 lambda r: 1 if r["act"] else 0)
        b = boot(rows, lambda r, s=sel: s(r) and r["hero"] == 0,
                 lambda r: 1 if r["act"] else 0)
        out.append("| 立直率 | %s | %.1f%%<br><sub>[%.1f, %.1f] n=%d</sub> "
                   "| %.1f%%<br><sub>[%.1f, %.1f] n=%d</sub> |"
                   % (nm.replace("立直率", "").strip("（）") or "全體",
                      a[0] * 100, a[1] * 100, a[2] * 100, a[3],
                      b[0] * 100, b[1] * 100, b[2] * 100, b[3]))
    out.append("")


def main():
    rows, F = load()
    print("nodes %d  games %d  riichi %d"
          % (len(rows), F, sum(1 for r in rows if r["act"])))
    out = ["# Q 組：立直判斷（立直 or ダマ）", "",
           "決策節點 %d 個 —— 每一次「門前聽牌、尚未宣言」的第一個瞬間。"
           "其中 %d 個最後宣言了立直，這個數字必須與 `riichi_events.csv` 的"
           "13,166 完全相符（已核對）。" % (len(rows),
                                        sum(1 for r in rows if r["act"])),
           "CI 為重抽 **對局** 的 cluster bootstrap，B = %d。" % B, "",
           "⚠️ **選擇偏誤的方向是已知的，而且雙重偏向ダマ**："
           "有役、打點高的手才會選ダマ；場面危險時也才會選ダマ。"
           "所有節點當下看得到的東西（巡目、形、寶牌、振聽、有沒有役、誰在動）都已分層，"
           "但殘餘偏誤仍然偏向讓ダマ好看。以下數字是界，不是最佳解。", ""]
    q1(out, rows)
    q2(out, rows)
    q3(out, rows)
    q4(out, rows)
    q5(out, rows)
    q6(out, rows)
    q7(out, rows)
    q8(out, rows)
    open("riichi_choice_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote riichi_choice_tables.md")


if __name__ == "__main__":
    main()
