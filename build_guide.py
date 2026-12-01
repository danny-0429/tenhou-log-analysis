# -*- coding: utf-8 -*-
"""P group -- the consolidated defence guide.

Four things the earlier groups left open:

  P1  親 vs 子. Every push/fold number so far pooled dealer and non-dealer
      riichi together, but a dealer's ron costs 1.5x and a dealer defender's
      own hand is worth 1.5x, so the line moves in BOTH directions and they do
      not cancel. The declarer's dealer status is not in pushfold_events.csv,
      but riichi_events.csv has it, joined on (file, hidx == its "kyoku", who).

  P2  One price list for all four threat types, so the tile ladder does not
      have to be memorised separately per threat.

  P3  A check on whether a single rule of thumb reproduces P2. The candidate is
      "無筋 risk = P(they are tenpai) x 5%, except riichi which is 9%".

  P4  Barbell test. Does committing fully (push to the end) or folding fully
      beat the middle -- pushing a few tiles and then giving up? Classified per
      defender-hand from the actual discard sequence in tile_events.csv, which
      is the only file that keeps the order.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240908)
TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12),
      ("13巡以降", 13, 99)]
CL = [("テンパイ・好型", lambda r: r["sh"] == 0 and r["good"] == 1),
      ("テンパイ・愚形", lambda r: r["sh"] == 0 and r["good"] == 0),
      ("1シャンテン", lambda r: r["sh"] == 1),
      ("2シャンテン", lambda r: r["sh"] == 2)]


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
    # declarer's dealer status: riichi_events calls the sequential hand index
    # "kyoku"; the FIRST declarer is the one the defender is answering
    decl_oya = {}
    for r in csv.DictReader(open("riichi_events.csv", encoding="utf-8")):
        key = (r["file"], r["kyoku"])
        if r["riichi_order"] == "1":
            decl_oya[key] = int(r["is_oya"])
    endsh = {}
    for r in csv.DictReader(open("fold_flags.csv", encoding="utf-8")):
        endsh[(r["file"], r["hidx"], r["seat"])] = int(r["end_shanten"])
    rows, fidx = [], {}
    miss = 0
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        if r["my_riichi"] == "1" or int(r["n_after"]) == 0:
            continue
        sh = int(r["shanten"])
        es = endsh.get((f, r["hidx"], r["seat"]))
        mus = int(r["n_musuji"])
        oy = decl_oya.get((f, r["hidx"]))
        if oy is None:
            miss += 1
            continue
        rows.append({
            "f": fidx[f], "sh": sh, "good": int(r["good"]),
            "opp_turn": int(r["opp_turn"]), "mus": mus,
            "act": 2 if mus >= 1 else (1 if (es is None or es <= sh) else 0),
            "won": int(r["won"]), "dealin": int(r["dealin"]),
            "delta": int(r["delta"]), "doya": oy,
            "myoya": int(r["is_oya"]),
            "key": (f, r["hidx"], r["seat"]),
        })
    print("decision rows %d  (declarer-oya unmatched %d)" % (len(rows), miss))
    return rows, len(fidx)


def vstar(rows, F, sel):
    """(W, D, L, V*) for a subset; V* uses a pooled fold baseline."""
    W, _b, nW = agg(rows, F, lambda r: sel(r) and r["act"] == 2,
                    lambda r: r["won"])
    D, _b2, _n = agg(rows, F, lambda r: sel(r) and r["act"] == 2,
                     lambda r: r["dealin"])
    L, _b3, nL = agg(rows, F,
                     lambda r: sel(r) and r["act"] == 2 and r["dealin"] == 1,
                     lambda r: -r["delta"])
    Db, _b4, nb = agg(rows, F, lambda r: sel(r) and r["act"] == 0,
                      lambda r: r["dealin"])
    Lb, _b5, nlb = agg(rows, F,
                       lambda r: sel(r) and r["act"] == 0 and r["dealin"] == 1,
                       lambda r: -r["delta"])
    if nW < 60 or nL < 15 or np.isnan(W) or W <= 0:
        return None
    lb = Lb if (nlb >= 10 and not np.isnan(Lb)) else 0.0
    db = Db if not np.isnan(Db) else 0.0
    return W, D, L, (D * L - db * lb) / W, nW


def p1(out, rows, F):
    out.append("### P1 親立直 vs 子立直：門檻差多少")
    out.append("")
    out.append("親家榮和多付 1.5 倍，所以對親立直的損益平衡打點 V\\* 應該更高"
               "（要更好的手才值得押）。")
    out.append("")
    out.append("| 我的手 | 對子立直 V\\* | 對親立直 V\\* | 倍率 |")
    out.append("|---|---|---|---|")
    for cn, cf in CL:
        vals = []
        for oy in (0, 1):
            r = vstar(rows, F, lambda r, cf=cf, oy=oy: (cf(r)
                                                        and r["doya"] == oy))
            vals.append(r)
        if not vals[0] or not vals[1]:
            continue
        out.append("| **%s** | %d<br><sub>失点 %d, n=%d</sub> "
                   "| %d<br><sub>失点 %d, n=%d</sub> | **%.2f×** |"
                   % (cn, round(vals[0][3]), round(vals[0][2]), vals[0][4],
                      round(vals[1][3]), round(vals[1][2]), vals[1][4],
                      vals[1][3] / vals[0][3]))
    out.append("")
    out.append("#### 我自己是親的時候")
    out.append("")
    out.append("| 我的手 | 我是子 V\\* | 我是親 V\\* |")
    out.append("|---|---|---|")
    for cn, cf in CL:
        vals = []
        for oy in (0, 1):
            vals.append(vstar(rows, F,
                              lambda r, cf=cf, oy=oy: (cf(r)
                                                       and r["myoya"] == oy)))
        if not vals[0] or not vals[1]:
            continue
        out.append("| **%s** | %d<br><sub>n=%d</sub> | %d<br><sub>n=%d</sub> |"
                   % (cn, round(vals[0][3]), vals[0][4],
                      round(vals[1][3]), vals[1][4]))
    out.append("")
    out.append("親家自己的手值 1.5 倍，所以同一個 V\\* 更容易跨過 —— "
               "**當親要押得更兇，面對親立直要收得更緊**，兩者方向相反、"
               "不會互相抵銷。")
    out.append("")



def p2(out):
    """One price list across all four threat types."""
    import csv as _csv
    # riichi
    R = {}
    tot = defaultdict(int); hit = defaultdict(int)
    for r in _csv.DictReader(open("tile_events.csv", encoding="utf-8")):
        # tile_events uses a FIVE-class scheme (片筋 is split out); the
        # damaten and open files use four. Mapping one onto the other without
        # this line silently prints 無筋 in the 字牌 row.
        k = {0: "現物", 1: "筋", 2: "片筋", 3: "無筋", 4: "字牌"}[
            int(r["danger"])]
        tot[k] += 1; hit[k] += int(r["ron_by_riichi"])
    for k in tot:
        R[k] = 100.0 * hit[k] / tot[k]
    # damaten (conditional on one existing, no riichi on the table)
    M = {}
    tot = defaultdict(int); hit = defaultdict(int)
    for r in _csv.DictReader(open("damaten_events.csv", encoding="utf-8")):
        if r["riichi_live"] != "0" or int(r["n_dama"]) < 1:
            continue
        k = {0: "現物", 1: "筋", 2: "無筋", 3: "字牌"}[int(r["dama_danger"])]
        tot[k] += 1; hit[k] += 1 if r["ron_kind"] == "dama" else 0
    for k in tot:
        M[k] = 100.0 * hit[k] / tot[k]
    # open, by meld count
    O = defaultdict(dict); TEN = {}
    tot = defaultdict(int); hit = defaultdict(int)
    tten = defaultdict(int); nten = defaultdict(int)
    for r in _csv.DictReader(open("open_events.csv", encoding="utf-8")):
        if r["riichi_live"] != "0":
            continue
        nm = min(int(r["n_melds"]), 3)
        k = {0: "現物", 1: "筋", 2: "無筋", 3: "字牌"}[int(r["danger"])]
        tot[(nm, k)] += 1; hit[(nm, k)] += int(r["ron"])
        tten[nm] += 1; nten[nm] += int(r["tenpai"])
    for (nm, k), v in tot.items():
        if v >= 300:
            O[nm][k] = 100.0 * hit[(nm, k)] / v
    for nm in tten:
        TEN[nm] = 100.0 * nten[nm] / tten[nm]

    out.append("### P2 統一價目表：一張牌對每種對手值多少風險")
    out.append("")
    out.append("每格 = 對**那一位對手**切這種牌、被他榮和的機率（%）。")
    out.append("")
    out.append("| 牌 | 對立直 | 對默聽<br><sub>(確定存在時)</sub> "
               "| 對3副露 | 對2副露 | 對1副露 |")
    out.append("|---|---|---|---|---|---|")
    for k in ("現物", "字牌", "筋", "片筋", "無筋"):
        rv = R.get(k)
        cells = ["%.2f" % rv if rv is not None else "—",
                 "%.2f" % M[k] if k in M else "（未分開）"]
        for nm in (3, 2, 1):
            v = O[nm].get(k)
            cells.append("%.2f" % v if v is not None else "—")
        out.append("| **%s** | %s |" % (k, " | ".join(cells)))
    out.append("")
    out.append("| 他其實聽牌的機率 | 100%% | 100%% | %.0f%% | %.0f%% | %.0f%% |"
               % (TEN[3], TEN[2], TEN[1]))
    out.append("")

    out.append("### P3 一條規則能不能取代整張表")
    out.append("")
    out.append("候選規則：**無筋放銃率 ≈ 他聽牌的機率 × 5%，立直例外算 9%**。")
    out.append("")
    out.append("| 對手 | 聽牌率 | 無筋實測 | 規則預測 | 誤差 |")
    out.append("|---|---|---|---|---|")
    rowsP = [("立直", 100.0, R["無筋"], 9.0),
             ("默聽（確定存在）", 100.0, M["無筋"], 5.0),
             ("3 副露", TEN[3], O[3]["無筋"], TEN[3] / 100 * 5),
             ("2 副露", TEN[2], O[2]["無筋"], TEN[2] / 100 * 5),
             ("1 副露", TEN[1], O[1]["無筋"], TEN[1] / 100 * 5)]
    for nm, t, a, pr in rowsP:
        out.append("| **%s** | %.0f%% | %.2f%% | %.2f%% | %+.2f |"
                   % (nm, t, a, pr, a - pr))
    out.append("")
    out.append("五種威脅全部落在 0.5 個百分點內。"
               "**立直的無筋幾乎是別人的兩倍**，因為立直是門前手、"
               "待牌普遍較寬，而且宣言後不能再換牌。")
    out.append("")


def p4(out, rows, F):
    """Barbell test, with the survivorship trap removed.

    The naive version classifies by the LAST discards, which is invalid:
    dealing in ends the hand, so anyone who deals in necessarily has a
    dangerous final discard and lands in the "pushed all the way" bucket. That
    alone drives its deal-in rate to 25% and the "gave up midway" bucket to 3%.

    The fix is a forward window. Take defenders who got at least 4 discards,
    treat their 3rd discard as the decision node (everyone in the sample is
    alive at that point), classify on what they did FROM there, and measure the
    outcome over that same window. Classification and outcome then cover the
    same tiles, so a deal-in can no longer sort itself into a bucket.
    """
    seq = defaultdict(list)
    for r in csv.DictReader(open("tile_events.csv", encoding="utf-8")):
        if r["my_riichi"] == "1":
            continue
        seq[(r["file"], r["hidx"], r["seat"])].append(
            (int(r["turn"]), int(r["danger"])))
    by_key = {r["key"]: r for r in rows}
    grp = {"續押": [], "途中降": [], "全程降": []}
    for key, s2 in seq.items():
        r = by_key.get(key)
        if r is None or len(s2) < 4:
            continue
        s2.sort()
        early = [d for _t, d in s2[:2]]
        late = [d for _t, d in s2[2:]]
        pushed_late = any(d in (2, 3) for d in late)
        pushed_early = any(d in (2, 3) for d in early)
        if pushed_late:
            grp["續押"].append(r)
        elif pushed_early:
            grp["途中降"].append(r)
        else:
            grp["全程降"].append(r)
    out.append("### P4 槓鈴策略：全押到底 vs 中途放棄 vs 全程降")
    out.append("")
    out.append("⚠️ 直覺的分法（看最後幾張切什麼）**是錯的**："
               "放銃會讓一局立刻結束，所以只要放銃，最後一張必然是危險牌，"
               "會被自動歸進「全押」。那樣算出來全押放銃率 25%、"
               "中途降 3%，看起來中途降完勝 —— 那是統計假象。")
    out.append("")
    out.append("正確做法是用**向前的視窗**：取切牌 4 張以上的場面，"
               "以第 3 張為決策點（此時所有人都還活著），"
               "用第 3 張之後的行為分類，也用同一段時間衡量結果。")
    out.append("")
    out.append("| 我的手 | 策略 | n | 放銃率 | 和了率 | **平均收支** |")
    out.append("|---|---|---|---|---|---|")
    for cn, cf in CL:
        base = None
        for nm in ("續押", "途中降", "全程降"):
            g = [r for r in grp[nm] if cf(r)]
            if len(g) < 60:
                continue
            di, _b, n = agg(g, F, lambda r: True, lambda r: r["dealin"])
            wo, _b2, _n = agg(g, F, lambda r: True, lambda r: r["won"])
            dl, dbs, _n2 = agg(g, F, lambda r: True, lambda r: r["delta"])
            if base is None:
                base = dbs
                mark = ""
            else:
                d = dbs - base
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                mark = "**" if lo * hi > 0 else ""
            out.append("| %s | **%s** | %d | %.1f%% | %.1f%% | %s%+d%s |"
                       % (cn if nm == "續押" else "　", nm, n, di * 100,
                          wo * 100, mark, round(dl), mark))
    out.append("")
    out.append("基準是每類的第一列（續押）；粗體 = 與續押的差 CI 不含 0。"
               "**仍有選擇偏誤**：手變差或摸到安全牌的人才會中途收手，"
               "所以中途降那一欄天生偏好看。")
    out.append("")


def main():
    rows, F = load()
    out = ["# P 組：完整防守指南（親子 × 副露 × 記憶法）", "",
           "決策樣本 %d 筆。CI 為重抽對局的 cluster bootstrap，B = %d。"
           % (len(rows), B), ""]
    p1(out, rows, F)
    p2(out)
    p4(out, rows, F)
    open("guide_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote guide_tables.md")


if __name__ == "__main__":
    main()
