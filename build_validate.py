# -*- coding: utf-8 -*-
"""R group -- 打法驗證: can this strategy actually be verified, and how?

Two different questions get confused with each other constantly:

  (a) Are the TABLES right?  -- does the danger model derived from one stretch
      of the corpus still predict the next stretch? That is an out-of-sample
      calibration test and it is answerable right now (R1).

  (b) Does PLAYING this way make you finish higher? -- that is a question about
      outcomes, and outcomes in mahjong are almost all variance. R4 works out
      how many hanchan it would take to detect the effect, and the answer is
      the point of this whole file.

R1 is the honest test of (a): the ladder is fitted on the FIRST half of the
corpus by date and evaluated on the SECOND half, which the fit never saw.
Reporting the two halves' rates side by side is not enough on its own -- the
calibration number that matters is expected deal-ins vs observed deal-ins when
the old table is applied to the new games.

R2/R3 compare 樣本玩家's own decisions against the model's. These are
observational: a deviation is not random, it happens when something the model
cannot see argued for it. The direction of that bias is unknown, unlike the
push/fold groups elsewhere, so R2 is reported as a description of behaviour and
never as evidence that the model is better.

R4 is a power calculation, not a result. It uses the measured per-game variance
of 樣本玩家's own final score and placement.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20240908)

DN = {0: "現物", 1: "完全筋", 2: "片筋", 3: "無筋", 4: "字牌"}
TB = [("1-6巡", 1, 6), ("7-9巡", 7, 9), ("10-12巡", 10, 12), ("13巡以降", 13, 99)]
Z = 1.959964 + 0.8416212           # 95% two-sided + 80% power

# L3 損益平衡打點 V*（class × 巡目帶）。好型 1-6 巡樣本不足，取 3000 為外推。
VSTAR = {
    "good": [3000, 3577, 5882, 6550],
    "bad":  [2681, 4078, 6675, 7511],
    "s1":   [5423, 6383, 6227, 6767],
    "s2":   [8421, 9337, 15835, 15835],
    "s3":   [20000, 20000, 20000, 20000],
}
CLSNM = {"good": "テンパイ・好型", "bad": "テンパイ・愚形", "s1": "1シャンテン",
         "s2": "2シャンテン", "s3": "3シャンテン以上"}
VAL_BY_DORA = [5000, 7000, 9500, 11500]     # H1 實測和了打點


def band(t):
    t = int(t)
    return 0 if t <= 6 else 1 if t <= 9 else 2 if t <= 12 else 3


def hand_class(shanten, good):
    if shanten == 0:
        return "good" if good else "bad"
    return "s1" if shanten == 1 else "s2" if shanten == 2 else "s3"


# ------------------------------------------------------------------ R1
def r1(out):
    """Fit the ladder on the first half by date, score it on the second."""
    files = set()
    rows = []
    for r in csv.DictReader(open("tile_events.csv", encoding="utf-8")):
        files.add(r["file"])
        # `ron` = ronned by anyone; the danger ladder is specifically about
        # the RIICHI declarer, and 現物 is only safe against them -- using
        # `ron` here makes the 現物 row read 0.33% instead of the 0.00% that
        # is the whole safe-set invariant.
        rows.append((r["file"], int(r["danger"]), int(r["num"]),
                     int(r["seen"]), band(r["turn"]), int(r["ron_by_riichi"])))
    order = sorted(files)                       # filename starts YYYYMMDDHH
    cut = order[len(order) // 2]
    half = {f: (0 if f < cut else 1) for f in order}

    def key(d, num, seen):
        if d == 4:
            return ("z", min(3, seen))
        if d == 3:
            n = num
            g = "19" if n in (1, 9) else "28" if n in (2, 8) \
                else "37" if n in (3, 7) else "456"
            return ("m", g)
        return ("c", d)

    fit_n = defaultdict(int)
    fit_r = defaultdict(int)
    for f, d, num, seen, b, ron in rows:
        if half[f] == 0:
            fit_n[(key(d, num, seen), b)] += 1
            fit_r[(key(d, num, seen), b)] += ron

    # apply the first-half table to the second half
    per_game_exp = defaultdict(float)
    per_game_obs = defaultdict(int)
    cls_exp, cls_obs, cls_n = defaultdict(float), defaultdict(int), defaultdict(int)
    n2 = 0
    for f, d, num, seen, b, ron in rows:
        if half[f] != 1:
            continue
        k = (key(d, num, seen), b)
        den = fit_n[k]
        p = (fit_r[k] / den) if den >= 30 else None
        if p is None:
            continue
        n2 += 1
        per_game_exp[f] += p
        per_game_obs[f] += ron
        cls_exp[DN[d]] += p
        cls_obs[DN[d]] += ron
        cls_n[DN[d]] += 1

    out.append("### R1 時間外驗證：用前半的表去預測後半的牌局")
    out.append("")
    out.append("牌譜依日期排序後對半切。**前半 %d 場**（%s 起）用來配表，"
               "**後半 %d 場**（%s 起）只拿來評分 —— 配表時完全沒看過。"
               % (len(order) // 2, order[0][:8], len(order) - len(order) // 2,
                  cut[:8]))
    out.append("")
    out.append("| 牌 | 後半張數 | 預測放銃數 | 實際放銃數 | 實際／預測 |")
    out.append("|---|---|---|---|---|")
    for nm in ("現物", "字牌", "完全筋", "片筋", "無筋"):
        if not cls_n[nm]:
            continue
        e, o = cls_exp[nm], cls_obs[nm]
        ratio = "—" if e < 1 else "%.3f" % (o / e)
        out.append("| **%s** | %d | %.0f | %d | %s |"
                   % (nm, cls_n[nm], e, o, ratio))
    E = sum(cls_exp.values())
    O = sum(cls_obs.values())
    # cluster bootstrap over the second half's games
    gs = sorted(per_game_exp)
    ev = np.array([per_game_exp[g] for g in gs])
    ov = np.array([per_game_obs[g] for g in gs])
    F = len(gs)
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bs = (w @ ov) / np.maximum(w @ ev, 1e-9)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out.append("| **合計** | %d | %.0f | %d | **%.3f** |" % (n2, E, O, O / E))
    out.append("")
    out.append("整體校準比 **%.3f**，95%% cluster bootstrap CI [%.3f, %.3f]"
               "（重抽後半的對局，B=%d）。**1.000 代表前半導出的表在後半完全準確**；"
               "CI 含 1 就代表沒有偵測到失準。" % (O / E, lo, hi, B))
    out.append("")
    out.append("| 牌 | 前半實測 | 後半實測 | 差 |")
    out.append("|---|---|---|---|")
    for nm, d in (("現物", 0), ("字牌", 4), ("完全筋", 1), ("片筋", 2), ("無筋", 3)):
        a_n = sum(1 for f, dd, _, _, _, _ in rows if half[f] == 0 and dd == d)
        a_r = sum(rr for f, dd, _, _, _, rr in rows if half[f] == 0 and dd == d)
        b_n = sum(1 for f, dd, _, _, _, _ in rows if half[f] == 1 and dd == d)
        b_r = sum(rr for f, dd, _, _, _, rr in rows if half[f] == 1 and dd == d)
        out.append("| **%s** | %.2f%%<br><sub>n=%d</sub> | %.2f%%<br><sub>n=%d</sub> "
                   "| %+.2fpp |"
                   % (nm, 100.0 * a_r / a_n, a_n, 100.0 * b_r / b_n, b_n,
                      100.0 * b_r / b_n - 100.0 * a_r / a_n))
    out.append("")
    return O / E, lo, hi


# ------------------------------------------------------------------ R2/R3
def load_decisions():
    fold = {}
    for r in csv.DictReader(open("fold_flags.csv", encoding="utf-8")):
        fold[(r["file"], r["hidx"], r["seat"])] = int(r["end_shanten"])
    rows = []
    for r in csv.DictReader(open("pushfold_events.csv", encoding="utf-8")):
        if r["my_riichi"] == "1":
            continue
        sh = int(r["shanten"])
        if sh < 0:
            continue
        b = band(r["opp_turn"])
        cls = hand_class(sh, int(r["good"]))
        val = VAL_BY_DORA[min(3, int(r["dora"]))]
        model = 1 if val >= VSTAR[cls][b] else 0
        nm = int(r["n_musuji"])
        end = fold.get((r["file"], r["hidx"], r["seat"]))
        if nm >= 1:
            act = "push"
        elif end is not None and end > sh:
            act = "betaori"
        else:
            act = "keep"
        rows.append({"file": r["file"], "hero": r["is_hero"] == "1",
                     "cls": cls, "band": b, "model": model, "act": act,
                     # pushfold_events.delta is already in POINTS -- unlike
                     # hand_events.delta, which is in hundreds. Scaling here
                     # too produces a -167,410 average and looks like a bug in
                     # the data rather than in the reader.
                     "delta": int(r["delta"]), "won": int(r["won"]),
                     "dealin": int(r["dealin"])})
    return rows


def r2(out, dec):
    out.append("### R2 一致度：樣本玩家的實際決策 vs 模型的建議")
    out.append("")
    out.append("模型建議 = 手牌估計打點（依寶牌，H1 校準）是否超過該格的 V\\*（L3）。"
               "實際行為 = 押（切過無筋）／ベタオリ（沒切無筋且拆了手）／維持。"
               "**維持不算降** —— 那是摸到安全牌、手牌全保的最好結果，見 H0。")
    out.append("")
    hero = [d for d in dec if d["hero"] and d["act"] in ("push", "betaori")]
    oth = [d for d in dec if not d["hero"] and d["act"] in ("push", "betaori")]

    def agree(rs):
        if not rs:
            return 0.0, 0
        a = sum(1 for d in rs
                if (d["model"] == 1) == (d["act"] == "push"))
        return a / len(rs), len(rs)

    out.append("| 手牌 | 樣本玩家一致率 | 其他三家一致率 | 差 |")
    out.append("|---|---|---|---|")
    for cls in ("good", "bad", "s1", "s2", "s3"):
        ah, nh = agree([d for d in hero if d["cls"] == cls])
        ao, no = agree([d for d in oth if d["cls"] == cls])
        if nh < 60:
            continue
        out.append("| %s | %.1f%%<br><sub>n=%d</sub> | %.1f%%<br><sub>n=%d</sub> "
                   "| %+.1fpp |"
                   % (CLSNM[cls], ah * 100, nh, ao * 100, no, (ah - ao) * 100))
    ah, nh = agree(hero)
    ao, no = agree(oth)
    out.append("| **全體** | **%.1f%%**<br><sub>n=%d</sub> | **%.1f%%**<br><sub>n=%d</sub> "
               "| %+.1fpp |" % (ah * 100, nh, ao * 100, no, (ah - ao) * 100))
    out.append("")
    out.append("#### 一致率為什麼這麼低：V\* 是上界，不是最佳解")
    out.append("")
    out.append("拆成兩個方向就看得出來，分歧幾乎全在同一邊：")
    out.append("")
    out.append("| 方向 | n | 樣本玩家照做的比例 | 其他三家 |")
    out.append("|---|---|---|---|")
    for lab, mv, want in (("模型說**押**時，實際押", 1, "push"),
                          ("模型說**降**時，實際降", 0, "betaori")):
        hs = [d for d in hero if d["model"] == mv]
        os_ = [d for d in oth if d["model"] == mv]
        if not hs or not os_:
            continue
        out.append("| %s | %d | %.1f%% | %.1f%% |"
                   % (lab, len(hs),
                      100.0 * sum(1 for d in hs if d["act"] == want) / len(hs),
                      100.0 * sum(1 for d in os_ if d["act"] == want) / len(os_)))
    out.append("")
    out.append("模型說押的時候大家幾乎都押；不一致全部集中在**模型說降、人卻押**。"
               "這不是玩家的錯，是規則的問題 —— L3 的 V\* 只算和了與放銃，"
               "**不含流局聽牌料、也不含阻止親連莊**，所以它是真實門檻的**上界**，"
               "當成決策規則會偏向降。L5 直接量到的收支差（另一側的下界）"
               "在幾乎每一格都說押比降好。真正的線落在兩者之間，"
               "而鳳凰卓的玩家就打在那個區間裡。")
    out.append("")
    out.append("⚠️ 一致率高不等於打得好。這是**描述**：模型看不到的東西（對手是誰、"
               "自己的牌河已經給出什麼訊息、分數差）本來就該讓人偏離。"
               "偏離的方向是好是壞，這張表不能回答。")
    out.append("")
    return ah, nh, ao, no


def r3(out, dec):
    out.append("### R3 場內對照：同一批對局裡，跟著模型走的那些手結果如何")
    out.append("")
    out.append("| 分組 | n | 和了率 | 放銃率 | 平均收支 |")
    out.append("|---|---|---|---|---|")
    for lab, sel in (
            ("模型說押・實際押", lambda d: d["model"] == 1 and d["act"] == "push"),
            ("模型說押・實際降", lambda d: d["model"] == 1 and d["act"] == "betaori"),
            ("模型說降・實際押", lambda d: d["model"] == 0 and d["act"] == "push"),
            ("模型說降・實際降", lambda d: d["model"] == 0 and d["act"] == "betaori")):
        rs = [d for d in dec if d["act"] in ("push", "betaori") and sel(d)]
        if len(rs) < 100:
            continue
        out.append("| %s | %d | %.1f%% | %.1f%% | %+d |"
                   % (lab, len(rs),
                      100.0 * sum(d["won"] for d in rs) / len(rs),
                      100.0 * sum(d["dealin"] for d in rs) / len(rs),
                      round(sum(d["delta"] for d in rs) / len(rs))))
    out.append("")
    out.append("⚠️ 這四格**不能直接相減**。分到哪一格取決於玩家自己的判斷，"
               "而那個判斷用到了模型看不到的資訊 —— 這正是 G5b 名次混淆與 P4 生存者偏誤"
               "同一類的陷阱。列出來是為了看清楚樣本落在哪裡，不是為了下結論。")
    out.append("")


# ------------------------------------------------------------------ R4
def r4(out, agree_hero, n_hero_dec):
    """The point of the file: how much evidence would it take."""
    games = defaultdict(lambda: [0, 0, 0, 0])
    hero_seat = {}
    for r in csv.DictReader(open("hand_events.csv", encoding="utf-8")):
        games[r["file"]][int(r["seat"])] += int(r["delta"])
        if r["is_hero"] == "1":
            hero_seat[r["file"]] = int(r["seat"])
    scores, ranks = [], []
    for f, d in games.items():
        fin = [250 + x for x in d]
        s = hero_seat.get(f)
        if s is None:
            continue
        me = fin[s]
        ranks.append(1 + sum(1 for i, v in enumerate(fin) if v > me
                             or (v == me and i < s)))
        scores.append(me * 100)
    sc = np.array(scores, dtype=float)
    rk = np.array(ranks, dtype=float)

    out.append("### R4 檢定力：要打幾場才驗得出來")
    out.append("")
    out.append("樣本玩家 %d 場半莊的實測變異：終局點數 sd = **%s 點**、"
               "平均順位 %.3f、順位 sd = **%.3f**。"
               % (len(sc), format(int(round(sc.std(ddof=1))), ","),
                  rk.mean(), rk.std(ddof=1)))
    out.append("")
    out.append("要在 95% 信心、80% 檢定力下偵測出一個進步，需要的半莊數"
               "（n = ((1.96+0.84)·sd ÷ 效果)²）：")
    out.append("")
    out.append("| 每場進步 | 需要半莊數 | 換算成順位 | 需要半莊數 |")
    out.append("|---|---|---|---|")
    for pts, rr in ((100, 0.01), (250, 0.02), (500, 0.05),
                    (1000, 0.10), (2000, 0.20)):
        n1 = (Z * sc.std(ddof=1) / pts) ** 2
        n2 = (Z * rk.std(ddof=1) / rr) ** 2
        out.append("| +%s 點 | %s | −%.2f 順位 | %s |"
                   % (format(pts, ","), format(int(round(n1)), ","),
                      rr, format(int(round(n2)), ",")))
    out.append("")

    # what the two identified gaps are actually worth
    nodes_per_game = 4814.0 / 1696.0
    out.append("#### 這套打法實際要求的改變，值多少？")
    out.append("")
    out.append("Q8 找到兩個具體的缺口：愚形立直率比場均低 3.7pp、追立直率低 4.1pp。"
               "樣本玩家每場有 **%.2f 次**門前聽牌節點，其中愚形約 58%%。"
               % nodes_per_game)
    out.append("")
    out.append("| 改變 | 每場多幾次 | 每次值 | 每場價值 | 要驗證需要 |")
    out.append("|---|---|---|---|---|")
    tot = 0.0
    for lab, freq, worth in (
            ("愚形聽牌改立直（補 3.7pp）", nodes_per_game * 0.58 * 0.037, 1500),
            ("追立直改立直（補 4.1pp）", nodes_per_game * 0.20 * 0.041, 1000)):
        v = freq * worth
        tot += v
        n = (Z * sc.std(ddof=1) / v) ** 2
        out.append("| %s | %.3f | +%s 點 | **+%.0f 點** | %s 場 |"
                   % (lab, freq, format(worth, ","), v,
                      format(int(round(n)), ",")))
    n = (Z * sc.std(ddof=1) / tot) ** 2
    out.append("| **兩項合計** | — | — | **+%.0f 點** | **%s 場** |"
               % (tot, format(int(round(n)), ",")))
    out.append("")
    out.append("**這就是答案：用成績驗證這套打法，需要 %s 場半莊 —— "
               "以整個語料 1,696 場的規模來看，要 %.0f 倍。實務上不可能。**"
               % (format(int(round(n)), ","), n / 1696))
    out.append("")

    # the alternative: measure decisions, not outcomes
    out.append("#### 可行的替代：量決策，不要量成績")
    out.append("")
    dec_per_game = n_hero_dec / 1696.0
    p = agree_hero
    out.append("成績之所以驗不動，是因為每一場的點數幾乎全是牌運。"
               "但**決策本身沒有這個問題** —— 樣本玩家每場有 **%.1f 個**"
               "可評分的攻防決策（押或ベタオリ，不含「維持」），一致率目前 %.1f%%。"
               % (dec_per_game, p * 100))
    out.append("")
    out.append("| 一致率要提高 | 需要決策數 | 換算半莊數 |")
    out.append("|---|---|---|")
    for d in (0.02, 0.03, 0.05, 0.10):
        nd = (Z ** 2) * 2 * p * (1 - p) / (d ** 2)
        out.append("| +%.0f pp | %s | **%s 場** |"
                   % (d * 100, format(int(round(nd)), ","),
                      format(int(round(nd / dec_per_game)), ",")))
    out.append("")
    out.append("**差了三到四個數量級。**量決策，幾十場就有結論；量成績，十萬場也不夠。"
               "所以驗證的方法是：照這套線打一批牌譜，丟回來重跑 R2，"
               "看一致率有沒有往模型的方向移動、以及是在哪幾格移動的。")
    out.append("")


def main():
    out = ["# R 組：這套打法可不可以被驗證", "",
           "分成兩個完全不同的問題：**表準不準**（R1，可以直接驗）與"
           "**照著打會不會贏**（R4，答案是所需樣本數）。", ""]
    ratio, lo, hi = r1(out)
    dec = load_decisions()
    ah, nh, ao, no = r2(out, dec)
    r3(out, dec)
    r4(out, ah, nh)
    open("validate_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("calibration ratio %.3f [%.3f, %.3f]" % (ratio, lo, hi))
    print("hero agreement %.3f (n=%d), others %.3f (n=%d)" % (ah, nh, ao, no))
    print("wrote validate_tables.md")


if __name__ == "__main__":
    main()
