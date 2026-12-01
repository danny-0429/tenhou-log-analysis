# -*- coding: utf-8 -*-
"""B 組（捨牌形狀與時序）與 C 組（手役讀）。

牌張層級的表用 SMR + cluster bootstrap（同 build_suji）。
手牌層級的表一手一觀測，直接用兩比例 z 檢定。
"""
from pathlib import Path

import numpy as np
from scipy import stats as st

from build_shape import good
from build_suji import analyse, parse
from build_tables import load


def full_discards(rec):
    """回傳 oldest-first 的 [(tile34, turn, is_tedashi)]，含宣言牌。"""
    seq = rec["disc_seq"].split()
    L = len(seq)
    out = []
    for j in range(L, 0, -1):                 # disc_seq 是最近的在前
        t, f = (int(x) for x in seq[j - 1].split(":"))
        out.append((t, L - j + 1, f))
    out.append((int(rec["decl"]), L + 1, int(rec["decl_tedashi"])))
    return out


def shape_of(rec):
    k = len(rec["waits"].split())
    wn = int(rec["wait_n_self"])
    if k == 2 and wn == 4:
        return "雙碰"
    if k == 1 and wn == 3:
        return "單騎"
    return "好型" if good(rec) else "其他愚形"


def two_prop_p(a, na, b, nb):
    if not na or not nb:
        return float("nan")
    p = (a + b) / (na + nb)
    se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    if se == 0:
        return float("nan")
    return 2 * (1 - st.norm.cdf(abs((a / na - b / nb) / se)))


def hand_table(title, note, data, keyfn, order):
    b = {k: [] for k in order}
    for rec in data:
        k = keyfn(rec)
        if k in b:
            b[k].append(rec)
    rows = [(k, v) for k, v in b.items() if len(v) >= 30]
    K = max(len(rows), 1)
    tg = sum(sum(good(r) for r in v) for _k, v in rows)
    tn = sum(len(v) for _k, v in rows)
    out = ["", "### " + title, "", note, "",
           "| 分類 | n | 好型率 | p | 雙碰率 | 單騎率 | 聽字牌率 | 和了率 |",
           "|---|---|---|---|---|---|---|---|"]
    for k, v in rows:
        n = len(v)
        g = sum(good(r) for r in v)
        sh = [shape_of(r) for r in v]
        hz = sum(any(int(x) >= 27 for x in r["waits"].split()) for r in v)
        w = sum(r["won"] == "1" for r in v)
        p = two_prop_p(g, n, tg - g, tn - n)
        m = ("—" if np.isnan(p) else
             "**是**" if p < 0.05 / K else ("(是)" if p < 0.05 else "否"))
        out.append("| **%s** | %d | %.1f%% | %s | %.1f%% | %.1f%% | %.1f%% | "
                   "%.1f%% |"
                   % (k, n, 100 * g / n, m, 100 * sh.count("雙碰") / n,
                      100 * sh.count("單騎") / n, 100 * hz / n, 100 * w / n))
    out += ["", "全體：好型率 %.1f%%，n=%d。" % (100 * tg / tn, tn)]
    return chr(10).join(out)


# ------------------------------------------------------------------- B1
def b1(data, fix_count=None):
    names = ["同色最長連切 0-1", "連切 2", "連切 3 以上"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        run = [0, 0, 0]
        cur_s, cur_n = -1, 0
        for t, _turn, _f in full_discards(rec):
            s = t // 9 if t < 27 else -1
            if s == cur_s and s >= 0:
                cur_n += 1
            else:
                cur_s, cur_n = s, 1
            if s >= 0:
                run[s] = max(run[s], cur_n)
        for s in range(3):
            if fix_count is not None and len(disc[s]) != fix_count:
                continue
            g = 0 if run[s] <= 1 else (1 if run[s] == 2 else 2)
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


def b1_strat(data):
    """連切長度和同色捨牌數高度相關，所以固定捨牌數再比連切長度。
    每個捨牌數各給一組配對，同層內才有可比性。"""
    counts = [3, 4, 5]
    names = []
    for c in counts:
        names += ["捨 %d 張｜連切 <=2" % c, "捨 %d 張｜連切 3+" % c]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        run = [0, 0, 0]
        cur_s, cur_n = -1, 0
        for t, _turn, _f in full_discards(rec):
            s = t // 9 if t < 27 else -1
            cur_n = cur_n + 1 if s == cur_s and s >= 0 else 1
            cur_s = s
            if s >= 0:
                run[s] = max(run[s], cur_n)
        for s in range(3):
            if len(disc[s]) not in counts:
                continue
            base = counts.index(len(disc[s])) * 2
            g = base + (1 if run[s] >= 3 else 0)
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


# ------------------------------------------------------------------- B4
def b4(data):
    names = ["早巡在該色切 >=2 張么九側", "切 1 張", "沒切"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        cnt = [0, 0, 0]
        for t, turn, _f in full_discards(rec):
            if t < 27 and turn <= 6 and (t % 9 <= 2 or t % 9 >= 6):
                cnt[t // 9] += 1
        for s in range(3):
            g = 0 if cnt[s] >= 2 else (1 if cnt[s] == 1 else 2)
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


# ------------------------------------------------------------------- B5
def b5_count(data):
    names = ["最後 3 張手切裡 0 張在該色", "1 張", "2 張", "3 張"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        ted = [int(x) for x in rec["ted_seq"].split()[:3]]
        for s in range(3):
            c = sum(1 for t in ted if t < 27 and t // 9 == s)
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, c, x, (s * 9 + x) in wset))
    return pairs, names


def b5_which(data):
    names = ["三張都不在該色", "只有倒數第 1 張", "只有倒數第 2 張",
             "只有倒數第 3 張"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        ted = [int(x) for x in rec["ted_seq"].split()[:3]]
        if len(ted) < 3:
            continue
        for s in range(3):
            hits = [i for i, t in enumerate(ted) if t < 27 and t // 9 == s]
            if not hits:
                g = 0
            elif len(hits) == 1:
                g = hits[0] + 1
            else:
                continue
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


# ------------------------------------------------------------------- C1
def suit_counts(rec):
    c = [0, 0, 0]
    for t, _turn, _f in full_discards(rec):
        if t < 27:
            c[t // 9] += 1
    return c


def c1(data):
    names = ["該色捨 0-1 張（染疑）", "2-3 張", "4-6 張", "7 張以上"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        c = suit_counts(rec)
        if sum(c) < 9:                    # 捨牌太少，比例不穩
            continue
        for s in range(3):
            g = (0 if c[s] <= 1 else 1 if c[s] <= 3 else
                 2 if c[s] <= 6 else 3)
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


# ------------------------------------------------------------------- C2
def c2(data, cand):
    names = ["中張捨牌佔比 0-10%", "10-25%", "25-40%", "40% 以上"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        tot = mid = 0
        for t, _turn, _f in full_discards(rec):
            if t < 27:
                tot += 1
                mid += 2 <= t % 9 <= 6
        if tot < 8:
            continue
        r = mid / tot
        g = 0 if r < .10 else (1 if r < .25 else (2 if r < .40 else 3))
        for s in range(3):
            for x in range(9):
                if x in disc[s] or x not in cand:
                    continue
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs, names


# ------------------------------------------------------------------- C3
def c3key(rec):
    mid = hon = False
    for t, turn, _f in full_discards(rec):
        if turn > 3:
            break
        if t >= 27:
            hon = True
        elif 2 <= t % 9 <= 6:
            mid = True
    if not mid:
        return "早巡沒切中張"
    return "早巡切中張也切字牌" if hon else "早巡切中張且沒切字牌"


def decl5key(rec):
    d = int(rec["decl"])
    if d >= 27 or d % 9 != 4:
        return "其他宣言牌"
    return "宣言牌 5（手切）" if rec["decl_tedashi"] == "1" else "宣言牌 5（摸切）"


def main():
    data = load()
    H = len(data)
    out = ["# B 組 / C 組", "",
           "樣本 %d 個立直。牌張層級用 SMR（同號牌標準化）+ cluster "
           "bootstrap；手牌層級一手一觀測。候補牌排除現物。" % H,
           "",
           "B2（立直巡目 x 好型）已在 E 組做過，見 situation_tables.md。"]

    p, n = b1(data)
    t, _, _, _ = analyse(p, H, n, "B1　同色連續切",
                         "該門花色最長被連續切幾張。")
    out.append(t)
    p, n = b1_strat(data)
    t, _, _, _ = analyse(p, H, n, "B1　同色連續切（固定同色捨牌數後配對比較）",
                         "連切長的花色本來捨牌就多。同一層內比較才能看出"
                         "連切本身有沒有額外資訊。")
    out.append(t)

    out.append(hand_table("B3　5 切立直",
                          "把宣言牌是 5 的再拆成手切與摸切。",
                          data, decl5key,
                          ["宣言牌 5（手切）", "宣言牌 5（摸切）",
                           "其他宣言牌"]))

    p, n = b4(data)
    t, _, _, _ = analyse(p, H, n, "B4　早巡連切么九側（1-3 / 7-9）",
                         "第 6 巡以前在該色切了幾張么九側的牌。")
    out.append(t)

    p, n = b5_count(data)
    t, _, _, _ = analyse(p, H, n, "B5　最後三張手切裡有幾張在該色",
                         "訊號會不會疊加。")
    out.append(t)
    p, n = b5_which(data)
    t, _, _, _ = analyse(p, H, n, "B5　三張手切各自的獨立貢獻",
                         "只在恰好一張落在該色時計入，所以三者互斥可比。")
    out.append(t)

    p, n = c1(data)
    t, _, _, _ = analyse(p, H, n, "C1　混一色讀：該色被切了幾張",
                         "只取數字捨牌 >= 9 張的立直。")
    out.append(t)
    sub = [r for r in data if sum(suit_counts(r)) >= 9]
    out.append(hand_table(
        "C1　染疑手的手牌內容",
        "數字捨牌 >= 9 張、且有某一門幾乎沒切（<=1 張）者視為染疑。",
        sub, lambda r: ("染疑（有一門 <=1 張）" if min(suit_counts(r)) <= 1
                        else "非染疑"),
        ["染疑（有一門 <=1 張）", "非染疑"]))

    p, n = c2(data, set(range(2, 7)))
    t, _, _, _ = analyse(p, H, n, "C2　斷么讀：候補牌為中張 3-7",
                         "橫軸是對方捨牌裡中張的佔比。")
    out.append(t)
    p, n = c2(data, {0, 1, 7, 8})
    t, _, _, _ = analyse(p, H, n, "C2　斷么讀：候補牌為么九側 1/2/8/9",
                         "同上，但看么九側的候補牌。")
    out.append(t)

    out.append(hand_table(
        "C3　對對和讀：早巡切中張且不切字牌",
        "第 1-3 巡的捨牌內容。留著字牌又先切中張，是對對和／染手的典型。",
        data, c3key,
        ["早巡切中張且沒切字牌", "早巡切中張也切字牌", "早巡沒切中張"]))

    text = chr(10).join(out)
    Path("bc_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
