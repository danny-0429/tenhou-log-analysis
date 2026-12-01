# -*- coding: utf-8 -*-
"""A1-A6：筋、中筋、片筋、裏スジ、またぎスジ、間四間。

危險度用 SMR（標準化比）：
    倍率 = 實際命中數 / 期望命中數
    期望值用「同號牌的全體被聽率」算，所以么九本來就少被聽的影響被扣掉。
    1.00 = 跟同號牌的平均一樣危險。

信賴區間用 cluster bootstrap（以「一手立直」為重抽單位），
因為同一手裡的多張候補牌高度相關，不能當獨立樣本。

候補牌一律排除現物（對方自己切過的牌）—— 那是振聽，必然安全，
留著會把「安全」那一類灌水。立直宣言牌算進捨牌集合。
"""
import csv
from pathlib import Path

import numpy as np

from build_tables import load

B = 1000            # bootstrap 次數
EARLY = 6           # 第幾巡以前算「早巡」
rng = np.random.default_rng(20240831)


def parse(rec):
    """回傳 (每門花色的捨牌號碼集合, 捨牌明細, 聽牌集合)。
    捨牌明細為 (suit, num, turn, is_tedashi)。"""
    seq = rec["disc_seq"].split()
    L = len(seq)
    det = []
    for j, tok in enumerate(seq, 1):
        t, flag = (int(x) for x in tok.split(":"))
        if t < 27:
            det.append((t // 9, t % 9, L - j + 1, flag))
    decl = int(rec["decl"])
    if decl < 27:                      # 宣言牌也是可見的捨牌
        det.append((decl // 9, decl % 9, L + 1, int(rec["decl_tedashi"])))
    disc = [set(), set(), set()]
    for s, n, _t, _f in det:
        disc[s].add(n)
    wset = {int(x) for x in rec["waits"].split()}
    return disc, det, wset


def smr(hits, opps, base):
    """hits/opps: (G, 9)。base: (9,) 每個號碼的全體被聽率。"""
    exp = (opps * base).sum(axis=1)
    obs = hits.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(exp > 0, obs / exp, np.nan)


def analyse(pairs, H, groups, title, note, extra=None):
    """pairs: list of (hand, group_idx, num_idx, hit)。回傳 markdown。"""
    G = len(groups)
    hits = np.zeros((H, G, 9))
    opps = np.zeros((H, G, 9))
    for h, g, n, hit in pairs:
        opps[h, g, n] += 1
        hits[h, g, n] += hit
    tot_h, tot_o = hits.sum(axis=(0, 1)), opps.sum(axis=(0, 1))
    base = np.divide(tot_h, tot_o, out=np.zeros(9), where=tot_o > 0)
    point = smr(hits.sum(0), opps.sum(0), base)

    boot = np.empty((B, G))
    for b in range(B):
        c = rng.multinomial(H, np.full(H, 1.0 / H)).astype(float)
        boot[b] = smr(np.einsum("h,hgn->gn", c, hits),
                      np.einsum("h,hgn->gn", c, opps), base)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)

    out = ["", "### " + title, "", note, "",
           "| 分類 | 候補牌數 | 被聽率 | 倍率(SMR) | 95% CI | 判定 |",
           "|---|---|---|---|---|---|"]
    for g, name in enumerate(groups):
        o = opps[:, g, :].sum()
        if o < 50:
            continue
        rate = 100 * hits[:, g, :].sum() / o
        if hi[g] < 1:
            verdict = "**顯著安全**"
        elif lo[g] > 1:
            verdict = "**顯著危險**"
        else:
            verdict = "無差異"
        out.append("| **%s** | %d | %.2f%% | **%.2f×** | [%.2f, %.2f] | %s |"
                   % (name, o, rate, point[g], lo[g], hi[g], verdict))
    if extra:
        out.append("")
        out.append(extra)
    return chr(10).join(out), point, lo, hi


# ------------------------------------------------------------------ A1-A3
def suji_protectors(n):
    """n 為 0-indexed。回傳擋住兩面路線所需的捨牌號碼（0-indexed）。"""
    p = []
    if n <= 5:                 # 上家側兩面 (n+1,n+2) 聽 n 與 n+3
        p.append(n + 3)
    if n >= 3:                 # 下家側兩面 (n-2,n-1) 聽 n-3 與 n
        p.append(n - 3)
    return p


def run_suji(data):
    mid, end = [], []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        for s in range(3):
            for n in range(9):
                if n in disc[s]:            # 現物，排除
                    continue
                p = suji_protectors(n)
                k = sum(1 for x in p if x in disc[s])
                hit = (s * 9 + n) in wset
                if n in (3, 4, 5):          # 中張 4,5,6
                    mid.append((h, k, n, hit))
                else:
                    end.append((h, min(k, 1), n, hit))
    return mid, end


# ------------------------------------------------------------------ A4-A5
OFFSETS = [-4, -3, -2, -1, 1, 2, 3, 4]
OFF_NAME = {-4: "-4", -3: "-3 (筋)", -2: "-2", -1: "-1",
            1: "+1", 2: "+2", 3: "+3 (筋)", 4: "+4"}


def run_offset(data, pick):
    """pick(turn, tedashi) -> bool，決定要用哪一批捨牌當基準點。"""
    pairs = []
    for h, rec in enumerate(data):
        disc, det, wset = parse(rec)
        for s, n, turn, ted in det:
            if not pick(turn, ted):
                continue
            for gi, k in enumerate(OFFSETS):
                m = n + k
                if not 0 <= m <= 8 or m in disc[s]:
                    continue
                pairs.append((h, gi, m, (s * 9 + m) in wset))
    return pairs


# ------------------------------------------------------------------ A6
def run_aida(data, musuji_only=False):
    pairs = []
    names = ["間四間（兩端都切）", "只切一端", "兩端都沒切"]
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        for s in range(3):
            for m in range(2, 7):               # 中間牌只能是 3-7
                if m in disc[s]:
                    continue
                if musuji_only:
                    p = suji_protectors(m)
                    if any(x in disc[s] for x in p):
                        continue
                c = (m - 2 in disc[s]) + (m + 2 in disc[s])
                g = 0 if c == 2 else (1 if c == 1 else 2)
                pairs.append((h, g, m, (s * 9 + m) in wset))
    return pairs, names


def main():
    data = load()
    H = len(data)
    out = ["# A1-A6：筋系讀牌法的實測", "",
           "樣本 %d 個立直。倍率為 SMR：實際命中 ÷ 期望命中，"
           "期望值按同號牌的全體被聽率計算，所以「么九本來就少被聽」"
           "的影響已經扣除。**1.00 = 跟同號牌平均一樣危險。**" % H,
           "候補牌排除現物；信賴區間為 cluster bootstrap（重抽立直手，%d 次）。"
           % B]

    mid, end = run_suji(data)
    t1, _, _, _ = analyse(mid, H, ["無筋", "片筋", "中筋（両筋）"],
                          "A1+A2+A3　中張 4/5/6 的筋",
                          "4 需要 1 和 7 都切過才算両筋，5 需要 2 和 8，"
                          "6 需要 3 和 9。只切一邊就是片筋。")
    out.append(t1)
    t2, _, _, _ = analyse(end, H, ["無筋", "筋"],
                          "A1　端寄り 1/2/3/7/8/9 的筋",
                          "這些牌只有一條兩面路線（1 只能來自 23、"
                          "9 只能來自 78），所以切一張就全擋住了。")
    out.append(t2)

    for name, pick, note in (
            ("A4　早巡捨牌（第 %d 巡以前）的相對位置剖面" % EARLY,
             lambda t, f: t <= EARLY,
             "以每一張早巡捨牌為基準點，看同色相對位置 ±1..±4 的危險度。"
             "裏スジ的各種版本都落在 ±1、±2、±4，筋在 ±3。"),
            ("A5　中後巡手切（第 %d 巡以後）的相對位置剖面" % (EARLY + 1),
             lambda t, f: t > EARLY and f == 1,
             "またぎスジ的主張：中後巡手切 N，則 ±1、±2 危險"
             "（5 手切 → 3-6、4-7）。"),
            ("A5 對照組　中後巡摸切", lambda t, f: t > EARLY and f == 0,
             "同樣位置但摸切。若またぎスジ成立，這組應該比手切弱。")):
        tb, _, _, _ = analyse(run_offset(data, pick), H,
                              [OFF_NAME[k] for k in OFFSETS], name, note)
        out.append(tb)

    pairs, names = run_aida(data)
    t6, _, _, _ = analyse(pairs, H, names, "A6　間四間",
                          "中間牌 m（3-7）的兩側 m-2 與 m+2 是否都被切過。")
    out.append(t6)
    pairs2, _ = run_aida(data, musuji_only=True)
    t6b, _, _, _ = analyse(pairs2, H, names, "A6　間四間（只看無筋的中間牌）",
                           "排除已經有筋保護的中間牌，避免和筋的效果混在一起。")
    out.append(t6b)

    text = chr(10).join(out)
    Path("suji_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
