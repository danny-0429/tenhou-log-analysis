# -*- coding: utf-8 -*-
"""A4/A6 的嚴謹對照版。

原本的剖面是拿「同號牌在各種相對位置的平均」當基準，所以 +4 顯示 1.35x
可能只代表「沒有被保護」，而不是真的比無關聯的牌危險。這裡改用
**同色附近完全沒有早巡捨牌** 當參照組，並且一張候補牌只歸一類
（只有單一相對位置命中才納入），避免重疊。

間四間同樣要控制「該門花色捨牌多寡」—— 兩端都切過的花色本來就捨牌多，
整門本來就比較安全。所以依同色捨牌數分層比較。
"""
from pathlib import Path

from build_suji import B, EARLY, analyse, parse, suji_protectors
from build_tables import load

OFFS = [1, 2, 3, 4]


def run_offset_ref(data):
    names = ["無（±1~±4 都沒有）"] + ["只有 ±%d%s" % (k, "（筋）" if k == 3
                                                    else "") for k in OFFS]
    pairs = []
    for h, rec in enumerate(data):
        disc, det, wset = parse(rec)
        early = [set(), set(), set()]
        for s, n, turn, _f in det:
            if turn <= EARLY:
                early[s].add(n)
        for s in range(3):
            for m in range(9):
                if m in disc[s]:
                    continue
                present = [k for k in OFFS
                           if (m - k in early[s]) or (m + k in early[s])]
                if not present:
                    g = 0
                elif len(present) == 1:
                    g = OFFS.index(present[0]) + 1
                else:
                    continue                    # 多重命中，排除
                pairs.append((h, g, m, (s * 9 + m) in wset))
    return pairs, names


def run_aida_strat(data):
    buckets = [(0, 3), (4, 5), (6, 9)]
    names = []
    for lo, hi in buckets:
        names += ["同色捨%d-%d ｜ 間四間" % (lo, hi),
                  "同色捨%d-%d ｜ 兩端都沒切" % (lo, hi)]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        for s in range(3):
            cnt = len(disc[s])
            bi = next((i for i, (lo, hi) in enumerate(buckets)
                       if lo <= cnt <= hi), None)
            if bi is None:
                continue
            for m in range(2, 7):
                if m in disc[s]:
                    continue
                if any(x in disc[s] for x in suji_protectors(m)):
                    continue                    # 只看無筋，排除筋的干擾
                c = (m - 2 in disc[s]) + (m + 2 in disc[s])
                if c == 2:
                    g = bi * 2
                elif c == 0:
                    g = bi * 2 + 1
                else:
                    continue
                pairs.append((h, g, m, (s * 9 + m) in wset))
    return pairs, names


def run_aida_v2(data):
    """間四間的另一種讀法：兩張捨牌相隔 5（中間夾 4 張），看夾在中間的牌。
    此時 N+1 與 N+4 無筋、N+2 與 N+3 反而有筋保護。"""
    names = ["夾在中間且無筋（N+1 / N+4）", "夾在中間但有筋（N+2 / N+3）",
             "對照：同色無此結構且無筋"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        for s in range(3):
            inner, outer = set(), set()
            for n in range(9):
                if n + 5 <= 8 and n in disc[s] and n + 5 in disc[s]:
                    outer.update([n + 1, n + 4])
                    inner.update([n + 2, n + 3])
            for m in range(9):
                if m in disc[s]:
                    continue
                protected = any(x in disc[s] for x in suji_protectors(m))
                if m in outer and not protected:
                    g = 0
                elif m in inner:
                    g = 1
                elif m not in outer and m not in inner and not protected:
                    g = 2
                else:
                    continue
                pairs.append((h, g, m, (s * 9 + m) in wset))
    return pairs, names


def main():
    data = load()
    H = len(data)
    out = ["# A4 / A6 的嚴謹對照版", "",
           "樣本 %d 個立直，bootstrap %d 次。" % (H, B)]

    pairs, names = run_offset_ref(data)
    t, _, _, _ = analyse(pairs, H, names,
                         "A4　以「附近完全沒有早巡捨牌」為參照組",
                         "一張候補牌只在恰好有單一相對位置命中時才計入，"
                         "所以各組互斥。參照組本身的 SMR 就是基準線。")
    out.append(t)

    pairs, names = run_aida_strat(data)
    t2, _, _, _ = analyse(pairs, H, names,
                          "A6　間四間（依同色捨牌數分層，且只看無筋）",
                          "同層內比較才有意義：兩端都切過的花色本來捨牌就多，"
                          "整門會因為同色壓制而顯得安全。")
    out.append(t2)

    pairs, names = run_aida_v2(data)
    t3, _, _, _ = analyse(pairs, H, names,
                          "A6 版本二　兩張捨牌相隔 5（中間夾 4 張）",
                          "間四間的另一種讀法。中間四張裡，N+1 與 N+4 沒有"
                          "筋保護，N+2 與 N+3 反而正好被對側的捨牌保護。")
    out.append(t3)

    text = chr(10).join(out)
    Path("suji_ref_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

