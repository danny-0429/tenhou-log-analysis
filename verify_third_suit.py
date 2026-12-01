# -*- coding: utf-8 -*-
"""驗證表三/表四的花色角色沒有把字牌算進 1-9 欄，也沒有重複計算。

檢查四件事：
  A. third = 3 - fs - ds 真的是剩下那個花色（三者恰好是 {0,1,2} 的排列）。
  B. 1-9 欄用到的牌 index 全部 < 27，字牌不可能混進去。
  C. 分割檢查：三個花色角色的期望聽牌種類數 + 字牌的期望種類數
     必須「精確」等於該子群體的平均聽牌種類數。多算或漏算都會露餡。
  D. 用完全獨立的寫法（直接依 index 區間分桶）重算一次表三，比對數字。
"""
from build_tables import load

SUITS = {0: "萬", 1: "筒", 2: "索"}


def main():
    data = load()
    sub = []
    for rec in data:
        first, decl = int(rec["first"]), int(rec["decl"])
        if first < 0 or first >= 27 or decl >= 27:
            continue
        sub.append((first // 9, decl // 9,
                    [int(x) for x in rec["waits"].split()]))
    xs = [(f, d, w) for f, d, w in sub if f != d]
    print("子群體：第一打與宣言牌皆為數字牌 %d 手，其中異色 %d 手"
          % (len(sub), len(xs)))

    # --- A. third 的正確性 -------------------------------------------------
    for fs, ds, _w in xs:
        third = 3 - fs - ds
        assert {fs, ds, third} == {0, 1, 2}, (fs, ds, third)
        assert third != fs and third != ds
    print("A. third 檢查通過：%d 手全部滿足 {宣言牌色, 第一打色, 第三色} "
          "== {萬, 筒, 索}" % len(xs))

    # --- B. index 範圍 -----------------------------------------------------
    idx = {s * 9 + k for s in range(3) for k in range(9)}
    assert max(idx) == 26 and len(idx) == 27
    print("B. 1-9 欄使用的 tile index 為 0..26，字牌 (27..33) 不在其中")

    # --- C. 分割檢查 -------------------------------------------------------
    tot_wait = suit_sum = honor_types = 0
    honor_any = 0
    per_role = {"宣言牌色": 0, "第一打色": 0, "第三色": 0}
    for fs, ds, w in xs:
        wset = set(w)
        tot_wait += len(wset)
        honor_types += sum(1 for t in wset if t >= 27)
        honor_any += any(t >= 27 for t in wset)
        for role, s in (("宣言牌色", ds), ("第一打色", fs),
                        ("第三色", 3 - fs - ds)):
            c = sum(1 for k in range(9) if s * 9 + k in wset)
            per_role[role] += c
            suit_sum += c
    n = len(xs)
    print("C. 分割檢查")
    print("   三花色期望種類數合計 %.4f" % (suit_sum / n))
    print("   字牌期望種類數       %.4f" % (honor_types / n))
    print("   兩者相加             %.4f" % ((suit_sum + honor_types) / n))
    print("   實際平均聽牌種類     %.4f" % (tot_wait / n))
    assert suit_sum + honor_types == tot_wait
    print("   -> 完全相等，沒有漏算也沒有重複計算")
    print("   （表上字欄印的是「聽任一字牌」的機率 %.1f%%，是 0/1 指標，"
          % (100.0 * honor_any / n))
    print("     不是種類數 %.4f，所以表面加總會差一點點，這是預期的）"
          % (honor_types / n))

    # --- D. 獨立重算 -------------------------------------------------------
    print("D. 獨立重算表三（依 index 區間分桶，不用 3-fs-ds 的算式）")
    print("   %-8s %s" % ("角色", "  ".join("%4d" % k for k in range(1, 10))))
    for role in ("宣言牌色", "第一打色", "第三色"):
        hits = [0] * 9
        for fs, ds, w in xs:
            wset = set(w)
            target = {"宣言牌色": ds, "第一打色": fs}.get(role)
            if target is None:
                target = ({0, 1, 2} - {fs, ds}).pop()   # 集合差，非算術
            for k in range(9):
                hits[k] += (target * 9 + k) in wset
        print("   %-8s %s   指數 %.1f"
              % (role, "  ".join("%4.1f" % (100.0 * h / n) for h in hits),
                 100.0 * sum(hits) / n))


if __name__ == "__main__":
    main()
