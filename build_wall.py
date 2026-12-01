# -*- coding: utf-8 -*-
"""D 組：壁／ノーチャンス、寶牌周邊、生牌字牌、山讀。

「殘枚數」rem(t) = 4 - 場上可見枚數，可見的定義是防守方看得到的公開資訊：
四家的捨牌（含宣言牌）、副露中來自手牌的部分、寶牌指示牌。
立直者自己的暗牌不算，因為防守方看不到。

候補牌 X 的順子系待ち有三條路線：
    上側 (X+1, X+2)、下側 (X-2, X-1)、嵌張 (X-1, X+1)
每條路線的瓶頸 = 所需兩張牌裡殘枚數較少者。
chance = 所有有效路線裡最大的瓶頸值：
    0 -> ノーチャンス（順子系全滅，只剩單騎／雙碰）
    1 -> ワンチャンス     2 -> ツーチャンス     3+ -> 無壁
"""
from pathlib import Path

from build_suji import analyse, parse, suji_protectors
from build_tables import load


def rem_of(rec):
    return [4 - int(c) for c in rec["visible"]]


def chance_of(x, rem, s):
    best = -1
    for a, b in ((x + 1, x + 2), (x - 2, x - 1), (x - 1, x + 1)):
        if 0 <= a <= 8 and 0 <= b <= 8:
            best = max(best, min(rem[s * 9 + a], rem[s * 9 + b]))
    return max(best, 0)


CH = ["ノーチャンス（0）", "ワンチャンス（1）", "ツーチャンス（2）", "無壁（3+）"]


def run_wall(data, musuji_only=False):
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        rem = rem_of(rec)
        for s in range(3):
            for x in range(9):
                if x in disc[s]:
                    continue
                if musuji_only and any(p in disc[s]
                                       for p in suji_protectors(x)):
                    continue
                g = min(chance_of(x, rem, s), 3)
                pairs.append((h, g, x, (s * 9 + x) in wset))
    return pairs


def run_remaining(data):
    """D5 山讀：候補牌自己的殘枚數。"""
    names = ["殘 0", "殘 1", "殘 2", "殘 3", "殘 4"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        rem = rem_of(rec)
        for s in range(3):
            for x in range(9):
                if x in disc[s]:
                    continue
                pairs.append((h, rem[s * 9 + x], x, (s * 9 + x) in wset))
    return pairs, names


def run_dora(data):
    names = ["寶牌本身", "寶牌 ±1", "寶牌 ±2", "離寶牌 3 以上"]
    pairs = []
    for h, rec in enumerate(data):
        disc, _det, wset = parse(rec)
        dora = {int(x) for x in rec["dora"].split()}
        for s in range(3):
            for x in range(9):
                t = s * 9 + x
                if x in disc[s]:
                    continue
                if t in dora:
                    g = 0
                elif any(0 <= x + k <= 8 and s * 9 + x + k in dora
                         for k in (-1, 1)):
                    g = 1
                elif any(0 <= x + k <= 8 and s * 9 + x + k in dora
                         for k in (-2, 2)):
                    g = 2
                else:
                    g = 3
                pairs.append((h, g, x, t in wset))
    return pairs, names


def run_honor(data):
    """D4：字牌依可見枚數分類。可見枚數含立直者自己切的那些，
    但候補牌必須排除現物，否則「見得多」那幾類會被必然安全的現物灌爆。"""
    names = ["生牌（0 枚見）", "1 枚見", "2 枚見", "3 枚見"]
    pairs = []
    for h, rec in enumerate(data):
        seen = [int(c) for c in rec["visible"]]
        own = {int(tok.split(":")[0]) for tok in rec["disc_seq"].split()}
        own.add(int(rec["decl"]))
        wset = {int(x) for x in rec["waits"].split()}
        for t in range(27, 34):
            if seen[t] >= 4 or t in own:          # 全見或現物，排除
                continue
            pairs.append((h, min(seen[t], 3), t - 27, t in wset))
    return pairs, names


def main():
    data = load()
    H = len(data)
    out = ["# D 組：壁、寶牌、生牌字牌、山讀", "",
           "樣本 %d 個立直。倍率為 SMR（同號牌標準化），"
           "信賴區間為 cluster bootstrap 重抽立直手。" % H,
           "候補牌排除現物。可見枚數不含立直者的暗牌。"]

    t, _, _, _ = analyse(run_wall(data), H, CH, "D1+D2　壁／ノーチャンス",
                         "順子系三條路線裡最寬鬆的那條，其瓶頸還剩幾枚。")
    out.append(t)
    t, _, _, _ = analyse(run_wall(data, musuji_only=True), H, CH,
                         "D1+D2　壁（只看無筋的候補牌）",
                         "排除有筋保護的牌，把壁的效果和筋分開。")
    out.append(t)
    p, n = run_remaining(data)
    t, _, _, _ = analyse(p, H, n, "D5　山讀：候補牌自己的殘枚數",
                         "殘 0 表示該牌四枚全見，對方不可能單騎或雙碰。")
    out.append(t)
    p, n = run_dora(data)
    t, _, _, _ = analyse(p, H, n, "D3　寶牌周邊",
                         "候補牌與寶牌的距離（同花色）。")
    out.append(t)
    p, n = run_honor(data)
    t, _, _, _ = analyse(p, H, n, "D4　字牌的可見枚數",
                         "生牌字牌是不是真的比較危險。")
    out.append(t)

    text = chr(10).join(out)
    Path("wall_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
