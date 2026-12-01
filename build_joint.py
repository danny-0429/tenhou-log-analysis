# -*- coding: utf-8 -*-
"""第一打 × 立直宣言牌 的聯合條件分析。

同色/異色一律以**宣言牌的花色**為基準（防守時宣言牌才是主要參照）。
第一打的貢獻拆成三類：打字牌 / 打與宣言牌同色的數字 / 打異色的數字。

另外做一張「三花色比較表」：當第一打與宣言牌都是數字牌時，把三個花色
依角色分成 宣言牌色 / 第一打色 / 第三色，看聽牌分別落在哪裡。
"""
import csv
from pathlib import Path

from build_tables import COLS, GROUPS, group_of, load, pct

DECL_GROUPS = ["1/9", "2/8", "3-7", "字"]


def cat(first, decl):
    if first >= 27:
        return "第一打字牌"
    if decl >= 27:
        return "第一打數字"
    return "第一打同色" if first // 9 == decl // 9 else "第一打異色"


def row_keys():
    keys = []
    for g in ("1/9", "2/8", "3-7"):
        for c in ("第一打字牌", "第一打同色", "第一打異色"):
            keys.append((g, c))
    for c in ("第一打字牌", "第一打數字"):
        keys.append(("字", c))
    return keys


def joint(data):
    rows = row_keys()
    same = {r: {c: [0, 0] for c in COLS} for r in rows}
    diff = {r: {c: [0, 0] for c in COLS} for r in rows}
    n = {r: 0 for r in rows}
    nw = {r: 0 for r in rows}
    anyc = {r: [0, 0, 0, 0] for r in rows}

    for rec in data:
        first, decl = int(rec["first"]), int(rec["decl"])
        if first < 0:
            continue
        wset = {int(x) for x in rec["waits"].split()}
        key = (group_of(decl), cat(first, decl))
        n[key] += 1
        nw[key] += len(wset)

        if decl >= 27:
            same[key]["字"][1] += 1
            same[key]["字"][0] += any(t >= 27 for t in wset)
            anyc[key][0] += any(t >= 27 for t in wset)
            anyc[key][1] += 1
            for s in range(3):
                for k in range(9):
                    diff[key][str(k + 1)][1] += 1
                    diff[key][str(k + 1)][0] += (s * 9 + k) in wset
                anyc[key][2] += any(s * 9 + k in wset for k in range(9))
                anyc[key][3] += 1
            continue

        suit = decl // 9
        for k in range(9):
            same[key][str(k + 1)][1] += 1
            same[key][str(k + 1)][0] += (suit * 9 + k) in wset
        anyc[key][0] += any(suit * 9 + k in wset for k in range(9))
        anyc[key][1] += 1
        for s in range(3):
            if s == suit:
                continue
            for k in range(9):
                diff[key][str(k + 1)][1] += 1
                diff[key][str(k + 1)][0] += (s * 9 + k) in wset
            anyc[key][2] += any(s * 9 + k in wset for k in range(9))
            anyc[key][3] += 1
        diff[key]["字"][1] += 1
        diff[key]["字"][0] += any(t >= 27 for t in wset)
    return rows, same, diff, n, nw, anyc


def three_suits(data):
    """第一打與宣言牌都是數字牌時，依花色角色拆解。"""
    roles_x = ["宣言牌色", "第一打色", "第三色"]   # 兩者異色
    roles_s = ["該色（兩者同色）", "其他兩色"]      # 兩者同色
    tab = {r: {c: [0, 0] for c in COLS} for r in roles_x + roles_s}
    n = {"異色": 0, "同色": 0}
    for rec in data:
        first, decl = int(rec["first"]), int(rec["decl"])
        if first < 0 or first >= 27 or decl >= 27:
            continue
        wset = {int(x) for x in rec["waits"].split()}
        fs, ds = first // 9, decl // 9
        honor = any(t >= 27 for t in wset)
        if fs == ds:
            n["同色"] += 1
            for k in range(9):
                tab[roles_s[0]][str(k + 1)][1] += 1
                tab[roles_s[0]][str(k + 1)][0] += (ds * 9 + k) in wset
            for s in range(3):
                if s == ds:
                    continue
                for k in range(9):
                    tab[roles_s[1]][str(k + 1)][1] += 1
                    tab[roles_s[1]][str(k + 1)][0] += (s * 9 + k) in wset
            for r in roles_s:
                tab[r]["字"][1] += 1
                tab[r]["字"][0] += honor
        else:
            n["異色"] += 1
            third = 3 - fs - ds
            for role, s in zip(roles_x, (ds, fs, third)):
                for k in range(9):
                    tab[role][str(k + 1)][1] += 1
                    tab[role][str(k + 1)][0] += (s * 9 + k) in wset
                tab[role]["字"][1] += 1
                tab[role]["字"][0] += honor
    return tab, roles_x, roles_s, n


def table(title, note, rows, tab, n, nw, label="宣言牌 / 第一打", cols=None,
          show_avg=True):
    cols = cols or COLS
    head = "| %s | n | " % label + " | ".join(cols)
    head += " | 平均聽牌 |" if show_avg else " |"
    out = ["", "### " + title, "", note, "", head,
           "|---|---|" + "---|" * len(cols) + ("---|" if show_avg else "")]
    for r in rows:
        name = "%s ｜ %s" % r if isinstance(r, tuple) else r
        cells = " | ".join(pct(tab[r][c]) for c in cols)
        line = "| **%s** | %d | %s |" % (name, n[r], cells)
        if show_avg:
            line += " %s |" % ("%.2f" % (nw[r] / n[r]) if n.get(r) else "—")
        out.append(line)
    return chr(10).join(out)


def main():
    data = load()
    rows, same, diff, n, nw, anyc = joint(data)

    out = ["# 第一打 × 立直宣言牌（聯合條件）", "",
           "樣本 %d 個立直。同色/異色一律以**宣言牌**的花色為基準。"
           % sum(n.values()),
           "數字為「聽牌集合包含該牌」的機率，單位 %。列不加總為 100%。"]
    out.append(table("表一：同色（宣言牌的花色）",
                     "宣言牌是字牌的列，「字」欄為聽任一字牌的機率。",
                     rows, same, n, nw))
    out.append(table("表二：異色（單一個非宣言牌花色）",
                     "「字」欄為聽任一字牌的機率。", rows, diff, n, nw))

    out += ["", "### 摘要：同色 vs 異色", "",
            "| 宣言牌 / 第一打 | n | 聽同色任一張 | 聽某一異色任一張 | 倍率 |",
            "|---|---|---|---|---|"]
    for r in rows:
        a, b, c, d = anyc[r]
        if not b or not d:
            continue
        s_p, d_p = 100.0 * a / b, 100.0 * c / d
        out.append("| **%s ｜ %s** | %d | %.1f%% | %.1f%% | %.2f× |"
                   % (r[0], r[1], b, s_p, d_p, s_p / d_p))

    tab, rx, rs, n3 = three_suits(data)
    n3rows = {r: n3["異色"] for r in rx}
    n3rows.update({r: n3["同色"] for r in rs})
    nw3 = {r: 0 for r in rx + rs}
    for r in nw3:
        nw3[r] = 0
    hon = pct(tab[rx[0]]["字"])
    num_cols = COLS[:-1]
    out.append(table("表三：三花色角色比較（第一打與宣言牌**異色**時）",
                     "第一打和宣言牌指向兩個不同花色，第三色是兩者都沒碰過的。"
                     "聽字牌的機率是整手的性質、與花色角色無關，"
                     "這個子群體為 %s%%，故不重複列出。" % hon,
                     rx, tab, n3rows, nw3, "花色角色", num_cols, False))
    out.append(table("表四：兩者**同色**時",
                     "第一打和宣言牌落在同一個花色。",
                     rs, tab, n3rows, nw3, "花色角色", num_cols, False))
    out += ["", "### 花色角色的危險度指數", "",
            "把每個角色 1-9 欄加總（等於「聽牌落在該花色的期望張數 × 100」），"
            "數字越大越危險：", "",
            "| 情形 | 花色角色 | 指數 | 相對第三色 |", "|---|---|---|---|"]
    base = sum(tab["第三色"][c][0] / tab["第三色"][c][1] for c in num_cols) * 100
    for grp, roles in (("第一打與宣言牌異色", rx), ("兩者同色", rs)):
        for r in roles:
            v = sum(tab[r][c][0] / tab[r][c][1] for c in num_cols) * 100
            out.append("| %s | %s | %.1f | %.2f× |" % (grp, r, v, v / base))
    out = [ln for ln in out]

    text = "\n".join(out).replace("| — |\n", "|\n")
    Path("joint_tables.md").write_text(text, encoding="utf-8")
    print(text)

    with open("joint_same_suit.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["宣言牌", "第一打", "n"] + COLS)
        for r in rows:
            w.writerow(list(r) + [n[r]] + [pct(same[r][c]) for c in COLS])
    with open("joint_diff_suit.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["宣言牌", "第一打", "n"] + COLS)
        for r in rows:
            w.writerow(list(r) + [n[r]] + [pct(diff[r][c]) for c in COLS])


if __name__ == "__main__":
    main()
