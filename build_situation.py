# -*- coding: utf-8 -*-
"""E 組：親／子、追立直、點況、副露者在場。

這一組的觀測單位是「一個立直」，各手互相獨立，所以直接用兩比例 z 檢定
（該類 vs 其餘）與整表的卡方獨立性檢定即可，不需要 bootstrap。
輸出多個結果變數：好型率、平均聽牌種類、聽字牌率、和了率、立直巡目。
"""
from pathlib import Path

import numpy as np
from scipy import stats as st

from build_shape import good
from build_tables import load


def ztest(a, na, b, nb):
    if not na or not nb:
        return float("nan")
    p = (a + b) / (na + nb)
    se = np.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    if se == 0:
        return float("nan")
    z = (a / na - b / nb) / se
    return 2 * (1 - st.norm.cdf(abs(z)))


def mark(p, k):
    if np.isnan(p):
        return "—"
    return "**是**" if p < 0.05 / k else ("(是)" if p < 0.05 else "否")


def table(title, note, data, keyfn, order):
    b = {k: [] for k in order}
    for rec in data:
        k = keyfn(rec)
        if k in b:
            b[k].append(rec)
    rows = [(k, v) for k, v in b.items() if len(v) >= 30]
    K = len(rows)
    tg = sum(sum(good(r) for r in v) for _k, v in rows)
    tn = sum(len(v) for _k, v in rows)
    tw = sum(sum(r["won"] == "1" for r in v) for _k, v in rows)

    out = ["", "### " + title, "", note, "",
           "| 分類 | n | 好型率 | p | 平均聽牌種類 | 聽字牌率 | 和了率 | p | "
           "平均立直巡目 |",
           "|---|---|---|---|---|---|---|---|---|"]
    obs_g, obs_w = [], []
    for k, v in rows:
        n = len(v)
        g = sum(good(r) for r in v)
        w = sum(r["won"] == "1" for r in v)
        hz = sum(any(int(x) >= 27 for x in r["waits"].split()) for r in v)
        nw = np.mean([len(r["waits"].split()) for r in v])
        tu = np.mean([int(r["turn"]) for r in v])
        obs_g.append([g, n - g])
        obs_w.append([w, n - w])
        out.append("| **%s** | %d | %.1f%% | %s | %.2f | %.1f%% | %.1f%% | "
                   "%s | %.1f |"
                   % (k, n, 100 * g / n, mark(ztest(g, n, tg - g, tn - n), K),
                      nw, 100 * hz / n, 100 * w / n,
                      mark(ztest(w, n, tw - w, tn - n), K), tu))
    if K > 1:
        c1, p1, _, _ = st.chi2_contingency(np.array(obs_g))
        c2, p2, _, _ = st.chi2_contingency(np.array(obs_w))
        out += ["", "全體：好型率 %.1f%%、和了率 %.1f%%（n=%d）。"
                "卡方檢定 好型 p=%s、和了 p=%s。"
                % (100 * tg / tn, 100 * tw / tn, tn,
                   "%.2g" % p1 if p1 >= 1e-4 else "<1e-4",
                   "%.2g" % p2 if p2 >= 1e-4 else "<1e-4")]
    return chr(10).join(out)


def main():
    data = load()
    out = ["# E 組：局況對立直內容的影響", "",
           "樣本 %d 個立直，一手一觀測。「好型」定義同 build_shape.py。"
           % len(data),
           "顯著欄：**是** 通過 Bonferroni 校正，(是) 只達名目 5%。"]

    out.append(table("E1　親立直 vs 子立直", "親家立直佔 29.8%（親連莊會重複）。",
                     data, lambda r: "親" if r["is_oya"] == "1" else "子",
                     ["親", "子"]))
    out.append(table("E2　追立直（本局第幾家立直）",
                     "第 2 家以後的立直是在已經有人立直的情況下押出去的。",
                     data,
                     lambda r: {"1": "先制（第 1 家）",
                                "2": "追立直（第 2 家）"}.get(
                                    r["riichi_order"], "第 3 家以後"),
                     ["先制（第 1 家）", "追立直（第 2 家）", "第 3 家以後"]))
    out.append(table("E3　點況（開局時的順位）",
                     "以該局開始時的點數排名分類。",
                     data, lambda r: {"1": "1 位", "2": "2 位", "3": "3 位",
                                      "4": "4 位"}[r["rank"]],
                     ["1 位", "2 位", "3 位", "4 位"]))
    out.append(table("E4　場上副露家數",
                     "立直當下已經有幾家副露（暗槓不算）。",
                     data, lambda r: {"0": "0 家", "1": "1 家"}.get(
                         r["open_players"], "2 家以上"),
                     ["0 家", "1 家", "2 家以上"]))
    out.append(table("附　立直巡目", "順帶看巡目本身與好型的關係。",
                     data, lambda r: ("1-6 巡" if int(r["turn"]) <= 6
                                      else ("7-9 巡" if int(r["turn"]) <= 9
                                            else ("10-12 巡"
                                                  if int(r["turn"]) <= 12
                                                  else "13 巡以後"))),
                     ["1-6 巡", "7-9 巡", "10-12 巡", "13 巡以後"]))

    text = chr(10).join(out)
    Path("situation_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
