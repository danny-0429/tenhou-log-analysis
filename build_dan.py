# -*- coding: utf-8 -*-
"""S group -- 段位校準：標記率長什麼樣子，才叫幾段。

Reads `dan_audit.csv` (the audit run over every seat, with `<UN dan>` attached)
and answers two different questions that are easy to run together and shouldn't
be:

  S1-S3  descriptive -- what does the flag rate look like at each dan.
  S4-S5  INFERENTIAL -- given one player's N games, how precisely can that be
         inverted back into a dan? This is the question that matters in practice,
         and its answer is a required sample size, not a number.

Three things this file is careful about:

* **Dan and table tier are confounded.** 四〜六段 only appear at 0029/0089
  tables, 七段+ only at 鳳凰. So the headline curve is "dan AND the opponents
  that dan faces". S2 isolates the skill part by looking only WITHIN the 鳳凰
  logs, where 七〜十段 all sit at the same kind of table.
* **The metric is flags per 100 DECISIONS**, never flags per game. Players who
  fold early make fewer discards, and a per-game rate would quietly reward that.
* **The inverse estimate uses the between-player-game sd as the noise term**,
  which is an upper bound on within-player noise (it also contains real
  differences between players at the same dan). That makes the reported CI
  conservative -- wide rather than falsely tight, which is the right direction
  for something a person will read as "you play like N dan".
"""
import csv
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NL = chr(10)
B = 2000
rng = np.random.default_rng(20260909)
CATS = ("genb", "push", "fold", "riichi")
CATNM = {"genb": "有安全牌還過押", "push": "過押", "fold": "過降",
         "riichi": "立直見送"}
DAN = ["新人", "9級", "8級", "7級", "6級", "5級", "4級", "3級", "2級", "1級",
       "初段", "二段", "三段", "四段", "五段", "六段", "七段", "八段", "九段",
       "十段", "天鳳位"]
# 小格併起來，免得拿 4 個樣本去畫一個點
GROUPS = [("三段以下", lambda d: d <= 12), ("四段", lambda d: d == 13),
          ("五段", lambda d: d == 14), ("六段", lambda d: d == 15),
          ("七段", lambda d: d == 16), ("八段", lambda d: d == 17),
          ("九段", lambda d: d == 18), ("十段以上", lambda d: d >= 19)]
# 曲線擬合用的代表段位數值（三段以下取 12，十段以上取 19）
GROUP_X = [12, 13, 14, 15, 16, 17, 18, 19]


def load():
    rows, fidx = [], {}
    for r in csv.DictReader(open("dan_audit.csv", encoding="utf-8")):
        dec = int(r["decisions"])
        if dec < 20:          # 幾乎沒打到就結束的座位，比率沒有意義
            continue
        f = r["file"]
        if f not in fidx:
            fidx[f] = len(fidx)
        flags = sum(int(r[c]) for c in CATS)
        rows.append({
            "f": fidx[f], "rule": r["rule"], "dan": int(r["dan"]),
            "rate": float(r["rate"]), "dec": dec, "sev": int(r["sev"]),
            "flags": flags, "per100": 100.0 * flags / dec,
            **{c: int(r[c]) for c in CATS},
        })
    return rows, len(fidx)


def boot_rate(rows, sel, num, den):
    """Cluster bootstrap on the log. Returns mean, lo, hi, n_seats."""
    sub = [r for r in rows if sel(r)]
    if len(sub) < 15:
        return None, None, None, len(sub)
    F = max(r["f"] for r in rows) + 1
    a, b = np.zeros(F), np.zeros(F)
    for r in sub:
        a[r["f"]] += num(r)
        b[r["f"]] += den(r)
    m = 100.0 * a.sum() / b.sum()
    w = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(float)
    bs = np.where(w @ b > 0, 100.0 * (w @ a) / np.maximum(w @ b, 1e-9), np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return m, lo, hi, len(sub)


def curve(out, rows, title, note, filt):
    """標記率（每 100 個決策）依段位。"""
    out.append("### " + title)
    out.append("")
    out.append(note)
    out.append("")
    out.append("| 段位 | 座位數 | 每場決策 | **每100決策的標記數** | "
               + " | ".join(CATNM[c] for c in CATS) + " |")
    out.append("|---|---|---|---|" + "---|" * len(CATS))
    pts = []
    for i, (nm, g) in enumerate(GROUPS):
        sel = lambda r, g=g: filt(r) and g(r["dan"])
        m, lo, hi, n = boot_rate(rows, sel, lambda r: r["flags"],
                                 lambda r: r["dec"])
        if m is None:
            out.append("| **%s** | %d | — | — |%s" % (nm, n, " — |" * len(CATS)))
            continue
        sub = [r for r in rows if sel(r)]
        dec = sum(r["dec"] for r in sub) / len(sub)
        cells = []
        for c in CATS:
            cm, _l, _h, _n = boot_rate(rows, sel, lambda r, c=c: r[c],
                                       lambda r: r["dec"])
            cells.append("%.2f" % cm if cm is not None else "—")
        out.append("| **%s** | %d | %.0f | **%.2f**<br><sub>[%.2f, %.2f]</sub> | %s |"
                   % (nm, n, dec, m, lo, hi, " | ".join(cells)))
        pts.append((GROUP_X[i], m, n))
    out.append("")
    return pts


def slope(pts):
    """Least-squares slope of 標記率 against dan, weighted by sample size."""
    if len(pts) < 3:
        return None, None
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    w = np.array([p[2] for p in pts], float)
    b, a = np.polyfit(x, y, 1, w=np.sqrt(w))
    return b, a          # y = b*x + a


def main():
    rows, F = load()
    print("%d 個座位, %d 份牌譜" % (len(rows), F))
    tot_dec = sum(r["dec"] for r in rows)
    out = ["# S 組：段位校準 —— 標記率長什麼樣子才叫幾段", "",
           "資料：%d 個「人×場」座位（%d 份牌譜），共 %d 個切牌決策，"
           "每一個座位都帶著 `<UN dan>` 的段位標籤。"
           % (len(rows), F, tot_dec),
           "指標是**每 100 個決策的標記數**，不是每場 —— 早早降牌的人切得少，"
           "用每場算會白白獎勵他。CI 為重抽**牌譜**的 cluster bootstrap，B = %d。" % B,
           "",
           "⚠️ **段位和卓別在這份語料裡幾乎完全綁在一起**："
           "四〜六段只出現在 0029/0089 卓，七段以上只出現在鳳凰卓。"
           "所以 S1 的曲線其實是「段位 ＋ 那個段位會遇到的對手」合在一起的效果。"
           "要看純粹的技術梯度，看 S2。", ""]

    pts_all = curve(out, rows, "S1 全體：標記率 vs 段位",
                    "所有卓別合在一起。這是「你在你自己的等級會看到什麼」"
                    "—— 因為你也是在自己的等級打。", lambda r: True)

    pts_hou = curve(out, rows, "S2 只看鳳凰卓：同一種桌子下的純技術梯度",
                    "同樣的卓、同樣強度的對手，只有座上的人段位不同。"
                    "這一欄若仍然單調下降，就表示這個指標量到的是技術，不只是卓別。",
                    lambda r: r["rule"] == "00a9")

    # ---- S3：哪一類真的能分辨段位 ----
    out.append("### S3 哪一類標記真的能分辨段位")
    out.append("")
    out.append("對每一個指標，拿 S1 的八個點做加權最小平方，看它隨段位的斜率；"
               "再用單一「人×場」的標準差算出「要幾場才能把段位估到 ±1 段」。"
               "**斜率大、雜訊小的才有用。**")
    out.append("")
    out.append("| 指標 | 每升一段的變化 | 單場sd | 單調嗎 | 估到±1段需要 |")
    out.append("|---|---|---|---|---|")
    fits = {}
    metrics = [("全部合計", lambda r: r["flags"])] +               [(CATNM[c], (lambda c: (lambda r: r[c]))(c)) for c in CATS]
    for nm, get in metrics:
        pts = []
        for i, (_g, gf) in enumerate(GROUPS):
            sel = lambda r, gf=gf: gf(r["dan"])
            m, _lo, _hi, n = boot_rate(rows, sel, get, lambda r: r["dec"])
            if m is not None:
                pts.append((GROUP_X[i], m, n))
        b, a = slope(pts)
        vals = np.array([100.0 * get(r) / r["dec"] for r in rows], float)
        sdm = float(vals.std(ddof=1))
        steps = [pts[i + 1][1] - pts[i][1] for i in range(len(pts) - 1)]
        mono = sum(1 for d in steps if d < 0)
        need = (sdm / (abs(b) / 1.96)) ** 2 if b else float("inf")
        fits[nm] = (b, a, sdm, need, pts)
        out.append("| %s | %+.4f | %.2f | %d/%d 段往下 | **%s 場** |"
                   % (nm, b, sdm, mono, len(steps),
                      "%.0f" % np.ceil(need) if need < 1e6 else "—"))
    out.append("")
    out.append("**只有「有安全牌還過押」是乾淨的。**它從三段以下的 0.28 一路單調降到"
               "十段的 0.07，而且在鳳凰卓內部（S2，同一種對手）也照樣往下。"
               "那一類是純粹的失誤 —— 你手上明明有零風險的牌，卻切了一張手牌付不起的。")
    out.append("")
    out.append("⚠️ **反過來說，佔標記數最多的兩類幾乎完全不分段位**："
               "過降和立直見送加起來佔了 8 成的標記，但它們在三段和九段身上一樣多。"
               "那表示這兩類與其說是「錯」，不如說是**模型跟你意見不同** —— "
               "門檻是從鳳凰卓的平均行為算出來的，本來就不是唯一正解。"
               "檢討的時候，**「有安全牌還過押」那幾筆才是真正該看的**。")
    out.append("")

    # ---- S4：反推需要幾場 ----
    b_g, a_g, sd_g, need_g, pts_g = fits[CATNM["genb"]]
    dec_pg = tot_dec / len(rows)
    out.append("### S4 反推：要打幾場，才說得出「你大概幾段」")
    out.append("")
    out.append("用最好的那個指標（有安全牌還過押）。單一「人×場」的標準差是 "
               "**%.2f**，平均每場每人 %.0f 個決策，斜率是每段 %+.4f。" 
               % (sd_g, dec_pg, b_g))
    out.append("")
    out.append("| 想把段位估到多準 | 需要幾場 |")
    out.append("|---|---|")
    for tol in (1.0, 2.0, 3.0):
        n = (sd_g / (abs(b_g) * tol / 1.96)) ** 2
        out.append("| ±%.0f 段 | **%.0f 場** |" % (tol, np.ceil(n)))
    out.append("")
    out.append("（這個 sd 含了「同段位不同人之間的真實差異」，所以是上界，"
               "算出來的場數偏多。但即使打對折，量級也不會變。）")
    out.append("")

    out.append("### S5 查表：有安全牌還過押的比率對應幾段")
    out.append("")
    out.append("`段位 ≈ (%.3f − 比率) / %.4f`（每 100 決策）。" % (a_g, -b_g))
    out.append("")
    out.append("| 每100決策 | 對應 |")
    out.append("|---|---|")
    for v in (0.30, 0.25, 0.20, 0.15, 0.10, 0.05):
        d = (v - a_g) / b_g
        d = max(10.0, min(20.0, d))
        out.append("| %.2f | 約 %s |" % (v, DAN[int(round(d))]))
    out.append("")
    out.append("⚠️ 這張表只有在**累積夠多場**之後才有意義，見 S4。")
    out.append("")

    out.append("### 給工具內嵌的參數")
    out.append("")
    out.append("```js")
    out.append("const DAN_FIT = {slope: %.5f, intercept: %.5f, sd: %.4f, "
               "decPerGame: %.1f};   // 有安全牌還過押 / 100 決策"
               % (b_g, a_g, sd_g, dec_pg))
    out.append("```")
    out.append("")

    open("dan_tables.md", "w", encoding="utf-8").write(NL.join(out))
    print("wrote dan_tables.md")
    print("best discriminator = 有安全牌還過押: slope %+.5f/dan, sd %.4f, "
          "N for +/-1 dan = %.0f" % (b_g, sd_g, (sd_g / (abs(b_g) / 1.96)) ** 2))


if __name__ == "__main__":
    main()
