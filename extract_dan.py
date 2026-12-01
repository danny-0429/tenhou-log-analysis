# -*- coding: utf-8 -*-
"""One row per (log, seat): the audit result plus that seat's DAN label.

`<UN dan= rate=>` labels all four seats of every log, so the corpus contains
6,784 player-games with a rank attached -- not just 樣本玩家's. That is what makes
a "what does a 五段 look like" calibration possible at all.

Sampling is deliberately stratified, not uniform. The audit costs ~3.7 s per log
and the cells that decide the answer are the SCARCE ones: 初段〜六段 exist only
in the 103 rule-0089 and 177 rule-0029 logs, so all 280 of those are taken.
七〜十段 come from the 1,416 鳳凰 logs, where a sample is plenty -- taking every
one of them would quadruple the runtime to buy precision in the cells that are
already the most precise.

⚠️ Dan and table tier are almost perfectly confounded here: 四〜六段 only ever
appear at 0029/0089 tables and 七段+ only at 鳳凰. So a raw dan curve is really
a "dan AND the opponents that dan plays against" curve. For the question a
player is asking -- "what does my flag rate look like for my level" -- that is the
right comparison, because they also play their own tier. But the clean skill
gradient, free of table effects, is 七→十段 WITHIN the 鳳凰 logs, and
`build_dan.py` reports that separately as the check.
"""
import csv
import random
import re
import sys
import time
from pathlib import Path

from audit_core import CATS, audit_file
from mahjong_core import read_xml

sys.stdout.reconfigure(encoding="utf-8")

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("dan_audit.csv")
UN_RE = re.compile(r'<UN[^>]*dan="([^"]*)"[^>]*rate="([^"]*)"')
RULE_RE = re.compile(r"gm-([0-9a-f]{4})")
N_HOUOU = 420           # 鳳凰卓抽樣數；其餘兩層全取
HEADER = (["file", "rule", "seat", "dan", "rate", "decisions", "sev"]
          + list(CATS))
DAN = ["新人", "9級", "8級", "7級", "6級", "5級", "4級", "3級", "2級", "1級",
       "初段", "二段", "三段", "四段", "五段", "六段", "七段", "八段", "九段",
       "十段", "天鳳位"]


def main():
    allf = sorted(SRC.glob("*.mjlog"))
    low = [p for p in allf if RULE_RE.search(p.name).group(1) != "00a9"]
    hou = [p for p in allf if RULE_RE.search(p.name).group(1) == "00a9"]
    random.Random(20260909).shuffle(hou)
    files = low + hou[:N_HOUOU]
    print("全取低段卓 %d 份 + 抽樣鳳凰卓 %d/%d 份 = %d 份 (%d 個座位)"
          % (len(low), min(N_HOUOU, len(hou)), len(hou), len(files),
             4 * len(files)), flush=True)

    rows, t0, errs = [], time.time(), 0
    for i, p in enumerate(files, 1):
        try:
            m = UN_RE.search(read_xml(p))
            if not m:
                errs += 1
                continue
            dans = [int(x) for x in m.group(1).split(",")]
            rates = [float(x) for x in m.group(2).split(",")]
            rule = RULE_RE.search(p.name).group(1)
            res = audit_file(p)
            for s in range(4):
                r = res[s]
                rows.append([p.name, rule, s, dans[s], rates[s],
                             r["decisions"], round(r["sev"])]
                            + [r[k] for k in CATS])
        except Exception as exc:
            errs += 1
            print("ERR %s: %r" % (p.name, exc), file=sys.stderr)
        if i % 40 == 0:
            el = time.time() - t0
            print("  %d/%d  已用 %.1f 分，預估還要 %.1f 分"
                  % (i, len(files), el / 60, (len(files) - i) * el / i / 60),
                  flush=True)

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    print("wrote %s : %d 個座位, %d 個錯誤, 共 %.1f 分鐘"
          % (OUT, len(rows), errs, (time.time() - t0) / 60))

    seen = {}
    for r in rows:
        seen[r[3]] = seen.get(r[3], 0) + 1
    print("段位分布：" + "  ".join(
        "%s:%d" % (DAN[d] if d < len(DAN) else d, n)
        for d, n in sorted(seen.items())))


if __name__ == "__main__":
    main()
