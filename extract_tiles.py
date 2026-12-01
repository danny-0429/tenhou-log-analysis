# -*- coding: utf-8 -*-
"""One row per TILE discarded while an opponent's riichi was live.

The G and H groups worked at hand level: did this defender push at all, and was
it worth it. That cannot answer "which tile do I fight with" or "how late can I
keep fighting", because both are properties of the individual discard. This
drops to the discard as the unit.

~146k rows, one per tile choice made under a live riichi, each carrying how
dangerous the tile was, which turn it was, and whether it actually got ronned.

Danger classes (relative to the intersection of all live declarers' safe sets,
the same safe-set logic as extract_pushfold.py)
  0  現物      in the safe set
  1  完全筋    1-3 with +3 passed, 7-9 with -3 passed, 4-6 with BOTH passed
  2  片筋      4-6 with only one side passed -- famously not safe
  3  無筋      any other number tile; `num` records 1-9 so 無筋 can be split
  4  字牌      honour; `seen` records how many copies were already visible

`ron` marks the tile that actually won the hand off this player, with the value
and whether the winner was one of the riichi declarers (dealing into a silent
third party is a different risk and is kept separate).
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("tile_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "hidx", "kyoku", "seat", "is_hero", "turn", "danger", "num",
          "seen", "tsumogiri", "n_live", "opp_turn", "my_riichi",
          "ron", "ron_ten", "ron_by_riichi"]


def classify(t34, safe):
    """(danger_class, number_1to9_or_0) -- see the module docstring."""
    if t34 in safe:
        return 0, 0
    if t34 >= 27:
        return 4, 0
    s, n = t34 // 9, t34 % 9
    lo, hi = s * 9 + n - 3, s * 9 + n + 3
    if n <= 2:
        return (1 if hi in safe else 3), n + 1
    if n >= 6:
        return (1 if lo in safe else 3), n + 1
    a, b = lo in safe, hi in safe
    if a and b:
        return 1, n + 1
    if a or b:
        return 2, n + 1
    return 3, n + 1


def process(path, rows, stats):
    rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    hands = [[0] * 34 for _ in range(4)]
    melds = [0] * 4
    last_draw = [None] * 4
    ndisc = [0] * 4
    pond = [set() for _ in range(4)]
    safe = {}
    declared = {}
    seen = [0] * 34
    reach_pending = [None]
    last_row = [None] * 4          # index in rows of each seat's last discard
    hidx = -1
    kyoku = 0

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            hidx += 1
            seed = payload["seed"].split(",")
            kyoku = int(seed[0])
            melds = [0] * 4
            last_draw = [None] * 4
            ndisc = [0] * 4
            safe.clear()
            declared.clear()
            reach_pending[0] = None
            last_row[:] = [None] * 4
            seen[:] = [0] * 34
            seen[int(seed[5]) // 4] += 1
            for p in range(4):
                pond[p] = set()
                c = [0] * 34
                for tid in payload["hai%d" % p].split(","):
                    if tid:
                        c[int(tid) // 4] += 1
                hands[p] = c
            continue

        if name in DRAW_TAGS:
            p = DRAW_TAGS[name]
            hands[p][payload // 4] += 1
            last_draw[p] = payload
            continue

        if name in DISCARD_TAGS:
            who = DISCARD_TAGS[name]
            t34 = payload // 4
            hands[who][t34] -= 1
            tsumogiri = last_draw[who] == payload
            last_draw[who] = None
            ndisc[who] += 1

            live = [d for d in declared if d != who]
            if live:
                sset = set.intersection(*[safe[d] for d in live])
                dg, num = classify(t34, sset)
                last_row[who] = len(rows)
                rows.append([path.name, hidx, kyoku, who, int(who == hero),
                             ndisc[who], dg, num, min(seen[t34], 4),
                             int(tsumogiri), len(live),
                             min(declared[d] for d in live),
                             1 if who in declared else 0, 0, 0, 0])
                stats["rows"] += 1
            else:
                last_row[who] = None

            seen[t34] += 1
            for d in safe:
                safe[d].add(t34)

            if reach_pending[0] == who:
                declared[who] = ndisc[who]
                safe[who] = set(pond[who])
                safe[who].add(t34)
                reach_pending[0] = None
            pond[who].add(t34)
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
                seen[t] += 1
            if kind in ("chi", "pon", "ankan", "minkan"):
                melds[who] += 1
            continue

        if name == "DORA":
            seen[int(payload["hai"]) // 4] += 1
            continue

        if name == "REACH" and payload.get("step") == "1":
            reach_pending[0] = int(payload["who"])
            continue

        if name == "AGARI":
            who = int(payload["who"])
            frm = int(payload["fromWho"])
            if who != frm and last_row[frm] is not None:
                r = rows[last_row[frm]]
                r[13] = 1
                r[14] = int(payload["ten"].split(",")[1])
                r[15] = 1 if who in declared else 0
                stats["ron"] += 1
            continue

    return


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(rows=0, files=0, errors=0, ron=0)
    rows = []
    for i, path in enumerate(files, 1):
        try:
            process(path, rows, stats)
            stats["files"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
        if i % 400 == 0:
            print("  %d/%d files, %d rows" % (i, len(files), stats["rows"]),
                  flush=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    for k in sorted(stats):
        print("%-8s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
