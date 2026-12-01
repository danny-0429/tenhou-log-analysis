# -*- coding: utf-8 -*-
"""Separate real folding from pushing that happened to be free.

"Discarded no musuji" is NOT the same as folding. A tenpai player whose draws
happen to be safe keeps the whole hand and takes no risk at all -- the best
possible outcome, not a fold. Lumping those in with genuine ベタオリ makes the
fold group look brilliant: with a good-shape tenpai it wins 36.5% of the time,
MORE than the pushers, which is what exposed the problem.

This pass records each defender's shanten at their LAST discard while the
riichi was live. If it is worse than the shanten they started with, they
actually broke their hand; if not, they kept it. Output merges into
pushfold_events.csv on (file, hidx, seat).
"""
import csv
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml, shanten)

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("fold_flags.csv")


def main():
    files = sorted(Path("mjlog_pf4-20_n24").glob("*.mjlog"))
    rows = []
    for i, path in enumerate(files, 1):
        hands = [[0] * 34 for _ in range(4)]
        melds = [0] * 4
        declared = set()
        pending = [None]
        snap = {}          # seat -> (hand copy, melds) at their last discard
        hidx = -1

        def flush(hidx):
            for seat, (h, m) in snap.items():
                rows.append([path.name, hidx, seat, shanten(h, m)])
            snap.clear()

        for name, payload in iter_events(read_xml(path)):
            if name == "INIT":
                flush(hidx)
                hidx += 1
                melds = [0] * 4
                declared = set()
                pending[0] = None
                for p in range(4):
                    c = [0] * 34
                    for tid in payload["hai%d" % p].split(","):
                        if tid:
                            c[int(tid) // 4] += 1
                    hands[p] = c
                continue
            if name in DRAW_TAGS:
                hands[DRAW_TAGS[name]][payload // 4] += 1
                continue
            if name in DISCARD_TAGS:
                who = DISCARD_TAGS[name]
                hands[who][payload // 4] -= 1
                if any(d != who for d in declared) \
                        and sum(hands[who]) + 3 * melds[who] == 13:
                    snap[who] = (list(hands[who]), melds[who])
                if pending[0] == who:
                    declared.add(who)
                    pending[0] = None
                continue
            if name == "N":
                who = int(payload["who"])
                kind, _t, removed = decode_meld(payload["m"])
                for t in removed:
                    hands[who][t] -= 1
                if kind in ("chi", "pon", "ankan", "minkan"):
                    melds[who] += 1
                continue
            if name == "REACH" and payload.get("step") == "1":
                pending[0] = int(payload["who"])
                continue
        flush(hidx)
        if i % 400 == 0:
            print("  %d/%d files, %d rows" % (i, len(files), len(rows)),
                  flush=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "hidx", "seat", "end_shanten"])
        w.writerows(rows)
    print("rows %d" % len(rows))


if __name__ == "__main__":
    main()
