# -*- coding: utf-8 -*-
"""Standalone audit of mahjong_core.shanten().

The push/fold analysis leans entirely on shanten, so it needs the same kind of
proof the wait logic already has. This replays a sample of logs and checks, on
every 13-tile hand state that occurs, that shanten() == 0 agrees exactly with
waits() being non-empty -- an independent code path. Also asserts that every
riichi declarer's hand is shanten 0 and that shanten never goes negative.
"""
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml, shanten, waits)

sys.stdout.reconfigure(encoding="utf-8")
N = 60


def main():
    files = sorted(Path("mjlog_pf4-20_n24").glob("*.mjlog"))[:N]
    checked = mism = neg = riichi_bad = riichi_ok = 0
    for path in files:
        hands = [[0] * 34 for _ in range(4)]
        melds = [0] * 4
        pending = None
        for name, payload in iter_events(read_xml(path)):
            if name == "INIT":
                melds = [0] * 4
                pending = None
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
                if sum(hands[who]) + 3 * melds[who] == 13:
                    st = shanten(hands[who], melds[who])
                    w = waits(list(hands[who]), melds[who])
                    checked += 1
                    if st < 0:
                        neg += 1
                    if (st == 0) != bool(w):
                        mism += 1
                    if pending == who:
                        if st == 0:
                            riichi_ok += 1
                        else:
                            riichi_bad += 1
                pending = None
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
                pending = int(payload["who"])
    print("logs %d  13-tile states checked %d" % (len(files), checked))
    print("shanten==0 vs waits() mismatches : %d   (must be 0)" % mism)
    print("negative shanten                 : %d   (must be 0)" % neg)
    print("riichi hands at shanten 0        : %d ok / %d bad (bad must be 0)"
          % (riichi_ok, riichi_bad))


if __name__ == "__main__":
    main()
