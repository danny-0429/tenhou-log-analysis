# -*- coding: utf-8 -*-
"""Standalone audit of mahjong_core.decode_meld against every call in the corpus.

A meld's tiles must come out of a hand that actually holds them, so replaying
the whole corpus and checking that the decoded tiles are present is a complete
test of the bitfield decoding -- one that does not depend on trusting the same
spec twice. Every kind must be 100%.

This exists because the pon/kakan branch was wrong: that field holds a tile34
after the //3, while the kan field holds a tile136 and needs a //4. Applying
the kan rule to pon decoded the wrong tile 93% of the time.
"""
import sys
from collections import Counter
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml)

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ok, bad = Counter(), Counter()
    neg = 0
    for path in sorted(Path("mjlog_pf4-20_n24").glob("*.mjlog")):
        hands = [[0] * 34 for _ in range(4)]
        for name, payload in iter_events(read_xml(path)):
            if name == "INIT":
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
                if hands[who][payload // 4] < 0:
                    neg += 1
                continue
            if name == "N":
                who = int(payload["who"])
                kind, _t34, removed = decode_meld(payload["m"])
                need = Counter(removed)
                if all(hands[who][t] >= k for t, k in need.items()):
                    ok[kind] += 1
                else:
                    bad[kind] += 1
                for t in removed:
                    hands[who][t] -= 1
                continue
    print("%-8s %8s %8s" % ("kind", "ok", "BAD"))
    for k in sorted(set(ok) | set(bad)):
        print("%-8s %8d %8d" % (k, ok[k], bad[k]))
    print("%-8s %8d %8d" % ("TOTAL", sum(ok.values()), sum(bad.values())))
    print("discards of a tile not held: %d   (both must be 0)" % neg)


if __name__ == "__main__":
    main()
