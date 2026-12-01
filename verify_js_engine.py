# -*- coding: utf-8 -*-
"""Emit test vectors so the JS engine in trainer.html can be checked against this one.

trainer.html re-implements shanten / waits / decode_meld / meld_tile_ids in
JavaScript so the browser can replay a log with no server. A port is exactly the
kind of thing that looks right and is silently wrong -- `decode_meld`'s pon
branch already caused that once in Python -- so the JS is not trusted until it
reproduces this file's output tile for tile.

Writes js_vectors.json: real 13-tile states sampled from the corpus (not random
hands, which are almost all far from tenpai and would never exercise the
interesting branches), plus every distinct meld bitfield seen.

Usage: python verify_js_engine.py   then paste the file into the browser check.
"""
import json
import random
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          meld_tile_ids, read_xml, shanten, waits)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("js_vectors.json")
N_FILES = 40
random.seed(20240907)


def collect(path, hands_out, melds_out):
    hands = [[0] * 34 for _ in range(4)]
    nmeld = [0] * 4
    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            nmeld = [0] * 4
            for p in range(4):
                c = [0] * 34
                for tid in payload["hai%d" % p].split(","):
                    if tid:
                        c[int(tid) // 4] += 1
                hands[p] = c
        elif name in DRAW_TAGS:
            hands[DRAW_TAGS[name]][payload // 4] += 1
        elif name in DISCARD_TAGS:
            who = DISCARD_TAGS[name]
            hands[who][payload // 4] -= 1
            if sum(hands[who]) + 3 * nmeld[who] == 13 and random.random() < 0.03:
                hands_out.append({
                    "c": hands[who][:], "melds": nmeld[who],
                    "shanten": shanten(hands[who], nmeld[who]),
                    "waits": waits(list(hands[who]), nmeld[who]),
                })
        elif name == "N":
            who = int(payload["who"])
            kind, t34, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
            if kind in ("chi", "pon", "ankan", "minkan"):
                nmeld[who] += 1
            melds_out[payload["m"]] = {
                "kind": kind, "t34": t34, "removed": sorted(removed),
                "ids": sorted(meld_tile_ids(payload["m"])),
            }


def main():
    files = sorted(SRC.glob("*.mjlog"))
    pick = files[::max(1, len(files) // N_FILES)][:N_FILES]
    hands, melds = [], {}
    for path in pick:
        collect(path, hands, melds)
    random.shuffle(hands)
    hands = hands[:1200]
    OUT.write_text(json.dumps({"hands": hands, "melds": melds},
                              separators=(",", ":")), encoding="utf-8")
    tenpai = sum(1 for h in hands if h["shanten"] == 0)
    print("files      %d" % len(pick))
    print("hands      %d  (tenpai %d, %.0f%%)"
          % (len(hands), tenpai, 100.0 * tenpai / len(hands)))
    print("shanten    min %d max %d"
          % (min(h["shanten"] for h in hands), max(h["shanten"] for h in hands)))
    print("melds      %d distinct bitfields" % len(melds))
    print("wrote %s (%.1f KB)" % (OUT, OUT.stat().st_size / 1024))


if __name__ == "__main__":
    main()
