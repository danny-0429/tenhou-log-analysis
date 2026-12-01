# -*- coding: utf-8 -*-
"""One row per discard, carrying who was silently tenpai at that moment.

Everything so far conditioned on a riichi being live -- an announced threat.
This is the unannounced one: 黙聴 (damaten), a menzen tenpai that never called
riichi. It cannot be read off the log's REACH tags, so every player's hand is
reconstructed and tested for tenpai after each of their own discards.

One crucial difference from riichi, and the reason the danger tables cannot be
reused: a riichi declarer is permanently furiten to every tile that passes, so
the safe set GROWS all hand. A damaten player is only permanently furiten to
their OWN discards -- a tile they passed on this go-around becomes live again
next turn. So against damaten, 現物 means "in their own pond" and nothing else,
and 筋 rests on a much weaker inference. Both are recorded so the two can be
compared directly against the riichi numbers.

Columns
  file, hidx, kyoku, seat, is_hero, turn
  tenpai_self   this player is menzen tenpai and has NOT declared riichi
  menzen_self   no calls (ankan does not break menzen)
  riichi_self   they are in riichi
  streak        consecutive tsumogiri immediately BEFORE this discard -- the
                classic damaten tell
  tedashi       this discard came out of the hand
  n_dama        opponents who are menzen tenpai without riichi right now
  n_open_ten    opponents who have called and are tenpai
  riichi_live   opponents currently in riichi
  dama_danger   this tile vs the damaten opponents (intersection of their own
                ponds only): 0 現物 / 1 筋 / 2 無筋 / 3 字牌, -1 if no damaten
  num           1-9 for a number tile, 0 for an honour
  ron, ron_ten  this exact tile won the hand off this player, and for how much
  ron_kind      riichi / dama / open -- which sort of hand it walked into
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, is_tenpai,
                          iter_events, read_xml)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("damaten_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "hidx", "kyoku", "seat", "is_hero", "turn", "tenpai_self",
          "menzen_self", "riichi_self", "streak", "tedashi", "n_dama",
          "n_open_ten", "riichi_live", "dama_danger", "num",
          "ron", "ron_ten", "ron_kind"]


def classify(t34, safe):
    if t34 in safe:
        return 0
    if t34 >= 27:
        return 3
    s, n = t34 // 9, t34 % 9
    lo, hi = s * 9 + n - 3, s * 9 + n + 3
    if n <= 2:
        return 1 if hi in safe else 2
    if n >= 6:
        return 1 if lo in safe else 2
    return 1 if (lo in safe and hi in safe) else 2


def process(path, rows, stats):
    _rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    hands = [[0] * 34 for _ in range(4)]
    melds = [0] * 4
    opened = [False] * 4
    riichi = [False] * 4
    tenpai = [False] * 4
    pond = [set() for _ in range(4)]
    last_draw = [None] * 4
    ndisc = [0] * 4
    streak = [0] * 4
    last_row = [None] * 4
    reach_pending = [None]
    hidx = -1
    kyoku = 0

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            hidx += 1
            kyoku = int(payload["seed"].split(",")[0])
            melds = [0] * 4
            opened = [False] * 4
            riichi = [False] * 4
            tenpai = [False] * 4
            last_draw = [None] * 4
            ndisc = [0] * 4
            streak = [0] * 4
            last_row[:] = [None] * 4
            reach_pending[0] = None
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

            dama = [p for p in range(4)
                    if p != who and tenpai[p] and not riichi[p]
                    and not opened[p]]
            open_ten = [p for p in range(4)
                        if p != who and tenpai[p] and opened[p]]
            rlive = [p for p in range(4) if p != who and riichi[p]]

            if dama:
                sset = set.intersection(*[pond[p] for p in dama])
                dg = classify(t34, sset)
            else:
                dg = -1

            last_row[who] = len(rows)
            rows.append([path.name, hidx, kyoku, who, int(who == hero),
                         ndisc[who],
                         int(tenpai[who] and not riichi[who] and not opened[who]),
                         int(not opened[who]), int(riichi[who]),
                         streak[who], int(not tsumogiri),
                         len(dama), len(open_ten), len(rlive), dg,
                         0 if t34 >= 27 else t34 % 9 + 1, 0, 0, ""])
            stats["rows"] += 1

            streak[who] = streak[who] + 1 if tsumogiri else 0
            pond[who].add(t34)
            if reach_pending[0] == who:
                riichi[who] = True
                reach_pending[0] = None
            # the hand changed, so this player's tenpai status may have too
            if sum(hands[who]) + 3 * melds[who] == 13:
                tenpai[who] = is_tenpai(hands[who], melds[who])
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
            if kind != "ankan":
                opened[who] = True
            if kind in ("chi", "pon", "ankan", "minkan"):
                melds[who] += 1
            if sum(hands[who]) + 3 * melds[who] == 13:
                tenpai[who] = is_tenpai(hands[who], melds[who])
            continue

        if name == "REACH" and payload.get("step") == "1":
            reach_pending[0] = int(payload["who"])
            continue

        if name == "AGARI":
            who = int(payload["who"])
            frm = int(payload["fromWho"])
            if who != frm and last_row[frm] is not None:
                r = rows[last_row[frm]]
                r[16] = 1
                r[17] = int(payload["ten"].split(",")[1])
                r[18] = ("riichi" if riichi[who]
                         else ("open" if opened[who] else "dama"))
                stats["ron_" + r[18]] += 1
            continue


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(rows=0, files=0, errors=0, ron_riichi=0, ron_dama=0,
                 ron_open=0)
    rows = []
    for i, path in enumerate(files, 1):
        try:
            process(path, rows, stats)
            stats["files"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
        if i % 200 == 0:
            print("  %d/%d files, %d rows" % (i, len(files), stats["rows"]),
                  flush=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    for k in sorted(stats):
        print("%-11s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
