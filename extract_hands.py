# -*- coding: utf-8 -*-
"""One row per (log, kyoku, seat): the denominator table.

riichi_events.csv only has hands that ended in a riichi, so it cannot answer
"how often did they riichi" -- only "given a riichi, what did it look like".
This walks the same corpus and emits every player's every hand, with the
situation at the start of it (round, score, rank) and what they did with it
(riichi / call / win / deal-in / points).

Join to riichi_events.csv on (file, kyoku, seat) to add wait shape.

Columns
  file, rule, hidx, kyoku, honba, seat, is_hero
  hidx         sequential hand index within the log, 0-based. This is what
               riichi_events.csv calls "kyoku", so it is the join key;
               the real round number lives in kyoku.
  n_kyoku      how many hands this game lasted (so is_last can be derived)
  is_last      1 if this is the game's final hand
  oya, is_oya
  ten          this seat's score at the START of the hand (hundreds)
  ten_all      all four scores at the start, seat order (hundreds)
  rank         1 = leader, ties broken by seat, matching extract_riichi.py
  riichi       1 if this seat declared riichi
  riichi_turn  the declaration was their turn-th discard (-1 if no riichi)
  riichi_order 1 = first riichi of the hand, 2 = second, ... (0 if none)
  n_riichi     how many players declared riichi this hand
  opened       1 if this seat called chi/pon/minkan/kakan (ankan does not count)
  n_melds      chi + pon + kan count for this seat
  n_disc       how many tiles this seat discarded
  result       tsumo | ron | ryuukyoku | <ryuukyoku type>
  winner       seat that won (-1 none), from_who  ron target (-1 / tsumo)
  won          1 if this seat won,  dealin  1 if this seat fed the winning ron
  delta        this seat's score change for the hand (hundreds, riichi stick
               and honba included, exactly as Tenhou reports it in sc)
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("hand_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "rule", "hidx", "kyoku", "honba", "seat", "is_hero", "n_kyoku",
          "is_last", "oya", "is_oya", "ten", "ten_all", "rank",
          "riichi", "riichi_turn", "riichi_order", "n_riichi",
          "opened", "n_melds", "n_disc",
          "result", "winner", "from_who", "won", "dealin", "delta"]


def rank_of(ten, seat):
    return sorted((-t, i) for i, t in enumerate(ten)).index((-ten[seat],
                                                             seat)) + 1


class Hand(object):
    def __init__(self, kyoku, honba, oya, ten):
        self.kyoku = kyoku
        self.honba = honba
        self.oya = oya
        self.ten = ten
        self.riichi = [0] * 4
        self.rturn = [-1] * 4
        self.rorder = [0] * 4
        self.opened = [0] * 4
        self.melds = [0] * 4
        self.ndisc = [0] * 4
        self.order = 0
        self.result = "unfinished"
        self.winner = -1
        self.from_who = -1
        self.won = [0] * 4
        self.dealin = [0] * 4
        self.delta = [0] * 4


def process(path, rows, stats):
    rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    hands = []
    cur = [None]
    pending = [None]

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            seed = payload["seed"].split(",")
            ten = [int(x) for x in payload["ten"].split(",")]
            cur[0] = Hand(int(seed[0]), int(seed[1]), int(payload["oya"]), ten)
            hands.append(cur[0])
            pending[0] = None
            continue
        h = cur[0]
        if h is None:
            continue

        if name in DISCARD_TAGS:
            who = DISCARD_TAGS[name]
            h.ndisc[who] += 1
            if pending[0] == who:
                h.rturn[who] = h.ndisc[who]
                pending[0] = None
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t, _rm = decode_meld(payload["m"])
            if kind != "ankan":
                h.opened[who] = 1
            if kind in ("chi", "pon", "ankan", "minkan"):
                h.melds[who] += 1
            continue

        if name == "REACH" and payload.get("step") == "1":
            who = int(payload["who"])
            h.riichi[who] = 1
            h.order += 1
            h.rorder[who] = h.order
            pending[0] = who
            continue

        if name == "AGARI":
            who = int(payload["who"])
            frm = int(payload["fromWho"])
            h.result = "tsumo" if who == frm else "ron"
            h.winner = who
            h.from_who = -1 if who == frm else frm
            h.won[who] = 1
            if who != frm:
                h.dealin[frm] = 1
            sc = [int(x) for x in payload["sc"].split(",")]
            for p in range(4):
                h.delta[p] += sc[2 * p + 1]
            continue

        if name == "RYUUKYOKU":
            h.result = payload.get("type") or "ryuukyoku"
            sc = [int(x) for x in payload["sc"].split(",")]
            for p in range(4):
                h.delta[p] += sc[2 * p + 1]
            continue

    n = len(hands)
    for i, h in enumerate(hands):
        nr = sum(h.riichi)
        for p in range(4):
            rows.append([
                path.name, rule, i, h.kyoku, h.honba, p, int(p == hero), n,
                int(i == n - 1), h.oya, int(p == h.oya), h.ten[p],
                ",".join(map(str, h.ten)), rank_of(h.ten, p),
                h.riichi[p], h.rturn[p], h.rorder[p], nr,
                h.opened[p], h.melds[p], h.ndisc[p],
                h.result, h.winner, h.from_who, h.won[p], h.dealin[p],
                h.delta[p]])
        stats["hands"] += 1
        if h.result == "unfinished":
            stats["unfinished"] += 1
        if sum(h.delta) != 0:
            stats["sc_nonzero"] += 1


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(hands=0, files=0, errors=0, unfinished=0, sc_nonzero=0)
    rows = []
    for i, path in enumerate(files, 1):
        try:
            process(path, rows, stats)
            stats["files"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
        if i % 400 == 0:
            print("  %d/%d files, %d hands" % (i, len(files), stats["hands"]))
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    for k in sorted(stats):
        print("%-11s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
