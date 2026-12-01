# -*- coding: utf-8 -*-
"""Walk every mjlog, snapshot each riichi declarer's hand at the moment the
declaration tile is discarded, and write one CSV row per riichi.

Columns
  file, rule, kyoku, who, is_hero
  decl          tile34 of the riichi declaration tile
  first         tile34 of that player's first discard of the hand
  last_tedashi  tile34 of the last tedashi BEFORE the declaration tile (-1 none)
  decl_tedashi  1 if the declaration tile itself came out of the hand
  ted_seq       all tedashi before the declaration tile, MOST RECENT FIRST
  tsu_seq       all tsumogiri before the declaration tile, MOST RECENT FIRST
  disc_seq      every discard before the declaration tile, MOST RECENT FIRST,
                as "tile34:flag" where flag is 1 for tedashi and 0 for
                tsumogiri. Keeps the interleaving that ted_seq/tsu_seq lose,
                so both kinds can be indexed on the same turn axis.
  waits         computed wait set (tile34, space separated)
  visible       34 digits, one per tile34: copies publicly visible to a
                defender at the moment of declaration -- every player's
                discards (the declaration tile included), the from-hand part
                of every meld, and the dora indicators. The declarer's own
                concealed hand is NOT counted, since a defender cannot see it.
  dora          dora tiles (tile34) derived from the indicators
  oya           dealer seat this hand; is_oya = declarer is the dealer
  riichi_order  1 for the hand's first riichi, 2 for the second, ...
  turn          the declaration is the declarer's turn-th discard
  ten           all four scores at the start of the hand (in hundreds)
  rank          declarer's score rank at the start of the hand, 1 = leader
  open_players  how many players had called (chi/pon/minkan/kakan) by then
  wait_n_self   sum over the wait tiles of (4 - copies held in the declarer's
                own hand). Ryanmen/nobetan give 8/6, kanchan and penchan 4,
                shanpon 4, tanki 3 -- so this separates good shape from bad
                without needing the rest of the table's visible tiles.
  won, machi, agari_kind

Tedashi detection is exact: Tenhou tile ids are unique over 0..135, so a
discard whose id equals the id just drawn is tsumogiri. A discard with no
preceding draw (after a call, or a dealer's opening discard) is tedashi.
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml, waits)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("riichi_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "rule", "kyoku", "who", "is_hero", "decl", "first",
          "last_tedashi", "decl_tedashi", "ted_seq", "tsu_seq", "disc_seq",
          "waits", "wait_n_self", "visible", "dora", "oya", "is_oya",
          "riichi_order", "turn", "ten", "rank", "open_players",
          "won", "machi", "agari_kind"]


def dora_of(ind34):
    """指示牌 -> 寶牌。數字牌 9 回到 1，風牌北回東，三元牌中回白。"""
    if ind34 < 27:
        return ind34 - ind34 % 9 + (ind34 % 9 + 1) % 9
    if ind34 < 31:
        return 27 + (ind34 - 27 + 1) % 4
    return 31 + (ind34 - 31 + 1) % 3


def process(path, writer, stats):
    rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    hands = [[0] * 34 for _ in range(4)]
    melds = [0] * 4
    kyoku = -1
    pending = None          # player who just declared, awaiting the tile
    live = {}               # who -> snapshot dict for this hand
    agari = {}              # who -> (machi34, kind) for this hand
    first = [None] * 4      # each player's first discard of this hand
    last_draw = [None] * 4  # most recent drawn tile id, cleared on discard
    vis = [0] * 34                  # tiles publicly visible to a defender
    ind = []                        # dora indicators (tile34)
    opened = [False] * 4            # has this player called (not ankan)?
    order = [0]                     # riichi declarations so far this hand
    oya = [0]
    ten = [""]
    ted = [[] for _ in range(4)]    # tedashi so far, oldest first
    tsu = [[] for _ in range(4)]    # tsumogiri so far, oldest first
    disc = [[] for _ in range(4)]   # (tile34, is_tedashi) so far, oldest first

    def flush():
        """Write one row per riichi once the hand is over. Buffering until the
        hand ends keeps double-ron correct: both winners are known by then."""
        for w, snap in live.items():
            wl = snap["waits"]
            if w in agari:
                machi, kind = agari[w]
                stats["won"] += 1
                stats["machi_ok" if machi in wl else "machi_bad"] += 1
            else:
                machi, kind = -1, ""
            writer.writerow([
                path.name, rule, kyoku, w, int(w == hero), snap["decl"],
                first[w] if first[w] is not None else -1,
                snap["ted"][0] if snap["ted"] else -1,
                snap["decl_ted"],
                " ".join(map(str, snap["ted"])),
                " ".join(map(str, snap["tsu"])),
                " ".join("%d:%d" % x for x in snap["disc"]),
                " ".join(map(str, wl)), snap["wn"],
                "".join(str(min(x, 4)) for x in snap["vis"]),
                " ".join(str(dora_of(i)) for i in snap["ind"]),
                oya[0], int(w == oya[0]), snap["order"], snap["turn"],
                ten[0], snap["rank"], snap["open"],
                int(w in agari), machi, kind])
            stats["riichi"] += 1
        live.clear()
        agari.clear()

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            flush()
            kyoku += 1
            melds = [0] * 4
            first[:] = [None] * 4
            last_draw[:] = [None] * 4
            for p in range(4):
                ted[p] = []
                tsu[p] = []
                disc[p] = []
            pending = None
            order[0] = 0
            oya[0] = int(payload["oya"])
            ten[0] = payload["ten"]
            opened[:] = [False] * 4
            vis[:] = [0] * 34
            seed = payload["seed"].split(",")
            ind[:] = [int(seed[5]) // 4]
            vis[ind[0]] += 1
            for p in range(4):
                c = [0] * 34
                for tid in payload["hai%d" % p].split(","):
                    if tid:
                        c[int(tid) // 4] += 1
                hands[p] = c
            continue

        if name in DRAW_TAGS:
            hands[DRAW_TAGS[name]][payload // 4] += 1
            last_draw[DRAW_TAGS[name]] = payload
            continue

        if name in DISCARD_TAGS:
            who = DISCARD_TAGS[name]
            t34 = payload // 4
            hands[who][t34] -= 1
            if first[who] is None:
                first[who] = t34
            tsumogiri = last_draw[who] == payload
            last_draw[who] = None
            vis[t34] += 1
            if pending == who:
                hand = hands[who]
                if sum(hand) + 3 * melds[who] != 13:
                    stats["bad_count"] += 1
                else:
                    w = waits(hand, melds[who])
                    if w:
                        # snapshot the history as it stands BEFORE this tile
                        live[who] = {"decl": t34, "waits": w,
                                     "wn": sum(4 - hand[t] for t in w),
                                     "decl_ted": int(not tsumogiri),
                                     "vis": list(vis), "ind": list(ind),
                                     "order": order[0],
                                     "turn": len(ted[who]) + len(tsu[who]) + 1,
                                     "open": sum(opened),
                                     "rank": sorted(
                                         (-int(x), i) for i, x in
                                         enumerate(ten[0].split(","))
                                     ).index((-int(ten[0].split(",")[who]),
                                              who)) + 1,
                                     "ted": ted[who][::-1],
                                     "tsu": tsu[who][::-1],
                                     "disc": disc[who][::-1]}
                    else:
                        stats["no_wait"] += 1
                pending = None
            (tsu if tsumogiri else ted)[who].append(t34)
            disc[who].append((t34, int(not tsumogiri)))
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t34, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
                vis[t] += 1
            if kind != "ankan":
                opened[who] = True
            if kind in ("chi", "pon", "ankan", "minkan"):
                melds[who] += 1
            continue

        if name == "DORA":
            i = int(payload["hai"]) // 4
            ind.append(i)
            vis[i] += 1
            continue

        if name == "REACH" and payload.get("step") == "1":
            pending = int(payload["who"])
            order[0] += 1
            continue

        if name == "AGARI":
            who = int(payload["who"])
            agari[who] = (int(payload["machi"]) // 4,
                          "tsumo" if payload["who"] == payload["fromWho"]
                          else "ron")
            continue

    flush()


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(riichi=0, won=0, machi_ok=0, machi_bad=0, bad_count=0,
                 no_wait=0, files=0, errors=0)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        for i, path in enumerate(files, 1):
            try:
                process(path, writer, stats)
                stats["files"] += 1
            except Exception as exc:            # keep going, report at the end
                stats["errors"] += 1
                print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
            if i % 400 == 0:
                print("  %d/%d files, %d riichi" % (i, len(files),
                                                    stats["riichi"]))
    for k in sorted(stats):
        print("%-10s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
