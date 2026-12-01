# -*- coding: utf-8 -*-
"""One row per player-hand that ever reached MENZEN TENPAI: the riichi decision node.

Everything before this measured defence. This measures the one offensive decision
that is genuinely a decision: you are menzen tenpai, nobody can stop you, and you
choose 立直 or ダマ. The node is fixed at the FIRST instant the player is menzen
tenpai and has not already declared -- not at the moment they declared, which
would be conditioning on the choice itself and would make the comparison
circular (late riichi would look bad merely because it is late).

Tenhou emits <REACH step="1"/> immediately BEFORE the declaration tile's discard
tag, so at the moment we evaluate a discard we already know whether this discard
IS the declaration. That is what separates "riichi the instant I got there" from
"stayed damaten and declared later".

Recorded at the node (all of it observable to the player at that moment):
  turn          their own discard count
  n_wait        wait tile TYPES
  wait_n        live wait tiles from their view (4 - own hand - every pond -
                every meld - dora indicators)
  good          >=3 types, or 2 types with wait_n >= 6 -- the same definition
                build_shape.py uses, so the numbers stay comparable
  dora          dora in hand, red fives INCLUDED
  furiten       a wait tile sits in their own pond: riichi locks this in for the
                rest of the hand, so it belongs in the decision, not the outcome
  yaku_sure     a yaku that holds WITHOUT riichi and without needing a parse:
                tanyao / chiitoitsu / a concealed yakuhai triplet. This is a
                LOWER bound -- pinfu, sanshoku and ittsu need the full parse and
                are not counted, so "yaku_sure == 0" does not mean damaten is
                impossible. Never report it as if it did.
  riichi_live   opponents already in riichi (a 追立直 node)
  n_open        opponents who have called
  n_ankan       ankan does not break menzen and does not block riichi

  act           0 = never declared / 1 = declared on THIS discard / 2 = later
  decl_turn     the turn they actually declared, -1 if never

Outcomes are NOT recorded here: hand_events.csv already carries won / dealin /
delta per (file, hidx, seat) and joining is cheaper than recomputing. The one
thing it lacks is the yaku list, so a winner's <AGARI yaku> is kept for the
damaten breakdown.
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (AKA, DISCARD_TAGS, DRAW_TAGS, decode_meld, is_tenpai,
                          iter_events, meld_tile_ids, read_xml, waits)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("choice_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "rule", "hidx", "kyoku", "seat", "is_hero", "is_oya",
          "turn", "n_wait", "wait_n", "good", "dora", "furiten", "yaku_sure",
          "riichi_live", "n_open", "n_ankan",
          "act", "decl_turn", "win_yaku", "win_ten"]

DRAGONS = (31, 32, 33)


def dora_of(ind34):
    if ind34 < 27:
        return ind34 - ind34 % 9 + (ind34 % 9 + 1) % 9
    if ind34 < 31:
        return 27 + (ind34 - 27 + 1) % 4
    return 31 + (ind34 - 31 + 1) % 3


def sure_yaku(c13, wl, rwind, swind):
    """Yaku that survive without riichi and without a full hand parse.

    Deliberately conservative: it must hold for EVERY winning tile, otherwise
    the player cannot count on it when choosing damaten.
    """
    # chiitoitsu: six pairs and a lone tile
    if sum(1 for n in c13 if n == 2) == 6 and sum(1 for n in c13 if n == 1) == 1:
        return 1
    # tanyao: no terminal or honour anywhere, on any winning tile
    if all(c13[t] == 0 for t in range(34)
           if t >= 27 or t % 9 == 0 or t % 9 == 8) \
            and all(not (t >= 27 or t % 9 == 0 or t % 9 == 8) for t in wl):
        return 1
    # a concealed triplet of a dragon, the round wind or the seat wind
    for t in DRAGONS + (rwind, swind):
        if c13[t] >= 3:
            return 1
    return 0


def process(path, rows, stats):
    rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    hands = [[0] * 34 for _ in range(4)]
    melds = [0] * 4
    ankan = [0] * 4
    opened = [False] * 4
    riichi = [False] * 4
    pond = [set() for _ in range(4)]
    seen = [0] * 34          # every pond + every meld + dora indicators
    ndisc = [0] * 4
    node = [None] * 4        # index into `rows` of this player's decision node
    reach_pending = [None]
    ind = []
    hidx = -1
    kyoku = 0
    oya = 0

    def snap(p, declaring):
        """Record p's first menzen-tenpai node."""
        c = hands[p]
        wl = waits(list(c), melds[p])
        if not wl:
            return
        wn = 0
        for t in wl:
            wn += max(0, 4 - c[t] - seen[t])
        n = len(wl)
        good = 1 if (n >= 3 or (n == 2 and wn >= 6)) else 0
        doras = [dora_of(i) for i in ind]
        dr = sum(c[t] * doras.count(t) for t in range(34))
        rwind = 27 + (0 if kyoku < 4 else 1)
        swind = 27 + (p - oya) % 4
        node[p] = len(rows)
        rows.append([path.name, rule, hidx, kyoku, p, int(p == hero),
                     int(p == oya), ndisc[p], n, wn, good, dr,
                     int(any(t in pond[p] for t in wl)),
                     sure_yaku(c, wl, rwind, swind),
                     sum(1 for q in range(4) if q != p and riichi[q]),
                     sum(1 for q in range(4) if q != p and opened[q]),
                     ankan[p], 1 if declaring else 0,
                     ndisc[p] if declaring else -1, "", 0])
        stats["nodes"] += 1

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            hidx += 1
            seed = payload["seed"].split(",")
            kyoku = int(seed[0])
            oya = int(payload["oya"])
            melds = [0] * 4
            ankan = [0] * 4
            opened = [False] * 4
            riichi = [False] * 4
            ndisc = [0] * 4
            node[:] = [None] * 4
            reach_pending[0] = None
            ind[:] = [int(seed[5]) // 4]
            seen[:] = [0] * 34
            seen[ind[0]] += 1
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
            continue

        if name in DISCARD_TAGS:
            who = DISCARD_TAGS[name]
            t34 = payload // 4
            hands[who][t34] -= 1
            ndisc[who] += 1
            declaring = (reach_pending[0] == who)

            pond[who].add(t34)
            seen[t34] += 1
            if declaring:
                riichi[who] = True
                reach_pending[0] = None
                if node[who] is not None:      # already had a node: later riichi
                    rows[node[who]][17] = 2
                    rows[node[who]][18] = ndisc[who]

            # the decision node: menzen, tenpai, not previously recorded
            if (node[who] is None and not opened[who]
                    and sum(hands[who]) + 3 * melds[who] == 13
                    and is_tenpai(hands[who], melds[who])):
                snap(who, declaring)
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
            # only the tiles that came OUT OF THE HAND are newly visible --
            # the called tile was already counted when it was discarded
            for t in removed:
                seen[t] += 1
            if kind != "ankan":
                opened[who] = True
            else:
                ankan[who] += 1
            if kind in ("chi", "pon", "ankan", "minkan"):
                melds[who] += 1
            continue

        if name == "DORA":
            i = int(payload["hai"]) // 4
            ind.append(i)
            seen[i] += 1
            continue

        if name == "REACH" and payload.get("step") == "1":
            reach_pending[0] = int(payload["who"])
            continue

        if name == "AGARI":
            who = int(payload["who"])
            if node[who] is not None:
                rows[node[who]][19] = payload.get("yaku", "")
                rows[node[who]][20] = int(payload["ten"].split(",")[1])
            continue


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(nodes=0, files=0, errors=0)
    rows = []
    for i, path in enumerate(files, 1):
        try:
            process(path, rows, stats)
            stats["files"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
        if i % 300 == 0:
            print("  %d/%d files, %d nodes" % (i, len(files), stats["nodes"]),
                  flush=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    for k in sorted(stats):
        print("%-8s %d" % (k, stats[k]))
    # invariants
    nr = sum(1 for r in rows if r[17] != 0)
    print("declared %d / %d = %.1f%%" % (nr, len(rows), 100.0 * nr / len(rows)))
    print("act=1 (即立) %d, act=2 (後立) %d"
          % (sum(1 for r in rows if r[17] == 1),
             sum(1 for r in rows if r[17] == 2)))


if __name__ == "__main__":
    main()
