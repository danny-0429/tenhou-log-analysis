# -*- coding: utf-8 -*-
"""One row per defender facing an opponent riichi: the 押し引き substrate.

Everything so far has looked at the ATTACKER (what does a riichi wait on).
This looks at the three people who have to answer it. For each of them it
records the hand they were holding at the moment the riichi landed -- shanten,
tenpai, dora, whether they were already committed -- and then classifies every
tile they discarded while that riichi was live as 現物 / 筋 / 無筋 / 字牌.

That gives both halves of a push-fold rule: the STATE they were in, and the
CHOICE they made. Joined with the final placement, it also gives the outcome.

Safe-set logic (this is the part that has to be exact)
  A declarer d's safe set starts as every tile already in d's own pond at the
  moment of the declaration tile, and grows with every tile anyone discards
  afterwards -- a tile that passes a riichi is permanently safe, because d
  would have ronned it otherwise. A discard is classified BEFORE it is added.
  Against several live riichi the safe set is the INTERSECTION, so a tile only
  counts as genbutsu when it is safe against all of them.

  筋 uses the same set: 1-3 need +3 safe, 7-9 need -3 safe, and 4-5-6 need both
  sides (one side only is 片筋, which is counted as 無筋 -- it is not safe).

Columns
  file, hidx, kyoku, seat, is_hero, is_oya, rank, ten
  n_opp        how many opponents had declared riichi by the end of the hand
  opp_turn     the first opposing declarer's turn (their discard count)
  my_turn      how many tiles this player had discarded when it landed
  shanten      this player's shanten AT THAT MOMENT (0 = tenpai)
  dora         dora in their concealed hand + melds, indicators revealed so far
  n_melds, open  their calls at that moment
  my_riichi    0 none, 1 they had ALREADY declared (no choice left, forced
               tsumogiri), 2 they declared after -- a maximal push
  n_after      discards made while a riichi was live
  n_gen, n_suji, n_musuji, n_honor   classification of those discards
  n_musuji_ted 無筋 that came out of the hand rather than off the draw
  n_live_honor 無筋 honors with fewer than 2 copies visible
  n_wait, wait_n, good      tenpai rows only (-1 otherwise): wait types, the
                            sum over waits of (4 - copies held), and the same
                            good-shape rule the riichi tables use (3+ types, or
                            2 types with wait_n >= 6)
  accept                    1-shanten rows only (-1 otherwise): how many tile
                            TYPES advance the hand to tenpai. This is width,
                            not shape -- the shape of the tenpai it turns into
                            is not computed, and the tables say so.
  win_ten                   hand value this player won for, 0 if they did not
  won, dealin, delta        outcome of the hand for this player
  final_rank, final_score   where they finished the whole game
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (DISCARD_TAGS, DRAW_TAGS, decode_meld, iter_events,
                          read_xml, shanten, waits)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("pushfold_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "hidx", "kyoku", "seat", "is_hero", "is_oya", "rank", "ten",
          "n_opp", "opp_turn", "my_turn", "shanten", "dora", "n_melds",
          "open", "my_riichi", "n_after", "n_gen", "n_suji", "n_musuji",
          "n_honor", "n_musuji_ted", "n_live_honor",
          "n_wait", "wait_n", "good", "accept", "win_ten",
          "won", "dealin", "delta", "final_rank", "final_score"]


def dora_of(ind34):
    if ind34 < 27:
        return ind34 - ind34 % 9 + (ind34 % 9 + 1) % 9
    if ind34 < 31:
        return 27 + (ind34 - 27 + 1) % 4
    return 31 + (ind34 - 31 + 1) % 3


def classify(t34, safe):
    """0 genbutsu, 1 suji, 2 musuji, 3 honor (non-genbutsu)."""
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
    rule, hero = FNAME_RE.search(path.name).groups()
    hero = int(hero)
    buf = []
    final = None

    hands = [[0] * 34 for _ in range(4)]
    melds = [0] * 4
    opened = [False] * 4
    last_draw = [None] * 4
    ndisc = [0] * 4
    safe = {}                 # declarer -> set of tiles known safe against them
    reach_pending = [None]
    declared = {}             # declarer -> their turn at declaration
    rec = {}                  # seat -> the row being accumulated
    seen = [0] * 34           # copies visible to everyone (ponds, melds, dora)
    pond_of = [set() for _ in range(4)]   # each player's own discards, tile34
    meld_tiles = [[] for _ in range(4)]   # tile34 sitting in this player's melds
    ind = []
    hidx = [-1]
    kyoku = [0]
    oya = [0]
    ten = [[250] * 4]
    delta = [[0] * 4]
    result = [None, None]   # [winner seat, seat who dealt in]
    win_ten = [0] * 4

    def rank_of(t, seat):
        return sorted((-x, i) for i, x in enumerate(t)).index((-t[seat],
                                                               seat)) + 1

    def flush():
        if not rec:
            return
        n_opp = len(declared)
        for seat, r in rec.items():
            r["n_opp"] = sum(1 for d in declared if d != seat)
            r["won"] = 1 if result[0] == seat else 0
            r["dealin"] = 1 if result[1] == seat else 0
            r["delta"] = delta[0][seat] * 100
            r["win_ten"] = win_ten[seat]
            buf.append(r)
            stats["rows"] += 1
        rec.clear()

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            flush()
            hidx[0] += 1
            seed = payload["seed"].split(",")
            kyoku[0] = int(seed[0])
            oya[0] = int(payload["oya"])
            ten[0] = [int(x) for x in payload["ten"].split(",")]
            delta[0] = [0] * 4
            result[0] = result[1] = None
            win_ten[:] = [0] * 4
            melds = [0] * 4
            opened = [False] * 4
            last_draw = [None] * 4
            ndisc = [0] * 4
            safe.clear()
            declared.clear()
            for p in range(4):
                pond_of[p] = set()
                meld_tiles[p] = []
            reach_pending[0] = None
            seen[:] = [0] * 34
            ind[:] = [int(seed[5]) // 4]
            seen[ind[0]] += 1
            for p in range(4):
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

            # a live riichi this player must answer, and the tile they chose
            live = [d for d in declared if d != who]
            if live and who in rec:
                sset = set.intersection(*[safe[d] for d in live])
                k = classify(t34, sset)
                r = rec[who]
                r["n_after"] += 1
                if k == 0:
                    r["n_gen"] += 1
                elif k == 1:
                    r["n_suji"] += 1
                elif k == 2:
                    r["n_musuji"] += 1
                    if not tsumogiri:
                        r["n_musuji_ted"] += 1
                else:
                    r["n_honor"] += 1
                    if seen[t34] < 2:
                        r["n_live_honor"] += 1

            seen[t34] += 1
            for d in safe:                      # this tile has now passed
                safe[d].add(t34)

            if reach_pending[0] == who:
                d = who
                declared[d] = ndisc[d]
                # genbutsu against d = everything already in d's own pond,
                # plus the declaration tile itself
                safe[d] = set(pond_of[d])
                safe[d].add(t34)
                reach_pending[0] = None
                if d in rec:                 # d answered, then declared: a
                    rec[d]["my_riichi"] = 2  # maximal push
                doras = [dora_of(i) for i in ind]
                for p in range(4):
                    if p == d or p in rec:
                        continue
                    if sum(hands[p]) + 3 * melds[p] != 13:
                        stats["bad_hand"] += 1
                        continue
                    st = shanten(hands[p], melds[p])
                    nw = wn = gd = -1
                    acc = -1
                    if st == 0:
                        w = waits(list(hands[p]), melds[p])
                        nw = len(w)
                        wn = sum(4 - hands[p][t] for t in w)
                        gd = 1 if (nw >= 3 or (nw == 2 and wn >= 6)) else 0
                    elif st == 1:
                        acc = 0
                        for t in range(34):
                            if hands[p][t] >= 4:
                                continue
                            hands[p][t] += 1
                            if shanten(hands[p], melds[p]) == 0:
                                acc += 1
                            hands[p][t] -= 1
                    rec[p] = {
                        "file": path.name, "hidx": hidx[0],
                        "kyoku": kyoku[0], "seat": p,
                        "is_hero": int(p == hero),
                        "is_oya": int(p == oya[0]), "ten": ten[0][p] * 100,
                        "rank": rank_of(ten[0], p), "opp_turn": ndisc[d],
                        "my_turn": ndisc[p], "shanten": st,
                        "dora": (sum(hands[p][t] for t in doras)
                                 + sum(1 for t in meld_tiles[p]
                                       if t in doras)),
                        "n_melds": melds[p], "open": int(opened[p]),
                        "my_riichi": 1 if p in declared else 0,
                        "n_after": 0, "n_gen": 0, "n_suji": 0,
                        "n_musuji": 0, "n_honor": 0, "n_musuji_ted": 0,
                        "n_live_honor": 0, "n_wait": nw, "wait_n": wn,
                        "good": gd, "accept": acc, "win_ten": 0,
                    }
            pond_of[who].add(t34)
            continue

        if name == "N":
            who = int(payload["who"])
            kind, _t34, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
                seen[t] += 1
                meld_tiles[who].append(t)
            if kind != "ankan":
                opened[who] = True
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
            frm = int(payload["fromWho"])
            result[0] = who
            result[1] = None if who == frm else frm
            win_ten[who] = int(payload["ten"].split(",")[1])
            sc = [int(x) for x in payload["sc"].split(",")]
            for p in range(4):
                delta[0][p] += sc[2 * p + 1]
            final = [ten[0][p] + delta[0][p] for p in range(4)]
            continue

        if name == "RYUUKYOKU":
            sc = [int(x) for x in payload["sc"].split(",")]
            for p in range(4):
                delta[0][p] += sc[2 * p + 1]
            final = [ten[0][p] + delta[0][p] for p in range(4)]
            continue

    flush()
    fin = final or ten[0]
    for r in buf:
        r["final_score"] = fin[r["seat"]] * 100
        r["final_rank"] = sorted((-x, i) for i, x in
                                 enumerate(fin)).index((-fin[r["seat"]],
                                                        r["seat"])) + 1
        rows.append([r[k] for k in HEADER])


def main():
    files = sorted(SRC.glob("*.mjlog"))
    stats = dict(rows=0, files=0, errors=0, bad_hand=0)
    rows = []
    for i, path in enumerate(files, 1):
        try:
            process(path, rows, stats)
            stats["files"] += 1
        except Exception as exc:
            stats["errors"] += 1
            print("ERR %s: %r" % (path.name, exc), file=sys.stderr)
        if i % 200 == 0:
            print("  %d/%d files, %d rows" % (i, len(files), stats["rows"]))
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    for k in sorted(stats):
        print("%-10s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
