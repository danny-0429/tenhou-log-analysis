# -*- coding: utf-8 -*-
"""One row per (discard, opponent who has called): the 副露 danger substrate.

副露 causes 49.6% of all deal-ins in this corpus -- more than riichi -- and is
the one threat with no danger model anywhere in the earlier groups. The reason
it needs its own file is that a called hand advertises itself: the melds are
face up, so unlike riichi (where the only public fact is "someone is tenpai")
or damaten (where nothing is public at all), a defender can read the THREAT
LEVEL directly off the table.

So every row pairs a discard with one opponent who has melds, and records what
that opponent's melds publicly show:

  n_melds        how many calls
  meld_dora      dora sitting in those melds, red fives INCLUDED (they are
                 visible, and `meld_tile_ids` recovers them)
  yakuhai        pons/kans of dragons, the round wind, or their own seat wind
  n_num_melds    how many melds actually contain number tiles. `suit_n == 1`
                 alone is NOT a 染手 signature -- a yakuhai pon plus a single
                 chi in any suit satisfies it, which is an ordinary hand. Real
                 染手 needs two or more number melds in the one suit.
  msuit_mask     bitmask of the number-suits present in the melds (bit 0 = m,
                 1 = p, 2 = s), so a wait can be tested against every suit the
                 player has actually shown
  suspect        the suspected 染手 suit, -1 if none
  disc_in_suit   how many of their own discards are in that suit -- a player
                 collecting a suit does not throw it away, so a low count
                 confirms the read and a high count kills it
  yakuman        2+ dragon pons (大三元), 3+ wind pons (大四喜), or all-honour
                 melds -- the rare hands worth abandoning a game for
  tenpai         hidden truth, for calibrating the above against reality

and what the discarded tile was relative to that opponent:

  danger         0 現物 (in their own pond) / 1 筋 / 2 無筋 / 3 字牌
  in_suit        the tile belongs to the suspected 染手 suit
  ron, ron_ten   this tile won the hand off the discarder, for this opponent

w0/w1/w2/wh are the number of WAIT TILE TYPES the target actually has in
manzu / pinzu / souzu / honours (0 when not tenpai). This is the honest way to
ask "what does a honitsu hand wait on": comparing deal-in rates by tile instead
is confounded, because defenders already avoid throwing the suspect suit, so
the ones that do get thrown are pre-selected as safe.

Chankan guard: a 搶槓 win takes its tile from a kan declaration, not a discard,
so attributing it to the discarder's last discard would put a deal-in on a tile
that was never thrown. The AGARI's `machi` must match the tile actually
discarded, which is also what keeps the 現物 row at exactly 0.00%.

Furiten note, same as damaten: a called player is permanently furiten only to
their OWN discards. Tiles that pass them do not accumulate into a safe set.
"""
import csv
import re
import sys
from pathlib import Path

from mahjong_core import (AKA, DISCARD_TAGS, DRAW_TAGS, decode_meld, is_tenpai,
                          iter_events, meld_tile_ids, read_xml, waits)

SRC = Path("mjlog_pf4-20_n24")
OUT = Path("open_events.csv")
FNAME_RE = re.compile(r"gm-([0-9a-f]{4}).*tw=(\d)")
HEADER = ["file", "hidx", "kyoku", "seat", "target", "is_hero", "turn",
          "n_melds", "meld_dora", "yakuhai", "suit_n", "suspect",
          "disc_in_suit", "yakuman", "n_num_melds", "msuit_mask",
          "tenpai", "riichi_live",
          "danger", "in_suit", "num", "w0", "w1", "w2", "wh",
          "ron", "ron_ten"]
DRAGONS = (31, 32, 33)


def dora_of(ind34):
    if ind34 < 27:
        return ind34 - ind34 % 9 + (ind34 % 9 + 1) % 9
    if ind34 < 31:
        return 27 + (ind34 - 27 + 1) % 4
    return 31 + (ind34 - 31 + 1) % 3


def wait_split(c13, melds, tenpai_flag):
    """Wait tile TYPES per suit (m, p, s) and honours; zeros when not tenpai."""
    if not tenpai_flag:
        return [0, 0, 0, 0]
    out = [0, 0, 0, 0]
    for t in waits(list(c13), melds):
        out[3 if t >= 27 else t // 9] += 1
    return out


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
    nmeld = [0] * 4
    mtiles = [[] for _ in range(4)]      # tile136 ids in this player's melds
    mkinds = [[] for _ in range(4)]      # (kind, tile34) per meld
    opened = [False] * 4
    riichi = [False] * 4
    tenpai = [False] * 4
    wcomp = [[0, 0, 0, 0] for _ in range(4)]
    pond = [set() for _ in range(4)]
    pond_suit = [[0, 0, 0] for _ in range(4)]
    last_draw = [None] * 4
    ndisc = [0] * 4
    last_tile = [-1] * 4
    ind = []
    last_span = [None] * 4   # (start, end) row indices from each
                             # player's most recent discard
    reach_pending = [None]
    hidx = -1
    kyoku = 0
    oya = 0

    def profile(p):
        """Everything about player p's melds that is public."""
        doras = [dora_of(i) for i in ind]
        md = sum(1 for t in mtiles[p] if t // 4 in doras) \
            + sum(1 for t in mtiles[p] if t in AKA)
        rwind = 27 + (0 if kyoku < 4 else 1)
        swind = 27 + (p - oya) % 4
        yh = sum(1 for k, t in mkinds[p]
                 if k in ("pon", "kakan", "ankan", "minkan")
                 and (t in DRAGONS or t == rwind or t == swind))
        suits_all = {t // 4 // 9 for t in mtiles[p] if t // 4 < 27}
        suits = set(suits_all)
        suit_n = len(suits)
        suspect = suits.pop() if suit_n == 1 else -1
        dpon = sum(1 for k, t in mkinds[p]
                   if k in ("pon", "kakan", "ankan", "minkan")
                   and t in DRAGONS)
        wpon = sum(1 for k, t in mkinds[p]
                   if k in ("pon", "kakan", "ankan", "minkan")
                   and 27 <= t <= 30)
        ym = 1 if (dpon >= 2 or wpon >= 3
                   or (suit_n == 0 and len(mkinds[p]) >= 2)) else 0
        dis = pond_suit[p][suspect] if suspect >= 0 else -1
        nnum = sum(1 for k, t in mkinds[p] if t < 27)
        mask = 0
        for sidx in suits_all:
            mask |= 1 << sidx
        return md, yh, suit_n, suspect, dis, ym, nnum, mask

    for name, payload in iter_events(read_xml(path)):
        if name == "INIT":
            hidx += 1
            seed = payload["seed"].split(",")
            kyoku = int(seed[0])
            oya = int(payload["oya"])
            nmeld = [0] * 4
            opened = [False] * 4
            riichi = [False] * 4
            tenpai = [False] * 4
            wcomp = [[0, 0, 0, 0] for _ in range(4)]
            last_draw = [None] * 4
            ndisc = [0] * 4
            last_span[:] = [None] * 4
            last_tile[:] = [-1] * 4
            reach_pending[0] = None
            ind[:] = [int(seed[5]) // 4]
            for p in range(4):
                pond[p] = set()
                pond_suit[p] = [0, 0, 0]
                mtiles[p] = []
                mkinds[p] = []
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
            last_draw[who] = None
            ndisc[who] += 1
            rlive = sum(1 for p in range(4) if p != who and riichi[p])

            start = len(rows)
            for tgt in range(4):
                if tgt == who or not opened[tgt]:
                    continue
                md, yh, sn, sus, dis, ym, nnum, mask = profile(tgt)
                dg = classify(t34, pond[tgt])
                rows.append([path.name, hidx, kyoku, who, tgt,
                             int(who == hero), ndisc[who], nmeld[tgt], md, yh,
                             sn, sus, dis, ym, nnum, mask,
                             int(tenpai[tgt]), rlive, dg,
                             int(sus >= 0 and t34 < 27 and t34 // 9 == sus),
                             0 if t34 >= 27 else t34 % 9 + 1,
                             wcomp[tgt][0], wcomp[tgt][1], wcomp[tgt][2],
                             wcomp[tgt][3], 0, 0])
                stats["rows"] += 1
            last_span[who] = (start, len(rows))
            last_tile[who] = t34

            pond[who].add(t34)
            if t34 < 27:
                pond_suit[who][t34 // 9] += 1
            if reach_pending[0] == who:
                riichi[who] = True
                reach_pending[0] = None
            if sum(hands[who]) + 3 * nmeld[who] == 13:
                tenpai[who] = is_tenpai(hands[who], nmeld[who])
                wcomp[who] = wait_split(hands[who], nmeld[who], tenpai[who])
            continue

        if name == "N":
            who = int(payload["who"])
            kind, t34m, removed = decode_meld(payload["m"])
            for t in removed:
                hands[who][t] -= 1
            if kind == "kakan":
                for i, (k, t) in enumerate(mkinds[who]):
                    if k == "pon" and t == t34m:
                        mkinds[who][i] = ("kakan", t34m)
                        break
                mtiles[who] = [x for x in mtiles[who] if x // 4 != t34m]
                mtiles[who].extend(meld_tile_ids(payload["m"]))
            else:
                mkinds[who].append((kind, t34m))
                mtiles[who].extend(meld_tile_ids(payload["m"]))
                if kind in ("chi", "pon", "ankan", "minkan"):
                    nmeld[who] += 1
            if kind != "ankan":
                opened[who] = True
            if sum(hands[who]) + 3 * nmeld[who] == 13:
                tenpai[who] = is_tenpai(hands[who], nmeld[who])
                wcomp[who] = wait_split(hands[who], nmeld[who], tenpai[who])
            continue

        if name == "DORA":
            ind.append(int(payload["hai"]) // 4)
            continue

        if name == "REACH" and payload.get("step") == "1":
            reach_pending[0] = int(payload["who"])
            continue

        if name == "AGARI":
            who = int(payload["who"])
            frm = int(payload["fromWho"])
            if (who != frm and last_span[frm] is not None
                    and int(payload["machi"]) // 4 == last_tile[frm]):
                # a 搶槓 wins off a kan, not off a discard, so require the
                # winning tile to be the tile that was actually thrown
                a, b = last_span[frm]
                for k in range(a, b):
                    if rows[k][4] == who:
                        rows[k][25] = 1
                        rows[k][26] = int(payload["ten"].split(",")[1])
                        stats["ron"] += 1
                        break
            continue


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
        if i % 200 == 0:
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
