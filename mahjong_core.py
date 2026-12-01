# -*- coding: utf-8 -*-
"""Tenhou mjlog parsing + tenpai/wait computation.

Tile encoding: Tenhou tile id 0..135; tile34 = id // 4.
  0-8 = 1m..9m, 9-17 = 1p..9p, 18-26 = 1s..9s, 27-33 = E,S,W,N,haku,hatsu,chun
"""
import gzip
import re

DRAW_TAGS = {"T": 0, "U": 1, "V": 2, "W": 3}
DISCARD_TAGS = {"D": 0, "E": 1, "F": 2, "G": 3}
TAG_RE = re.compile(r"<([^>]+?)/?>")
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
SIMPLE_RE = re.compile(r"^([TUVWDEFG])(\d{1,3})$")


def read_xml(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def iter_events(xml):
    """Yield (name, attrs_dict_or_tile_int) in document order."""
    for raw in TAG_RE.findall(xml):
        raw = raw.strip()
        m = SIMPLE_RE.match(raw)
        if m:
            yield m.group(1), int(m.group(2))
            continue
        name = raw.split(" ", 1)[0]
        yield name, dict(ATTR_RE.findall(raw))


def decode_meld(m):
    """Return (kind, tile34_of_meld, tiles34_removed_from_the_concealed_hand).

    kind in {chi, pon, kakan, ankan, minkan, nuki}. Only the tiles that
    actually leave the player's hand are listed: a called tile comes from an
    opponent's discard and was never in hand.
    """
    m = int(m)
    from_who = m & 0x3
    if m & 0x4:  # chi
        t = (m & 0xFC00) >> 10
        called_pos = t % 3
        t //= 3
        base34 = (t // 7) * 9 + (t % 7)
        run = [base34, base34 + 1, base34 + 2]
        return "chi", base34, [x for i, x in enumerate(run) if i != called_pos]
    if m & 0x18:  # pon or kakan
        # After the //3 the value is ALREADY a tile34 -- unlike the kan branch
        # below, where the field holds a tile136 and needs the //4. Dividing
        # again here silently decodes the wrong tile.
        t = (m & 0xFE00) >> 9
        t34 = t // 3
        if m & 0x8:
            return "pon", t34, [t34, t34]          # 2 from hand + 1 called
        return "kakan", t34, [t34]                 # the 4th copy added later
    if m & 0x20:  # nuki (3-player only)
        t34 = ((m & 0xFF00) >> 8) // 4
        return "nuki", t34, [t34]
    t34 = ((m & 0xFF00) >> 8) // 4
    if from_who == 0:
        return "ankan", t34, [t34] * 4             # all four concealed
    return "minkan", t34, [t34] * 3                # 3 from hand + 1 called


# ---------------------------------------------------------------- win check
def _sets(c, start, need):
    if need == 0:
        return not any(c)
    for i in range(start, 34):
        if not c[i]:
            continue
        if c[i] >= 3:
            c[i] -= 3
            if _sets(c, i, need - 1):
                c[i] += 3
                return True
            c[i] += 3
        if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            ok = _sets(c, i, need - 1)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
            if ok:
                return True
        return False
    return False


KOKUSHI = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def is_win(c, melds):
    """c: 34-length counts of the concealed hand (already including the
    winning tile). melds: number of completed melds (0..4)."""
    if melds == 0:
        if sum(1 for i in range(34) if c[i] == 2) == 7:
            return True
        if all(c[i] >= 1 for i in KOKUSHI) and sum(c) == 14 \
                and all(c[i] == 0 for i in range(34) if i not in KOKUSHI):
            return True
    need = 4 - melds
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _sets(c, 0, need)
            c[p] += 2
            if ok:
                return True
    return False


def waits(c13, melds):
    """Return sorted list of tile34 the hand waits on."""
    out = []
    for t in range(34):
        if c13[t] >= 4:      # cannot be completed, all four already held
            continue
        c13[t] += 1
        if is_win(c13, melds):
            out.append(t)
        c13[t] -= 1
    return out


# ------------------------------------------------------------------ shanten
def _walk(c, i, sets, parts, pair, best):
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        v = 8 - 2 * sets - parts - (1 if pair else 0)
        if v < best[0]:
            best[0] = v
        return
    room = sets + parts < 4
    if room and c[i] >= 3:
        c[i] -= 3
        _walk(c, i, sets + 1, parts, pair, best)
        c[i] += 3
    if room and i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        _walk(c, i, sets + 1, parts, pair, best)
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
    if c[i] >= 2 and not pair:
        c[i] -= 2
        _walk(c, i, sets, parts, True, best)
        c[i] += 2
    if room and c[i] >= 2:
        c[i] -= 2
        _walk(c, i, sets, parts + 1, pair, best)
        c[i] += 2
    if room and i < 27 and i % 9 <= 7 and c[i + 1]:
        c[i] -= 1; c[i + 1] -= 1
        _walk(c, i, sets, parts + 1, pair, best)
        c[i] += 1; c[i + 1] += 1
    if room and i < 27 and i % 9 <= 6 and c[i + 2]:
        c[i] -= 1; c[i + 2] -= 1
        _walk(c, i, sets, parts + 1, pair, best)
        c[i] += 1; c[i + 2] += 1
    c[i] -= 1
    _walk(c, i, sets, parts, pair, best)
    c[i] += 1


def shanten(c13, melds=0):
    """Shanten of a 13-tile hand. 0 = tenpai, -1 is not produced here.

    Standard form is 8 - 2*sets - partials - (1 if a pair is set aside), with
    sets + partials capped at 4 because a complete hand is 4 blocks + a pair.
    Chiitoitsu and kokushi are only considered for a fully concealed hand.
    """
    best = [8]
    _walk(list(c13), 0, melds, 0, False, best)
    out = best[0]
    if melds == 0:
        pairs = sum(1 for x in c13 if x >= 2)
        kinds = sum(1 for x in c13 if x)
        chiitoi = 6 - pairs + max(0, 7 - kinds)
        types = sum(1 for i in KOKUSHI if c13[i])
        kokushi = 13 - types - (1 if any(c13[i] >= 2 for i in KOKUSHI) else 0)
        out = min(out, chiitoi, kokushi)
    return out


def is_tenpai(c13, melds=0):
    """True if the 13-tile hand accepts at least one winning tile.

    Same result as bool(waits(...)) but returns on the first hit, which matters
    when this is called once per discard over a whole corpus.
    """
    for t in range(34):
        if c13[t] >= 4:
            continue
        c13[t] += 1
        ok = is_win(c13, melds)
        c13[t] -= 1
        if ok:
            return True
    return False


AKA = {16, 52, 88}          # red 5m / 5p / 5s (tile136 ids)


def meld_tile_ids(m):
    """The actual tile136 ids sitting in a meld, not just the tile34.

    Needed because red fives are only distinguishable at the id level (a red 5
    is index 0 of its rank), and a dora-bearing meld is public information a
    defender can act on. `decode_meld` deliberately returns only what leaves
    the hand; this returns every tile in the finished meld.
    """
    m = int(m)
    if m & 0x4:                                   # chi
        t = (m & 0xFC00) >> 10
        t //= 3
        base = (t // 7) * 9 + (t % 7)
        return [4 * (base + i) + ((m >> (3 + 2 * i)) & 0x3) for i in range(3)]
    if m & 0x18:                                  # pon or kakan
        unused = (m & 0x60) >> 5
        t34 = ((m & 0xFE00) >> 9) // 3
        ids = [4 * t34 + i for i in range(4) if i != unused]
        if m & 0x10:                              # kakan adds the 4th copy
            ids.append(4 * t34 + unused)
        return ids
    if m & 0x20:                                  # nuki (3-player only)
        return [(m & 0xFF00) >> 8]
    t34 = ((m & 0xFF00) >> 8) // 4                # ankan / minkan: all four
    return [4 * t34 + i for i in range(4)]
