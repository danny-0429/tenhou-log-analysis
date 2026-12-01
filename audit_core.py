# -*- coding: utf-8 -*-
"""The 錯哪 audit, in Python, for ALL FOUR seats of every log.

`trainer.html` already does this in JavaScript, but only for the hero seat of the
logs a person drops in. To calibrate "what does a 五段 look like" the same audit
has to run over every seat of the whole corpus -- 6,784 player-games, each one
carrying a `<UN dan=>` label. That is what this module is for.

It is a **line-by-line port of the JS `auditLog`**, deliberately. The two must
agree exactly: `verify_audit.py` runs both over the same logs and compares the
per-game counts, because a port that has drifted is the single most likely way
for these numbers to be quietly wrong (`decode_meld`'s pon branch already did
this once in this project).

The decision state is taken at the top of the discard handler, before any
mutation. Nothing happens between a player's draw and their discard except a kan
(which is its own event followed by a replacement draw), so at that instant the
table is in exactly the state the JS calls the "draw frame".

Two limitations carried over from the JS on purpose, so the two stay comparable:
  * red fives in the CONCEALED hand are not counted as dora -- the hand is a
    34-length count array and has lost the tile ids by then. Melded aka are
    counted (the ids survive there). This understates hand value slightly and
    equally for everyone, so it mostly cancels in a between-player comparison.
  * `yaku` is not evaluated at all here; the riichi flag only asks whether the
    player was menzen, tenpai, not furiten, and never declared.
"""
from functools import lru_cache

from mahjong_core import (AKA, DISCARD_TAGS, DRAW_TAGS, decode_meld,
                          iter_events, meld_tile_ids, read_xml, shanten, waits)


@lru_cache(maxsize=1 << 20)
def sh_(key, md):
    """shanten/waits are pure, and the same shapes recur constantly across a
    corpus this size -- memoising them is what makes a full 6,784-seat pass
    finish in minutes instead of hours. Keys are tuples so they stay hashable
    and the underlying list is never handed out to be mutated."""
    return shanten(list(key), md)


@lru_cache(maxsize=1 << 19)
def wt_(key, md):
    return tuple(waits(list(key), md))


def iter_events_list(events):
    """Replay an already-materialised event list (see the look-ahead below)."""
    return iter(events)

# ---------------------------------------------------------------- 模型常數
# O2：對立直家的實測放銃率（%），依巡目 1-6 / 7-9 / 10-12 / 13+
LAD = {
    "suji": [3.11, 2.50, 2.98, 3.18],
    "kata": [4.67, 7.35, 9.24, 9.50],
    "m19":  [5.01, 5.80, 6.49, 9.31],
    "m28":  [5.71, 8.13, 7.88, 10.44],
    "m37":  [8.44, 7.07, 10.74, 11.99],
    "m456": [9.36, 12.92, 13.90, 18.75],
}
HONOR = [3.49, 1.68, 0.10, 0.00]                 # L1，依「看得見幾枚」
WALL_MULT = [0.23, 0.61, 0.87, 1.03]             # D1
THREAT = {                                        # N1 / M3
    "riichi_ko":  (1.00, 6650), "riichi_oya": (1.00, 7900),
    "dama":       (0.56, 5332), "open3": (0.41, 4670),
    "open2":      (0.31, 4033), "open1": (0.15, 3868),
}
HAND = {   # O3：押到底的和了率 W 與實際還要切幾張無筋 k
    "good": ([0.42, 0.379, 0.248, 0.229], [2.00, 1.67, 1.49, 1.39]),
    "bad":  ([0.358, 0.286, 0.212, 0.163], [2.04, 1.73, 1.57, 1.32]),
    "s1":   ([0.197, 0.188, 0.174, 0.135], [2.00, 1.76, 1.53, 1.33]),
    "s2":   ([0.112, 0.094, 0.058, 0.040], [1.97, 1.64, 1.45, 1.35]),
    "s3":   ([0.062, 0.050, 0.030, 0.020], [1.90, 1.60, 1.40, 1.30]),
}
VAL_BY_CLASS = {   # H1：押牌者實際和了時的打點，依 手牌狀態 × 寶牌
    "good": [3410, 6024, 8663, 10500], "bad": [5100, 6365, 9568, 11500],
    "s1":   [5190, 7400, 9987, 11500], "s2":  [5174, 7600, 9177, 11000],
    "s3":   [4371, 7079, 9000, 10500],
}
VSTAR = {   # L3：損益平衡打點
    "good": [3000, 3577, 5882, 6550], "bad": [2681, 4078, 6675, 7511],
    "s1":   [5423, 6383, 6227, 6767], "s2":  [8421, 9337, 15835, 15835],
}
RIICHI_EV = {"good": [1913, 1208, 1061, 739], "bad": [2236, 1799, 1074, 895]}
# M4：門前、連續摸切 k 巡 → 其實已聽牌的機率
TELL = [[0.002, 0.023, 0.045, 0.065], [0.004, 0.026, 0.067, 0.124],
        [0.004, 0.026, 0.072, 0.170], [0.002, 0.024, 0.069, 0.213],
        [0.000, 0.016, 0.067, 0.217]]
FLOOR = 200          # 差距低於這個點數當雜訊
CATS = ("genb", "push", "fold", "riichi")


def turn_band(t):
    return 0 if t <= 6 else 1 if t <= 9 else 2 if t <= 12 else 3


def dora_of(i):
    if i < 27:
        return i - i % 9 + (i % 9 + 1) % 9
    if i < 31:
        return 27 + (i - 27 + 1) % 4
    return 31 + (i - 31 + 1) % 3


def suji_class(t34, safe):
    if t34 in safe:
        return "genbutsu"
    if t34 >= 27:
        return "honor"
    s, n = t34 // 9, t34 % 9
    lo, hi = s * 9 + n - 3, s * 9 + n + 3
    if n <= 2:
        return "suji" if hi in safe else "musuji"
    if n >= 6:
        return "suji" if lo in safe else "musuji"
    a, b = lo in safe, hi in safe
    return "suji" if (a and b) else ("kata" if (a or b) else "musuji")


def musuji_key(t34):
    n = t34 % 9 + 1
    return "m19" if n in (1, 9) else "m28" if n in (2, 8) \
        else "m37" if n in (3, 7) else "m456"


def wall_level(t34, seen, hand):
    """D1：三條順子路線裡最寬鬆那條的瓶頸還剩幾枚。"""
    if t34 >= 27:
        return 3
    s, n = t34 // 9, t34 % 9

    def left(k):
        if k < 0 or k > 8:
            return -1
        i = s * 9 + k
        return 4 - seen[i] - hand[i]

    routes = []
    if n <= 6:
        routes.append(min(left(n + 1), left(n + 2)))
    if n >= 2:
        routes.append(min(left(n - 2), left(n - 1)))
    if 1 <= n <= 7:
        routes.append(min(left(n - 1), left(n + 1)))
    live = [x for x in routes if x >= 0]
    if not live:
        return 3
    return min(3, max(0, max(live)))


def tile_risk(t34, th, seen, ind, band, hand):
    """對某一位對手切這張牌的放銃率（%）。"""
    cls = suji_class(t34, th["safe"])
    if cls == "genbutsu":
        return 0.0
    if cls == "honor":
        vis = max(0, min(3, seen[t34] + hand[t34] - 1))
        return HONOR[vis] * th["mult"]
    if cls == "suji":
        base = LAD["suji"][band]
    elif cls == "kata":
        base = LAD["kata"][band]
    else:
        base = LAD[musuji_key(t34)][band] * WALL_MULT[wall_level(t34, seen, hand)]
    if t34 in [dora_of(i) for i in ind]:
        base *= 1.25
    return base * th["mult"]


def best_shape(c, md, seen):
    """14 張時手牌真正的價值：最好的那一張打法之後的型。"""
    best = None
    for t in range(34):
        if not c[t]:
            continue
        d = list(c)
        d[t] -= 1
        key = tuple(d)
        sh = sh_(key, md)
        wl = wt_(key, md) if sh == 0 else ()
        wn = sum(max(0, 4 - d[x] - seen[x]) for x in wl)
        good = len(wl) >= 3 or (len(wl) == 2 and wn >= 6)
        sc = (sh, 0 if good else 1, -wn)
        if best is None or sc < best[0]:
            best = (sc, t, sh, wl, wn, good)
    return best      # (sc, tile, shanten, waits, wait_n, good)


def audit_file(path):
    """Replay one log and audit every seat. -> {seat: counters}"""
    res = {p: dict(decisions=0, sev=0.0, **{k: 0 for k in CATS})
           for p in range(4)}
    hands = [[0] * 34 for _ in range(4)]
    melds = [[] for _ in range(4)]      # list of (kind, t34, ids)
    opened = [False] * 4
    riichi = [False] * 4
    safe = [set() for _ in range(4)]
    pond = [set() for _ in range(4)]
    seen = [0] * 34
    ndisc = [0] * 4
    streak = [0] * 4
    last_draw = [None] * 4
    declared = [False] * 4       # this hand
    tenpai_done = [False] * 4    # first menzen-tenpai node already seen
    ind = []
    reach_pending = [None]
    oya = 0
    kyoku = 0

    def nmelds(p):
        return sum(1 for m in melds[p] if m[0] != "nuki")

    def threats_of(hero):
        out = []
        for o in range(4):
            if o == hero:
                continue
            nm = nmelds(o)
            key = None
            if riichi[o]:
                key = "riichi_oya" if o == oya else "riichi_ko"
            elif opened[o] and nm >= 1:
                key = "open3" if nm >= 3 else "open2" if nm == 2 else "open1"
            else:
                b = turn_band(ndisc[o] or 1)
                st = min(4, streak[o])
                if TELL[st][b] >= 0.10:
                    key = "dama"
            if key is None:
                continue
            mult, L = THREAT[key]
            if key == "dama":
                mult *= TELL[min(4, streak[o])][turn_band(ndisc[o] or 1)]
            out.append({"seat": o, "mult": mult, "L": L, "safe": safe[o]})
        return out

    def audit(w, t34):
        """The decision: player w is about to discard t34 from a 14-tile hand."""
        md = nmelds(w)
        c14 = hands[w]
        if sum(c14) + 3 * md != 14 or not c14[t34]:
            return
        if riichi[w]:
            return                      # 立直後沒有選擇可評
        res[w]["decisions"] += 1
        band = turn_band(max(1, ndisc[w] + 1))
        b = best_shape(c14, md, seen)
        sh, good = b[2], b[5]
        cls = "good" if (sh == 0 and good) else "bad" if sh == 0 \
            else "s1" if sh == 1 else "s2" if sh == 2 else "s3"
        doras = [dora_of(i) for i in ind]
        dora = sum(c14[t] * doras.count(t) for t in range(34))
        for _k, _t, ids in melds[w]:
            for tid in ids:
                if tid // 4 in doras:
                    dora += 1
                if tid in AKA:
                    dora += 1
        value = VAL_BY_CLASS[cls][min(3, dora)]
        W, K = HAND[cls][0][band], HAND[cls][1][band]
        ths = threats_of(w)

        if ths:
            L = sum(t["L"] for t in ths) / len(ths)
            budget = W * value / (L * K) * 100

            def risk(t):
                surv = 1.0
                for th in ths:
                    surv *= 1 - tile_risk(t, th, seen, ind, band, c14) / 100
                return (1 - surv) * 100

            p_act = risk(t34)
            p_min, p_best = float("inf"), -1.0
            for t in range(34):
                if not c14[t]:
                    continue
                p = risk(t)
                if p < p_min:
                    p_min = p
                if p <= budget and p > p_best:
                    p_best = p
            if p_act > budget and p_min <= budget:
                sev = (p_act - budget) / 100 * L
                if sev >= FLOOR:
                    res[w]["genb" if p_min <= 0.005 else "push"] += 1
                    res[w]["sev"] += sev
            # 過降：拆了手，但這手牌的打點高於損益平衡點
            after = list(c14)
            after[t34] -= 1
            if sh_(tuple(after), md) > b[2] and b[2] <= 2:
                vc = cls if b[2] == 0 else ("s1" if b[2] == 1 else "s2")
                vs = VSTAR[vc][band]
                if value > vs:
                    sev = HAND[vc][0][band] * (value - vs)
                    if sev >= FLOOR:
                        res[w]["fold"] += 1
                        res[w]["sev"] += sev

        # 立直見送：每一局只看第一個門前聽牌節點
        if not opened[w] and not declared[w] and not tenpai_done[w]:
            after = list(c14)
            after[t34] -= 1
            if sh_(tuple(after), md) == 0:
                tenpai_done[w] = True
                wl = wt_(tuple(after), md)
                if not any(t in pond[w] for t in wl):
                    wn = sum(max(0, 4 - after[t] - seen[t]) for t in wl)
                    sp = "good" if (len(wl) >= 3 or (len(wl) == 2 and wn >= 6)) \
                        else "bad"
                    res[w]["riichi"] += 1
                    res[w]["sev"] += RIICHI_EV[sp][band]

    # 「這一局他到底有沒有立過直」必須先知道答案：先ダマ、幾巡後才宣言的手
    # 不算見送。所以事件先讀成 list，掃一遍記下每一局的宣言者，再重播。
    events = list(iter_events(read_xml(path)))
    declares = []          # 每一局宣言過立直的人
    cur = None
    for nm, pl in events:
        if nm == "INIT":
            cur = set()
            declares.append(cur)
        elif nm == "REACH" and cur is not None and pl.get("step") == "1":
            cur.add(int(pl["who"]))
    hidx = -1

    for name, payload in iter_events_list(events):
        if name == "INIT":
            hidx += 1
            declared = [p in declares[hidx] for p in range(4)]
            seed = payload["seed"].split(",")
            kyoku = int(seed[0])
            oya = int(payload["oya"])
            melds = [[] for _ in range(4)]
            opened = [False] * 4
            riichi = [False] * 4
            safe = [set() for _ in range(4)]
            pond = [set() for _ in range(4)]
            ndisc = [0] * 4
            streak = [0] * 4
            last_draw = [None] * 4
            tenpai_done = [False] * 4
            reach_pending[0] = None
            ind[:] = [int(seed[5]) // 4]
            seen[:] = [0] * 34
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
            w = DISCARD_TAGS[name]
            t34 = payload // 4
            declaring = reach_pending[0] == w
            audit(w, t34)                      # ← 決策點，尚未改動任何狀態

            hands[w][t34] -= 1
            tsumogiri = last_draw[w] == payload
            last_draw[w] = None
            ndisc[w] += 1
            pond[w].add(t34)
            seen[t34] += 1
            for o in range(4):
                if o == w or riichi[o]:
                    safe[o].add(t34)
            if declaring:
                riichi[w] = True
                reach_pending[0] = None
            streak[w] = streak[w] + 1 if tsumogiri else 0
            continue

        if name == "N":
            w = int(payload["who"])
            kind, t34m, removed = decode_meld(payload["m"])
            for t in removed:
                hands[w][t] -= 1
                seen[t] += 1        # 只有從手上拿出來的才是新亮出的牌
            ids = meld_tile_ids(payload["m"])
            if kind == "kakan":
                for i, m in enumerate(melds[w]):
                    if m[0] == "pon" and m[1] == t34m:
                        melds[w][i] = ("kakan", t34m, ids)
                        break
                else:
                    melds[w].append((kind, t34m, ids))
            else:
                melds[w].append((kind, t34m, ids))
            if kind != "ankan":
                opened[w] = True
            continue

        if name == "DORA":
            i = int(payload["hai"]) // 4
            ind.append(i)
            seen[i] += 1
            continue

        if name == "REACH" and payload.get("step") == "1":
            reach_pending[0] = int(payload["who"])
            continue

    return res
