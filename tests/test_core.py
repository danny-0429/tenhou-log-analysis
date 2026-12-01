# -*- coding: utf-8 -*-
"""不需要牌譜資料就能跑的核心單元測試：python -m unittest discover tests"""
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mahjong_core as mc  # noqa: E402


def hand(spec):
    """'123m456p789s11z' -> 34 格張數陣列（z: 1-7 = 東南西北白發中）。"""
    c = [0] * 34
    digits = []
    for ch in spec:
        if ch.isdigit():
            digits.append(int(ch))
        else:
            off = {"m": 0, "p": 9, "s": 18, "z": 27}[ch]
            for d in digits:
                c[off + d - 1] += 1
            digits = []
    return c


def t34(spec):
    return [i for i, n in enumerate(hand(spec)) for _ in range(n)]


class TestWaits(unittest.TestCase):
    def test_shanpon(self):
        c = hand("123456789m1122p")
        self.assertEqual(mc.shanten(c), 0)
        self.assertEqual(sorted(mc.waits(c, 0)), t34("12p"))

    def test_nobetan(self):
        c = hand("1234m567p789s111z")
        self.assertEqual(sorted(mc.waits(c, 0)), t34("14m"))

    def test_kokushi_13_sided(self):
        c = hand("19m19p19s1234567z")
        self.assertEqual(mc.shanten(c), 0)
        self.assertEqual(sorted(mc.waits(c, 0)), t34("19m19p19s1234567z"))

    def test_chiitoitsu(self):
        c = hand("1133m2266p88s1155z")[:]  # 14 張 -> 拿掉一張變 13 張
        c[27 + 4] -= 1                       # 5z 剩一張
        self.assertEqual(mc.shanten(c), 0)
        self.assertIn(27 + 4, mc.waits(c, 0))

    def test_not_tenpai(self):
        c = hand("147m258p369s1234z")
        self.assertGreater(mc.shanten(c), 0)
        self.assertEqual(mc.waits(c, 0), [])


class TestDecodeMeld(unittest.TestCase):
    def test_pon_uses_tile34_after_div3(self):
        # 碰 5m（tile34=4），被叫的是第 2 張，來自對家
        m = ((4 * 3 + 1) << 9) | 0x8 | 2
        self.assertEqual(mc.decode_meld(m), ("pon", 4, [4, 4]))

    def test_ankan_uses_tile136(self):
        m = ((4 * 4) << 8) | 0          # 暗槓 5m，tile136 = 16
        self.assertEqual(mc.decode_meld(m), ("ankan", 4, [4, 4, 4, 4]))


class TestAgainstVectors(unittest.TestCase):
    """js_vectors.json 是給 JS 引擎比對用的向量；Python 版本也必須全部吻合。"""

    def test_vectors(self):
        data = json.loads((ROOT / "js_vectors.json").read_text(encoding="utf-8"))
        hands = data["hands"]
        self.assertGreater(len(hands), 100)
        for h in hands:
            self.assertEqual(mc.shanten(h["c"], h["melds"]), h["shanten"])
            self.assertEqual(sorted(mc.waits(h["c"], h["melds"])), sorted(h["waits"]))


if __name__ == "__main__":
    unittest.main()
