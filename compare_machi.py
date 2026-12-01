# -*- coding: utf-8 -*-
"""同樣的表，但只看『實際和了牌』。用法: python compare_machi.py [decl|first]"""
import sys
key = [a for a in sys.argv[1:] if not a.startswith("--")]
sys.argv = [sys.argv[0], key[0] if key else "decl", "machi"] + \
           [a for a in sys.argv[1:] if a.startswith("--")]
from build_tables import main
main()
