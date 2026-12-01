# -*- coding: utf-8 -*-
"""把天鳳的牌譜網址變成可以丟進牌譜檢討台的 .mjlog 檔。

用法（三種都可以，可以混著用）：

    python fetch_mjlog.py "https://tenhou.net/0/?log=2024010112gm-0089-0000-0123abcd&tw=3"
    python fetch_mjlog.py urls.txt          # 一行一個網址的純文字檔
    python fetch_mjlog.py                   # 不給參數就從貼上的文字讀，貼完按 Ctrl+Z 再 Enter

預設存到 my_logs/。想換位置：  python fetch_mjlog.py urls.txt -o D:\\某個資料夾

--------------------------------------------------------------------------
網址長這樣：   https://tenhou.net/0/?log=<牌譜ID>&tw=<座位>
下載點在這裡： https://tenhou.net/0/log/?<牌譜ID>          ← 沒有 &tw

`tw` 不是下載參數，它只是「用哪一家的視角開牌譜」。但**檔名一定要把它留著**：
牌譜檔本身沒有記錄你是誰，牌譜檢討台是用檔名裡的 `tw=N` 認出哪一家是你的。
掉了這一段，工具會預設你是起家，整份報告就會在檢討別人的牌。

實測（2026-09）：這個端點回的是**未壓縮的純 XML**，不是 gz —— 網路上的教學多半
寫成 gz，照著做會拿到一個解不開的檔。本程式自己壓成 gzip 再存，這樣產出的
.mjlog 跟語料裡那 1,696 個檔完全同格式。

天鳳的規矩：牌譜下載請一次一個連線，不要開幾百條並行。所以這裡是循序下載，
每一個之間停 DELAY 秒，而且已經下載過的會直接跳過。
"""
import argparse
import gzip
import io
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

DELAY = 1.5          # 秒，兩次下載之間的間隔
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
# 牌譜 ID：YYYYMMDDHH + gm-XXXX-YYYY-<8 碼 hex>
ID_RE = re.compile(r"(\d{10}gm-[0-9a-f]{4}-\d{4}-[0-9a-f]{8})", re.I)
TW_RE = re.compile(r"[?&]tw=(\d)")


def parse_targets(text):
    """從任意一坨文字裡撈出 (牌譜ID, 座位) —— 網址、純 ID、整頁複製都吃。"""
    out, seen = [], set()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for m in ID_RE.finditer(line):
            logid = m.group(1)
            # tw 要取這一段之後最近的一個，一行有多個網址時才不會抓錯
            tail = line[m.end():]
            tw = TW_RE.search(tail)
            # 有些人是先複製 ID 再補 &tw=，所以整行找一次當備援
            if tw is None:
                tw = TW_RE.search(line)
            key = (logid, tw.group(1) if tw else None)
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
    return out


def fetch(logid):
    url = "https://tenhou.net/0/log/?" + logid
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Referer": "https://tenhou.net/0/?log=" + logid,
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
    # 端點目前回純 XML，但別假設它永遠如此
    if body[:2] == b"\x1f\x8b":
        raw = gzip.decompress(body)
    else:
        raw = body
    if b"<mjloggm" not in raw:
        head = raw[:120].decode("utf-8", "replace").strip()
        raise ValueError("回傳的不是牌譜（開頭是：%s）" % head)
    return raw


def main():
    ap = argparse.ArgumentParser(description="下載天鳳牌譜成 .mjlog")
    ap.add_argument("src", nargs="*", help="牌譜網址，或一個一行一網址的 .txt")
    ap.add_argument("-o", "--out", default="my_logs", help="輸出資料夾（預設 my_logs）")
    ap.add_argument("--seat", type=int, default=None,
                    help="網址裡沒有 tw= 時，用這個座位（0-3）")
    args = ap.parse_args()

    blob = []
    for s in args.src:
        if os.path.isfile(s):
            blob.append(io.open(s, encoding="utf-8", errors="replace").read())
        else:
            blob.append(s)
    if not blob:
        print("把牌譜網址貼進來，一行一個。貼完按 Ctrl+Z 再 Enter：", flush=True)
        blob.append(sys.stdin.read())

    targets = parse_targets("\n".join(blob))
    if not targets:
        print("沒有在輸入裡找到任何牌譜 ID。")
        print("網址要長這樣：https://tenhou.net/0/?log=2024010112gm-0089-0000-0123abcd&tw=3")
        return 1

    os.makedirs(args.out, exist_ok=True)
    ok = skip = bad = 0
    noseat = []
    for i, (logid, tw) in enumerate(targets, 1):
        if tw is None:
            if args.seat is None:
                noseat.append(logid)
                bad += 1
                print("[%d/%d] %s  ✗ 網址裡沒有 tw=，不知道哪一家是你（見下方說明）"
                      % (i, len(targets), logid))
                continue
            tw = str(args.seat)
        name = "%s&tw=%s.mjlog" % (logid, tw)
        path = os.path.join(args.out, name)
        if os.path.exists(path):
            skip += 1
            print("[%d/%d] %s  已經有了，跳過" % (i, len(targets), name))
            continue
        try:
            raw = fetch(logid)
        except urllib.error.HTTPError as e:
            bad += 1
            print("[%d/%d] %s  ✗ HTTP %s%s" % (i, len(targets), logid, e.code,
                  "（這個牌譜可能已經過期或 ID 打錯）" if e.code == 404 else ""))
        except Exception as e:
            bad += 1
            print("[%d/%d] %s  ✗ %s" % (i, len(targets), logid, e))
        else:
            with open(path, "wb") as fh:
                fh.write(gzip.compress(raw))
            ok += 1
            print("[%d/%d] %s  ✓ %d KB" % (i, len(targets), name, len(raw) // 1024))
        if i < len(targets):
            time.sleep(DELAY)      # 天鳳要求一次一個連線，不要並行

    print()
    print("成功 %d ／ 跳過 %d ／ 失敗 %d　→　%s"
          % (ok, skip, bad, os.path.abspath(args.out)))
    if noseat:
        print()
        print("有 %d 個網址沒有 tw=。tw 決定「哪一家是你」，沒有它報告會檢討錯人。"
              % len(noseat))
        print("請從牌譜連結重新複製完整網址，或加上 --seat N 指定座位（0-3）。")
    if ok:
        print("接著把 %s 裡的檔案整批拖進牌譜檢討台就可以了。" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
