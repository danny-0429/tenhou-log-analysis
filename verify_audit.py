# -*- coding: utf-8 -*-
"""Audit `audit_core.py` (Python) against `trainer.html`'s `auditLog` (JS).

The dan calibration runs on the Python port, but the tool a player actually
looks at runs the JavaScript one. If the two drift, the calibration describes a
model nobody is using. `decode_meld`'s pon branch already proved that a port can
look right and be silently wrong, so this is the same discipline
`verify_js_engine.py` applies to the engine, one level up.

Writes `audit_check.html`: the logs, the Python answer, and a JS loop that
recomputes every seat of every log and diffs the two in the page. Open it and
read the banner -- it says PASS only when every counter of every seat matches.

Note: no literal <body> tag, because some HTML preview
wrappers re-parent the script and it never runs.
"""
import glob
import io
import json
import sys

from audit_core import CATS, audit_file
from mahjong_core import read_xml

sys.stdout.reconfigure(encoding="utf-8")

OUT = "audit_check.html"
N_PER_RULE = 6


def main():
    files = []
    for rule in ("00a9", "0029", "0089"):        # all three table tiers
        files += sorted(glob.glob("mjlog_pf4-20_n24/*gm-%s*.mjlog" % rule))[:N_PER_RULE]
    print("驗證 %d 份牌譜 × 4 家 = %d 個座位" % (len(files), 4 * len(files)))

    logs, pyres = [], {}
    for p in files:
        name = p.replace("\\", "/").split("/")[-1]
        xml = read_xml(p)
        assert "</script>" not in xml
        logs.append({"name": name, "xml": xml})
        r = audit_file(p)
        pyres[name] = {str(s): {k: r[s][k] for k in ("decisions",) + CATS}
                       for s in range(4)}
        tot = sum(r[s]["decisions"] for s in range(4))
        flg = sum(r[s][k] for s in range(4) for k in CATS)
        print("  %-46s 決策 %4d  標記 %2d" % (name[:44], tot, flg))

    trainer = io.open("trainer.html", encoding="utf-8").read()
    inject = """
<script>
const LOGS = %s, PY = %s;
const KEYS = ["decisions","genb","push","fold","riichi"];
let bad = [], seats = 0;
S.logs = [];
for(const l of LOGS) addLog(l.xml, l.name);
for(const log of S.logs){
  for(let seat = 0; seat < 4; seat++){
    log.hero = seat;
    const r = auditLog(log);
    const c = {decisions:r.decisions, genb:0, push:0, fold:0, riichi:0};
    for(const x of r.items) c[x.cat]++;
    const p = PY[log.name][String(seat)];
    seats++;
    for(const k of KEYS){
      if(c[k] !== p[k])
        bad.push(log.name + " seat" + seat + " " + k + ": js=" + c[k] + " py=" + p[k]);
    }
  }
}
const ok = bad.length === 0;
document.title = (ok ? "PASS" : "FAIL") + " " + seats + " seats";
document.body.insertAdjacentHTML("afterbegin",
  '<div style="padding:16px;font:15px monospace;background:' +
  (ok ? "#1E7A55" : "#A8221F") + ';color:#fff">' +
  (ok ? "PASS — " + seats + " 個座位，每一個計數都相同"
      : "FAIL — " + bad.length + " 個不一致<br>" + bad.slice(0,20).join("<br>")) +
  '</div>');
</script>
""" % (json.dumps(logs, ensure_ascii=False), json.dumps(pyres))
    io.open(OUT, "w", encoding="utf-8").write(trainer + inject)
    print("wrote %s (%.0f KB) — 用瀏覽器打開看橫幅"
          % (OUT, len(trainer + inject) / 1024))


if __name__ == "__main__":
    main()
