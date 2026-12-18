"""The board: one read-only page showing every saved run.

    conductor board --out board.html
    conductor board --serve --port N

At the top, what is waiting for the owner, with the evidence and the command
that answers it. Below, each run and where each of its pull requests stands
in the guards' own words: merged, ready, needing the owner (and why), or
blocked (and by which rule).

The page is a single document with no scripts and no outside requests.
Everything shown that came from a pull request, a review or a model is
escaped: it is data, and a PR title must not be able to become markup. The
page cannot answer a question. It shows the command, and the owner runs it.
"""

from __future__ import annotations

import html
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import threads
from .models import latest_review

MAX_RUNS = 60
GLYPH = {"merged": "●", "ready": "○", "needs owner": "◐", "blocked": "▲", "held": "‖", "closed": "×"}
ORDER = {"waiting": 0, "running": 1, "stopped": 2, "unstarted": 3, "unreadable": 4}

CSS = """
:root{--paper:#f2ede1;--card:#faf7ef;--ink:#1c1a16;--mute:#70685a;--rule:#cfc6b2;--hot:#c2351a;
--ok:#2c6a4d;--warn:#9a620c;--stop:#8a2a2a;
--serif:"Fraunces","Recoleta","Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
--mono:"Berkeley Mono","Iosevka","JetBrains Mono","IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--paper:#14130f;--card:#1b1914;--ink:#ece6d6;--mute:#978e7c;
--rule:#39352b;--hot:#f0613f;--ok:#6fbf97;--warn:#e0a445;--stop:#e07a6f}}
*{box-sizing:border-box}
html{background:var(--paper);color:var(--ink);font:15px/1.5 var(--mono);-webkit-text-size-adjust:100%}
body{margin:0 auto;max-width:1120px;padding:0 28px 96px}
a{color:inherit}
.mast{position:relative;padding:56px 0 30px;margin-bottom:44px;border-bottom:3px double var(--ink)}
.mast:before{content:"";position:absolute;inset:22px 0 auto 0;height:33px;opacity:.5;
background:repeating-linear-gradient(to bottom,var(--rule) 0 1px,transparent 1px 8px)}
.mast h1{position:relative;margin:0;font:italic 600 clamp(44px,8vw,86px)/.92 var(--serif);letter-spacing:-.03em}
.mast h1 b{font-style:normal;font-weight:300;color:var(--hot)}
.mast p{margin:14px 0 0;color:var(--mute);font-size:12.5px;letter-spacing:.09em;text-transform:uppercase}
.mast p span{color:var(--ink)}
h2{font:italic 500 30px/1.1 var(--serif);margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--mute);font-size:12.5px;margin:0 0 22px}
section{margin-bottom:56px}
.none{border:1px dashed var(--rule);padding:22px 24px;color:var(--mute);font:italic 19px var(--serif)}
.ask{display:grid;grid-template-columns:104px 1fr;gap:0 26px;padding:26px 0 30px;border-top:1px solid var(--ink);
animation:rise .5s both}
.ask:nth-child(2){animation-delay:.07s}.ask:nth-child(3){animation-delay:.14s}.ask:nth-child(n+4){animation-delay:.2s}
@keyframes rise{from{transform:translateY(12px)}to{transform:none}}
@media (prefers-reduced-motion:reduce){.ask{animation:none}}
.num{font:300 84px/.8 var(--serif);color:var(--hot);font-feature-settings:"lnum"}
.num small{display:block;margin-top:18px;font:600 10.5px/1.3 var(--mono);letter-spacing:.14em;color:var(--mute);
text-transform:uppercase}
.ask h3{margin:0 0 10px;font:500 25px/1.2 var(--serif)}
.ask h3 em{font-style:normal;font-family:var(--mono);font-size:.78em;border-bottom:2px solid var(--hot)}
.because{margin:0 0 14px;max-width:74ch}
.because i{font-style:normal;color:var(--mute)}
dl{display:grid;grid-template-columns:max-content 1fr;gap:3px 16px;margin:0 0 14px;font-size:13px}
dt{color:var(--mute)}dd{margin:0;overflow-wrap:anywhere}
blockquote{margin:0 0 16px;padding:10px 14px;border-left:3px solid var(--rule);background:var(--card);
font-size:12.5px;white-space:pre-wrap;overflow-wrap:anywhere;color:var(--mute)}
.cmd{display:inline-block;padding:9px 14px;background:var(--ink);color:var(--paper);font-size:13px;
user-select:all;overflow-wrap:anywhere}
.cmd:before{content:"$ ";opacity:.5;user-select:none}
.hint{color:var(--mute);font-size:12px;margin-left:10px}
.run{margin-bottom:34px;background:var(--card);border:1px solid var(--rule);border-top:3px solid var(--ink)}
.run.live{border-top-color:var(--hot)}
.run header{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 18px;padding:14px 18px 12px}
.run header strong{font:600 20px var(--serif)}
.tag{font-size:10.5px;letter-spacing:.13em;text-transform:uppercase;padding:2px 7px;border:1px solid currentColor}
.tag.live{color:var(--hot)}.tag.waiting{background:var(--hot);border-color:var(--hot);color:var(--paper)}
.meta{color:var(--mute);font-size:12.5px}
.summary{padding:0 18px 12px;color:var(--mute);font-size:13px;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:400;font-size:10.5px;letter-spacing:.13em;text-transform:uppercase;color:var(--mute);
padding:7px 18px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
td{padding:10px 18px;vertical-align:top;border-bottom:1px solid var(--rule);overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}
td.pr{white-space:nowrap;font-weight:600}td.nw{white-space:nowrap}
.st{white-space:nowrap}.st b{display:inline-block;width:1.3em;font-weight:400}
.st.merged{color:var(--ok)}.st.ready{color:var(--ok)}.st.needs{color:var(--warn)}.st.blocked{color:var(--stop)}
.st.held,.st.closed{color:var(--mute)}
.rule{display:inline-block;margin:0 6px 3px 0;padding:1px 6px;font-size:11px;border:1px solid var(--stop);color:var(--stop)}
.why{color:var(--mute);font-size:12.5px;margin:2px 0 0;max-width:70ch}
.title{color:var(--mute);font-size:12px;font-weight:400;white-space:normal;max-width:30ch}
footer{margin-top:60px;padding-top:14px;border-top:1px solid var(--rule);color:var(--mute);font-size:12px}
@media (max-width:720px){body{padding:0 16px 64px}.ask{grid-template-columns:1fr}.num{font-size:56px;margin-bottom:12px}
table,tbody,tr,td{display:block}thead{display:none}td{border:0;padding:4px 16px}tr{border-bottom:1px solid var(--rule);
padding:8px 0}}
"""


def e(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _ask(n: int, p: dict[str, Any]) -> str:
    q, ev = p["question"], p["evidence"]
    kind = {"merge": "merge", "escalation": "question", "release": "release"}[q["kind"]]
    if q["kind"] == "merge":
        head = f"Merge <em>{e(q['pr'])}</em> by {e(q['method'])}?"
        because = f"<i>Asked because</i> {e(q['reason'])}."
        if q.get("conditions_addressed"):
            because += f"<br><i>The conductor says of the conditions:</i> {e(q['conditions_addressed'])}"
    elif q["kind"] == "escalation":
        head = f"About <em>{e(q['pr'])}</em>"
        because = e(q["question"])
    else:
        head = f"Release for <em>{e(q['repo'])}</em>?"
        because = e(q["action"])
    rows = []
    quote = ""
    if ev:
        rows += [("head", ev["head"][:12] or "unknown"), ("checks", ev["checks"]),
                 ("convention", ev["convention"] or "none recorded")]
        if ev["after"]:
            rows.append(("merges after", ", ".join(ev["after"])))
        rows.append(("so far", f"{ev['rounds']} review round(s), {ev['fixes']} fix(es)"))
        rv = ev.get("review")
        if rv:
            how = (f"trailer requires {rv['requires'] or 'no particular method'}" if rv["trailer"]
                   else "no trailer" if rv["verdict"] == "APPROVE" else "")
            rows.append(("latest review", f"round {rv['round']}, {rv['verdict']} of {rv['head'][:12] or 'no head'}"
                                          + (f", {how}" if how else "")))
            if rv["conditions"]:
                rows.append(("conditions", rv["conditions"]))
            for d in rv["owner_decisions"]:
                rows.append(("owner decision", d))
            quote = "<blockquote>" + e("\n".join(rv["opening"])) + "</blockquote>"
        for note in ev["notes"]:
            rows.append(("note", note))
    dl = "<dl>" + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows) + "</dl>" if rows else ""
    flags = f"--question {p['question_id']} " + " | ".join(f"--{a}" for a in p["answers"])
    live = '<span class="tag live">live</span> ' if p["kind"] == "live" else ""
    return (f'<article class="ask"><div class="num">{n}<small>{kind}</small></div><div>'
            f"<h3>{head}</h3><p class=\"because\">{because}</p>{dl}{quote}"
            f'<span class="cmd">conductor resume {e(p["thread"])} {e(flags)}</span>'
            f'<span class="hint">{live}thread {e(p["thread"])}, waiting since {e(p["updated"][:16].replace("T", " "))}'
            f"</span></div></article>")


def _pr_row(key: str, p: dict[str, Any]) -> str:
    pr = p["prs"][key]
    st = threads.standing(key, p["prs"], p["policy"])
    label = st["state"]
    cls = label.split()[0]
    if label == "merged" and st["method"]:
        text = f"merged by {st['method']}"
    elif label == "ready":
        text = f"ready to merge by {st['method']}"
    else:
        text = label
    way = ""
    if st["blocked"]:
        way = "".join(f'<span class="rule">{e(w.split(":")[0])}</span>' for w in st["blocked"])
        way += "".join(f'<p class="why">{e(w.split(":", 1)[-1].strip())}</p>' for w in st["blocked"])
    elif st["owner"]:
        way = f'<p class="why">{e(st["owner"])}</p>'
    rv = latest_review(pr)
    review = (f"r{rv['round']} {rv['verdict'].replace('_', ' ').lower()}"
              + (" · trailer" if rv.get("trailer") else "")) if rv else "none"
    title = f'<div class="title">{e(pr["brief"][:90])}</div>' if pr.get("brief") else ""
    return (f'<tr><td class="pr">{e(key)}{title}</td>'
            f'<td class="st {e(cls)}"><b>{GLYPH.get(label, "·")}</b>{e(text)}</td>'
            f'<td class="nw">{e(pr["head"][:12] or "?")}</td><td class="nw">{e(pr["ci"])}</td>'
            f'<td class="nw">{e(review)}</td><td>{way}</td></tr>')


def _run(p: dict[str, Any]) -> str:
    live = p["kind"] == "live"
    rows = "".join(_pr_row(k, p) for k in sorted(p["prs"]))
    table = (f"<table><thead><tr><th>pull request</th><th>stands</th><th>head</th><th>checks</th><th>review</th>"
             f"<th>in the way</th></tr></thead><tbody>{rows}</tbody></table>" if rows
             else '<div class="summary">nothing recorded yet</div>')
    summary = f'<div class="summary">{e(p["summary"])}</div>' if p["summary"] else ""
    return (f'<article class="run{" live" if live else ""}"><header><strong>{e(p["thread"])}</strong>'
            f'<span class="tag{" live" if live else ""}">{"live" if live else "simulated"}</span>'
            f'<span class="tag{" waiting" if p["state"] == "waiting" else ""}">{e(p["state"])}</span>'
            f'<span class="meta">{e(p["about"])} · model {e(p["model"])} · {e(p["steps"])} decisions, '
            f'{e(p["blocks"])} stopped by guards · {e(p["updated"][:16].replace("T", " "))}</span></header>'
            f"{summary}{table}</article>")


def render(sd: Path, refresh: int = 0) -> str:
    ids = threads.thread_ids(sd)
    runs = threads.peek_all(sd, MAX_RUNS)
    waiting = sorted((p for p in runs if p["state"] == "waiting"), key=lambda p: p["updated"])
    runs.sort(key=lambda p: ORDER.get(p["state"], 5))  # stable: most recent first within each group
    asks = ("".join(_ask(i, p) for i, p in enumerate(waiting, 1)) if waiting
            else '<div class="none">Nothing is waiting for you.</div>')
    body = "".join(_run(p) for p in runs) or '<div class="none">No saved runs.</div>'
    more = f" Showing the {MAX_RUNS} most recent of {len(ids)}." if len(ids) > MAX_RUNS else ""
    meta = f'<meta http-equiv="refresh" content="{int(refresh)}">' if refresh else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">{meta}
<title>Conductor board</title><style>{CSS}</style></head><body>
<div class="mast"><h1>Conductor<b>.</b></h1>
<p><span>{len(waiting)}</span> waiting for the owner &nbsp;/&nbsp; <span>{len(runs)}</span> runs &nbsp;/&nbsp;
read {e(time.strftime("%Y-%m-%d %H:%M"))}</p></div>
<section><h2>Waiting for the owner</h2>
<p class="sub">Each is a paused run. This page only shows them. Answer in a terminal with the command given.</p>
{asks}</section>
<section><h2>Runs</h2><p class="sub">Where each pull request stands, in the guards' own words.{e(more)}</p>
{body}</section>
<footer>Read-only. No scripts, no outside requests. Text from pull requests and reviews is shown as data.</footer>
</body></html>
"""


LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")


def make_server(sd: Path, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """The board as an HTTP server, rebuilt on every request. GET / only.

    Bound to a loopback address it also refuses a request whose Host header
    names anything else, so a web page elsewhere cannot read the board by
    pointing a name of its own at this machine."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            asked = (self.headers.get("Host") or "").rsplit(":", 1)[0] if host in LOOPBACK else host
            if host in LOOPBACK and asked not in LOOPBACK:
                self.send_error(403)
                return
            if self.path.split("?", 1)[0] != "/":
                self.send_error(404)
                return
            body = render(sd, refresh=30).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    try:
        return ThreadingHTTPServer((host, port), Handler)
    except OSError as err:
        raise RuntimeError(f"cannot listen on {host}:{port}: {err}") from err


def serve(sd: Path, port: int, host: str = "127.0.0.1") -> int:
    server = make_server(sd, port, host)
    print(f"conductor board on http://{host}:{port}/ (read-only; stop with Ctrl-C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
