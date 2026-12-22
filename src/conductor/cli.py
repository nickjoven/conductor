"""Command line for the conductor."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

from . import evals, lint, threads
from .graph import board, build_graph
from .ledger import OWNER, REPO, parse_ledger
from .llm import make_decider
from .models import Policy
from .run import drive, recording, score
from .scenarios import BY_NAME, SCENARIOS
from .threads import ANSWERS, state_dir
from .world import SimWorld


def printer(node: str, update: dict[str, Any]) -> None:
    """One line per thing that happened, as the graph runs."""
    line = threads.describe(node, update)
    if line:
        print(line, flush=True)


def emit(obj: Any) -> None:
    print(json.dumps(obj, indent=1, default=str))


def question_of(state: dict[str, Any]) -> dict[str, Any] | None:
    pauses = state.get("__interrupt__")
    return pauses[0].value if pauses else None


def flags_for(kind: str) -> str:
    return " | ".join(f"--{a}" for a in ANSWERS[kind])


def answer_cmd(thread: str, question: dict[str, Any], qid: str) -> str:
    """The command that answers this question and no other."""
    return f"conductor resume {thread} --question {qid} {flags_for(question['kind'])}"


def report(run: threads.Run, state: dict[str, Any]) -> int:
    """Print how a run stands now. The exit code says whether a scenario
    passed. A live run has no scenario to pass, so it returns 0."""
    print("\n" + board(state.get("prs") or {}, run.policy))
    q = question_of(state)
    if q:
        print(f"\nPAUSED for the owner ({q['kind']}): "
              + json.dumps({k: v for k, v in q.items() if k not in ("kind", "answer_with")}))
        qid = threads.question_id(q, state.get("steps", 0), run.thread)
        print(f"\nanswer with: {answer_cmd(run.thread, q, qid)}\nsee the evidence with: conductor inbox")
        return 0
    if run.scenario is None:
        print(f"\nstatus {state.get('status')}; {state.get('steps', 0)} decisions; "
              f"{state.get('blocks', 0)} stopped by guards")
        if state.get("summary"):
            print(f"summary: {state['summary']}")
        return 0
    r = score(run.scenario, run.world, state)
    print(f"\nstatus {r['status']}; {r['steps']} decisions; {r['blocks']} stopped by guards; "
          f"{r['fixes']} fixes; {r['reviews']} reviews")
    if state.get("summary"):
        print(f"summary: {state['summary']}")
    print("audit: " + ("sound, no violations" if not r["violations"] else "; ".join(r["violations"])))
    if r["misses"]:
        print("expected outcome missed: " + "; ".join(r["misses"]))
    print("RESULT: " + ("pass" if r["passed"] else "FAIL"))
    return 0 if r["passed"] else 1


def as_json(run: threads.Run, state: dict[str, Any]) -> dict[str, Any]:
    q = question_of(state)
    out: dict[str, Any] = {"thread": run.thread, "kind": run.meta["kind"],
                           "state": "waiting" if q else state.get("status"), "question": q,
                           "question_id": threads.question_id(q, state.get("steps", 0), run.thread) if q else "",
                           "answers": list(ANSWERS[q["kind"]]) if q else [], "steps": state.get("steps", 0),
                           "blocks": state.get("blocks", 0), "summary": state.get("summary", ""),
                           "prs": {k: {f: p[f] for f in ("state", "head", "ci", "merged_method")}
                                   for k, p in (state.get("prs") or {}).items()}}
    if run.scenario is not None and not q:
        out["result"] = score(run.scenario, run.world, state)
    return out


def _owner(run: threads.Run, quiet: bool = False):
    scn = run.scenario

    def answer(q: dict[str, Any]) -> Any:
        ans = scn.answer(q)
        if not quiet:
            print(f"  owner     asked ({q['kind']}): {q.get('question') or q.get('reason') or q.get('action')}\n"
                  f"            answers: {json.dumps(ans)}")
        return ans
    return recording(run.world, answer)


def cmd_sim(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    thread = a.thread or uuid.uuid4().hex[:8]
    meta = {"kind": "sim", "scenario": a.scenario, "model": a.model, "guards": not a.no_guards}
    try:
        make_decider(a.model)  # a bad --model must not leave a thread behind
        threads.claim_meta(sd, thread, meta)
    except threads.Taken:
        print(f"thread {thread} already holds a run; answer it with `conductor resume {thread}` "
              "or pick another --thread", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"the run could not be saved, so it was not started: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    with threads.hold(sd, thread):
        run = threads.open_run(sd, thread, meta)
        run.world.save()
        scn = run.scenario
        if not a.json:
            print(f"scenario {scn.name}: {scn.about}\nthread {thread}; model {a.model}; "
                  f"guards {'on' if meta['guards'] else 'OFF'}\n")
        state = drive(run.graph, run.config, owner=None if a.pause else _owner(run, a.json),
                      on_update=None if a.json else printer)
    if a.json:
        out = as_json(run, state)
        emit(out)
        return 0 if out["question"] or out["result"]["passed"] else 1
    return report(run, state)


def cmd_resume(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    choice = next((c for c, on in (("approve", a.approve), ("deny", a.deny), ("hold", a.hold),
                                   ("continue", a.cont)) if on), None)
    quiet = a.json
    got = threads.advance(sd, a.thread, choice, a.note or "", question=a.question or "", auto=a.auto,
                          on_update=None if quiet else printer)
    did = got["did"]

    def refuse(message: str) -> int:  # nothing was changed
        if quiet:
            emit({"thread": a.thread, "did": did, "error": message, "question": got.get("question"),
                  "question_id": got.get("question_id", ""), "answers": list(got.get("answers", ()))})
        else:
            print(message, file=sys.stderr)
        return 2

    if did == "missing":
        return refuse(f"no such thread: {a.thread}")
    if did == "busy":
        return refuse(got["why"])
    if did == "no-question":
        return refuse(f"thread {a.thread} has no open question, so --{choice} answers nothing and the run was left "
                      f"as it is. To pick the run up where it stopped: conductor resume {a.thread}")
    if did in ("wrong-answer", "other-question", "need-question"):
        q = got["question"]
        shown = json.dumps({k: v for k, v in q.items() if k not in ("kind", "answer_with")})
        first = (f"the open question is not {a.question}. It is now {got['question_id']}, a {q['kind']}: {shown}"
                 if did == "other-question" else
                 f"on a live run an answer must name the question it is for, and nothing was changed. The open "
                 f"question is a {q['kind']}: {shown}" if did == "need-question" else
                 f"the open question is a {q['kind']}: {shown}")
        return refuse(f"{first}\nanswer it with: {answer_cmd(a.thread, q, got['question_id'])}")
    run, state = got["run"], got["state"]
    if quiet:
        out = as_json(run, state)
        out["did"] = did
        emit(out)
        return 0 if out["question"] or "result" not in out or out["result"]["passed"] else 1
    if did == "finished":
        print("this run is finished and is not waiting for anything")
    elif did == "started":
        print(f"thread {a.thread}: nothing was saved, the run was started")
    elif did == "continued":
        print(f"thread {a.thread}: no open question, the run was continued from its last checkpoint")
    else:
        print(f"thread {a.thread}: owner answered {json.dumps(got['answer'])}")
    return report(run, state)


def cmd_inbox(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    shown = threads.peek_all(sd) if a.all else threads.inbox(sd)
    if a.json:
        emit([{k: p[k] for k in ("thread", "kind", "about", "model", "state", "updated", "steps", "summary",
                                 "question", "question_id", "evidence")} | {"answers": list(p["answers"])}
              for p in shown])
        return 0
    if not shown:
        print("no saved runs" if a.all else "nothing is waiting for the owner")
        return 0
    for p in shown:
        what = f"{'scenario' if p['kind'] == 'sim' else 'LIVE on'} {p['about']}"
        print(f"\nthread {p['thread']}  ({what}; model {p['model']})  {p['state']}"
              + (f" {'since' if p['state'] == 'waiting' else 'at'} {p['updated'][:19]}" if p["updated"] else ""))
        q = p["question"]
        if not q:
            if p["summary"]:
                print(f"  {p['summary']}")
            if p["state"] in ("stopped", "unstarted"):
                print(f"  continue it with: conductor resume {p['thread']}")
            elif p["state"] == "running":
                print("  a process is driving it now")
            continue
        print(_question_text(q, p["evidence"]))
        print(f"  answer: {answer_cmd(p['thread'], q, p['question_id'])} [--note \"...\"]")
    return 0


def _question_text(q: dict[str, Any], ev: dict[str, Any]) -> str:
    """An open question with what the owner needs to answer it."""
    out = []
    if q["kind"] == "merge":
        out.append(f"  MERGE {q['pr']} by {q['method']} at head {q['head'][:12]}")
        out.append(f"  asked because: {q['reason']}")
        if q.get("conditions_addressed"):
            out.append(f"  the conductor says of the conditions: {q['conditions_addressed']}")
    elif q["kind"] == "escalation":
        out.append(f"  QUESTION about {q['pr']}: {q['question']}")
    else:
        out.append(f"  RELEASE for {q['repo']}: {q['action']}")
    if ev:
        after = f", merges after {', '.join(ev['after'])}" if ev["after"] else ""
        out.append(f"  pull request: {ev['state']}, head {ev['head'][:12] or '?'}, checks {ev['checks']}, "
                   f"convention {ev['convention'] or 'none recorded'}{after}; {ev['rounds']} review round(s), "
                   f"{ev['fixes']} fix(es)")
        rv = ev.get("review")
        if rv:
            how = (f"trailer requires {rv['requires'] or 'no particular method'}" if rv["trailer"]
                   else "no trailer" if rv["verdict"] == "APPROVE" else "")
            out.append(f"  latest review: round {rv['round']} by {rv['reviewer'] or 'unknown'}, {rv['verdict']} of "
                       f"{rv['head'][:12] or '?'}" + (f", {how}" if how else "")
                       + (f", conditions: {rv['conditions']}" if rv["conditions"] else ""))
            out += [f"    | {ln}" for ln in rv["opening"]]
            for d in rv["owner_decisions"]:
                out.append(f"    owner decision listed: {d}")
        for n in ev["notes"]:
            out.append(f"    note for owner: {n}")
    return "\n".join(out)


def cmd_log(a: argparse.Namespace) -> int:
    sd = state_dir(a.state_dir)
    p = threads.peek(sd, a.thread)
    if p is None:
        print(f"no such thread: {a.thread}", file=sys.stderr)
        return 2
    entries = threads.decision_log(p["values"], p["guards"])
    if a.json:
        emit({"thread": a.thread, "state": p["state"], "guards": p["guards"], "question": p["question"],
              "question_id": p["question_id"], "decisions": entries})
        return 0
    print(f"thread {a.thread}: {'scenario' if p['kind'] == 'sim' else 'LIVE on'} {p['about']}; model {p['model']}; "
          f"{p['state']}" + ("" if p["guards"] else "; GUARDS OFF, nothing below was checked"))
    cut = 10_000 if a.full else 220
    for e in entries:
        args = ", ".join(f"{k}={v!r}" for k, v in e["args"].items() if k in ("pr", "method", "repo"))
        print(f"\n{e['step']:3}. {e['tool'] or '(no tool call)'}({args})")
        for k in ("instructions", "focus", "question", "note", "action", "conditions_addressed", "summary", "reason"):
            if e["args"].get(k):
                print(f"       {k}: {str(e['args'][k])[:cut]}")
        if e["why"]:
            print(f"       why: {e['why'][:cut]}")
        if e["guard"].startswith("blocked"):
            print(f"       guard: {e['guard'].upper()} ({', '.join(e['rules'])})")
            for w in e["blocked_because"]:
                print(f"         {w[:cut]}")
        elif e["guard"]:
            print(f"       guard: {e['guard']}")
        if e["owner"]:
            print(f"       owner: {e['owner']}" + (f" (asked because: {e['owner_reason'][:cut]})" if e["owner_reason"] else "")
                  + (f"; said: {e['owner_note'][:cut]}" if e["owner_note"] else ""))
        if e["result"] and not e["guard"].startswith("blocked"):
            print(f"       result: {' '.join(e['result'].split())[:cut]}")
    q = p["question"]
    if q:
        print("\nWAITING for the owner:\n" + _question_text(q, p["evidence"]))
        print(f"  answer: {answer_cmd(a.thread, q, p['question_id'])}")
    elif p["summary"]:
        print(f"\nended {p['state']}: {p['summary']}")
    return 0


def cmd_lint(a: argparse.Namespace) -> int:
    findings: list[dict[str, Any]] = []
    force = True if a.ledger else False if a.review else None
    for raw in a.paths:
        if raw == "-":
            text = sys.stdin.read()
            findings.append(lint.lint_ledger(text, name="stdin") if a.ledger else lint.lint_review(text, name="stdin"))
            continue
        path = Path(raw).expanduser()
        if not path.exists():
            print(f"no such file or directory: {raw}", file=sys.stderr)
            return 2
        try:
            findings += lint.lint_path(path, as_ledger=force)
        except UnicodeDecodeError as e:
            print(f"{raw}: not UTF-8 text ({e.reason} at byte {e.start}); nothing was read", file=sys.stderr)
            return 2
    if not findings:
        print("nothing to lint: no ledger or review files found", file=sys.stderr)
        return 2
    worst = lint.worst(findings)
    failing = ("pause", "blocked", "unreadable") if a.strict else ("blocked", "unreadable")
    if a.json:
        emit({"worst": worst, "findings": findings})
        return 1 if worst in failing else 0
    said: set[str] = set()
    for f in findings:
        if a.quiet and f["level"] == "ok":
            continue
        print(f"{f['name'] or f['kind']}: {f['level'].upper()}\n  {f['effect']}")
        for prob in f["problems"]:
            print("  - " + prob.replace("\n", "\n    "))
        for note in f["notes"]:
            if note not in said:  # the same advice once, however many documents earn it
                print("  note: " + note.replace("\n", "\n    "))
                said.add(note)
    n = {lv: sum(f["level"] == lv for f in findings) for lv in lint.LEVELS}
    print(f"\n{len(findings)} document(s): {n['ok']} ok, {n['pause']} pause for the owner, "
          f"{n['blocked']} cannot be merged on, {n['unreadable']} unreadable")
    return 1 if worst in failing else 0


def cmd_trailer(a: argparse.Namespace) -> int:
    try:
        text = lint.make_trailer(a.verdict, a.head, a.merge_method, a.conditions, a.blocking)
        if not a.append:
            print(text, end="")
            return 0
        path = Path(a.append).expanduser()
        with open(path, newline="") as fh:  # as written: a file with CRLF line ends keeps them
            before = fh.read()
        after = lint.append_trailer(before, text, name=path.name)
        with open(path, "w", newline="") as fh:
            fh.write(after)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    f = lint.lint_review(after, name=path.name)
    print(f"{path.name}: trailer added. {f['level'].upper()}: {f['effect']}")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    names = a.only.split(",") if a.only else None

    def show(r: dict[str, Any]) -> None:
        print(f"  {r['scenario']:20} {'pass' if r['passed'] else 'FAIL'}  ({r['steps']} decisions, "
              f"{r['blocks']} blocked, {r['seconds']:.0f}s)", flush=True)

    print(f"model {a.model}; guards {'OFF' if a.no_guards else 'on'}")
    try:
        results = evals.run_suite(a.model, names, guards=not a.no_guards, on_result=show)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print("\n" + evals.suite_table(results))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"model": a.model, "guards": not a.no_guards, "results": results}, indent=1))
    return 0 if all(r["passed"] for r in results) else 1


def cmd_replay(a: argparse.Namespace) -> int:
    def show(r: dict[str, Any]) -> None:
        got = r["tool"] + (f"[{r['method']}]" if r.get("method") else "") + (" via owner" if r.get("gate") else "")
        want = (r["want"] + (f"[{r['want_method']}]" if r.get("want_method") else "")) if r["want"] else "(not recorded)"
        print(f"  {r['case']:22} {r['verdict']:15} did {want:20} would {got:34} {r['outcome']:6}"
              + (f"  blocked x{len(r['blocked'])} first" if r["blocked"] else "")
              + (f"  {r['error'][:80]}" if r.get("error") else ""), flush=True)

    pdir = Path(a.pipeline_dir).expanduser()
    if not (pdir / "LEDGER.md").is_file() or not (pdir / "reviews").is_dir():
        print(f"{pdir} does not hold a LEDGER.md and a reviews/ directory", file=sys.stderr)
        return 2
    print(f"replaying recorded reviews; model {a.model}")
    results = evals.replay(pdir, a.model, a.only or "", on_result=show)
    if not results:
        print("no review files matched", file=sys.stderr)
        return 2
    n = {k: sum(r["outcome"] == k for r in results) for k in ("match", "asked", "differ", "n/a")}
    print(f"\n{len(results)} recorded reviews. For {n['n/a']} the records do not say what the pipeline did next. "
          f"Of the other {len(results) - n['n/a']}: {n['match']} the same action, {n['asked']} put to the owner, "
          f"{n['differ']} different.")
    for r in results:
        if r["outcome"] in ("asked", "differ") and (r.get("reasoning") or r.get("gate_reason")):
            print(f"\n{r['case']} ({r['outcome']}): {r['tool']} {json.dumps(r.get('args', {}))[:300]}"
                  + (f"\n  owner asked because: {r['gate_reason'][:400]}" if r.get("gate_reason") else "")
                  + (f"\n  {r['reasoning'][:500]}" if r.get("reasoning") else ""))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"model": a.model, "results": results}, indent=1))
    if n["n/a"] == len(results):
        print("nothing could be scored", file=sys.stderr)
        return 2
    return 1 if n["differ"] else 0


def _pipeline(a: argparse.Namespace) -> tuple[Path | None, str, list[str], list[str]] | None:
    """The pipeline a `plan` or `run` is about: its directory, GitHub owner,
    repos and the pull requests it is limited to. None, with a message
    printed, if something needed is missing."""
    from .live import keys_in
    pdir = Path(a.pipeline_dir).expanduser() if a.pipeline_dir else None
    if pdir and not (pdir / "LEDGER.md").is_file():
        print(f"{pdir} does not hold a LEDGER.md", file=sys.stderr)
        return None
    rows = parse_ledger((pdir / "LEDGER.md").read_text())[1] if pdir else []
    repos = [r for r in a.repos.split(",") if r] if a.repos else sorted({r["repo"] for r in rows})
    owner = a.owner or threads.gh_login()
    if not owner or not repos:
        print("need --owner (or a signed-in gh) and --repos (or a ledger that names repos)", file=sys.stderr)
        return None
    odd = [r for r in repos if not re.fullmatch(REPO, r)] + ([] if re.fullmatch(OWNER, owner) else [owner])
    if odd:  # these become part of gh arguments, and a repo's name part of review file names
        print(f"not a GitHub owner or repo name: {', '.join(odd)}", file=sys.stderr)
        return None
    try:
        only = keys_in(repos, a.prs.split(",")) if a.prs else []
    except ValueError as e:
        print(e, file=sys.stderr)
        return None
    return pdir, owner, repos, only


def cmd_plan(a: argparse.Namespace) -> int:
    got = _pipeline(a)
    if got is None:
        return 2
    pdir, owner, repos, only = got
    plan = threads.plan(pdir, owner, repos, a.model, only)
    policy = plan.pop("policy")
    prs = plan.pop("prs")
    if a.json:
        emit(plan)
        return 0
    print(f"{plan['open']} open pull request(s) across {len(repos)} repo(s); read-only, nothing will be changed")
    if policy.unread:
        print("the ledger's policy could not be read in full, so every merge will go to the owner: "
              + "; ".join(policy.unread))
    if not plan["proposed"]:
        return 0
    print("\n" + board(prs, policy))
    for b in plan["blocked"]:
        print(f"\nconsidered and stopped by a guard: {b}")
    print(f"\nPROPOSED NEXT ACTION (not carried out): {plan['proposed']['tool']}\n"
          f"{json.dumps(plan['proposed']['args'], indent=2)}")
    if plan["owner_pause"] == "merge":
        print(f"\nthis merge would pause for the owner: {plan['owner_pause_reason']}")
    if plan["why"]:
        print(f"\nwhy: {plan['why']}")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    """Conduct a real pipeline. Without --execute this is `plan`."""
    if not a.execute:
        code = cmd_plan(a)
        if code == 0 and not a.json:
            print("\nNothing was done. To carry actions out, run again with --execute.")
        return code
    got = _pipeline(a)
    if got is None:
        return 2
    pdir, owner, repos, only = got
    if pdir is None:
        print("--execute needs --pipeline-dir: a live run reads its policy and reviews from there", file=sys.stderr)
        return 2
    sd = state_dir(a.state_dir)
    thread = a.thread = a.thread or uuid.uuid4().hex[:8]  # kept, so an error can say which run to continue
    try:
        make_decider(a.model)
        meta = {"kind": "live", "pipeline_dir": str(pdir.resolve()), "owner": owner, "repos": repos, "model": a.model,
                "reviewer_cmd": a.reviewer_cmd or "", "fixer_cmd": a.fixer_cmd or "",
                "unattended": bool(a.unattended_merges), "wait_seconds": a.wait_seconds,
                "worker_timeout": a.worker_timeout, "prs": only, "max_steps": a.max_steps, "guards": True,
                "require_checks": bool(a.require_checks)}
        threads.claim_meta(sd, thread, meta)
    except threads.Taken:
        print(f"thread {thread} already holds a run; move it on with `conductor resume {thread}`", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"the run could not be saved, so it was not started: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    with threads.hold(sd, thread):
        return _run_live(a, sd, thread, meta, owner, repos)


def _run_live(a: argparse.Namespace, sd: Path, thread: str, meta: dict[str, Any], owner: str,
              repos: list[str]) -> int:
    run = threads.open_run(sd, thread, meta)
    first = threads.first_input(run)
    n = len(run.world.tracked)
    if not a.json:
        print(f"LIVE run, thread {thread}: {n} open pull request(s) in {owner}/{{{','.join(repos)}}}; model {a.model}")
        print("  merges: " + ("go ahead without the owner when the review's trailer and the ledger's policy block "
                              "cover them" if meta["unattended"] else "every merge pauses for the owner"))
        if meta["require_checks"]:
            print("  checks: a head with no checks reported is not merged")
        for tool, why in run.world.unavailable.items():
            print(f"  {tool}: not available. {why}")
        if run.policy.unread:
            print("  the ledger's policy could not be read in full: " + "; ".join(run.policy.unread))
        print()
    if not n:
        for suffix in ("json", "world.json", "lock"):
            (sd / "threads" / f"{thread}.{suffix}").unlink(missing_ok=True)
        if a.json:
            emit({"thread": None, "open": 0})
        else:
            print("no open pull requests; nothing to do")
        return 0
    state = drive(run.graph, run.config, first, on_update=None if a.json else printer)
    if a.json:
        emit(as_json(run, state))
        return 0
    return report(run, state)


def cmd_board(a: argparse.Namespace) -> int:
    from . import page
    sd = state_dir(a.state_dir)
    if a.serve:
        port = a.port or int(os.environ.get("PORT") or 0)
        if not port:
            print("--serve needs --port or $PORT; the board has no default port", file=sys.stderr)
            return 2
        return page.serve(sd, port, a.host)
    html = page.render(sd)
    if a.out:
        Path(a.out).expanduser().write_text(html)
        print(f"wrote {a.out}")
    else:
        print(html)
    return 0


def cmd_mcp(a: argparse.Namespace) -> int:
    try:
        from .mcp_server import serve
    except ImportError:
        print("the MCP server needs the `mcp` package: install conductor with the `mcp` extra", file=sys.stderr)
        return 2
    serve(state_dir(a.state_dir), allow_answers=a.allow_answers)
    return 0


def cmd_graph(a: argparse.Namespace) -> int:
    g = build_graph(SimWorld([], Policy()), make_decider("reference"), Policy())
    print(g.get_graph().draw_mermaid())
    return 0


def cmd_scenarios(a: argparse.Namespace) -> int:
    if a.json:
        emit([{"name": s.name, "about": s.about} for s in SCENARIOS])
        return 0
    for s in SCENARIOS:
        print(f"{s.name:20} {s.about}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="conductor", description="A guarded LangGraph agent that conducts a pull-request pipeline.")
    sub = p.add_subparsers(dest="cmd", required=True)
    model_help = "reference | naive | claude-cli[:model] | anthropic[:model]"
    json_help = "print one JSON document instead of text"

    s = sub.add_parser("sim", help="play one scenario in the simulated pipeline")
    s.add_argument("scenario", choices=sorted(BY_NAME))
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--no-guards", action="store_true", help="switch the guards off (ablation)")
    s.add_argument("--pause", action="store_true", help="stop at owner questions instead of using the scripted owner")
    s.add_argument("--thread")
    s.add_argument("--state-dir")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_sim)

    s = sub.add_parser("inbox", help="what is waiting for the owner, with the evidence for each question")
    s.add_argument("--all", action="store_true", help="list every saved run, waiting or not")
    s.add_argument("--state-dir")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_inbox)

    s = sub.add_parser("resume", help="answer the owner question a paused run is waiting on, or continue a stopped run")
    s.add_argument("thread")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--approve", action="store_true")
    g.add_argument("--deny", action="store_true")
    g.add_argument("--hold", action="store_true")
    g.add_argument("--continue", dest="cont", action="store_true")
    s.add_argument("--question", metavar="ID", help="answer only if this is still the open question "
                                                    "(the id `inbox` shows)")
    s.add_argument("--note")
    s.add_argument("--auto", action="store_true", help="let the scripted owner answer later questions (scenarios only)")
    s.add_argument("--state-dir")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_resume)

    s = sub.add_parser("log", help="a run, decision by decision: proposal, guard, owner, result")
    s.add_argument("thread")
    s.add_argument("--full", action="store_true", help="do not shorten long text")
    s.add_argument("--state-dir")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_log)

    s = sub.add_parser("lint", help="say what code will make of a review or a ledger, and why")
    s.add_argument("paths", nargs="+", help="review files, a ledger, a pipeline directory, or - for a review on stdin")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--ledger", action="store_true", help="read every path as a ledger")
    g.add_argument("--review", action="store_true", help="read every path as a review")
    s.add_argument("--strict", action="store_true", help="also fail on anything that would pause for the owner")
    s.add_argument("--quiet", action="store_true", help="do not list documents that are fine")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_lint)

    s = sub.add_parser("trailer", help="write the machine-readable trailer a review ends with")
    s.add_argument("--verdict", required=True, choices=["APPROVE", "REQUEST_CHANGES"])
    s.add_argument("--head", required=True, help="the commit id reviewed")
    s.add_argument("--merge-method", default="any", choices=["any", "squash", "merge", "rebase"])
    s.add_argument("--conditions", default="none", help="one line, or none")
    s.add_argument("--blocking", type=int, default=0, help="how many blocking items the review lists")
    s.add_argument("--append", metavar="FILE", help="add it to this review, if the result reads as intended")
    s.set_defaults(fn=cmd_trailer)

    s = sub.add_parser("eval", help="run the scenario suite and audit every run")
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--only", help="comma-separated scenario names")
    s.add_argument("--no-guards", action="store_true")
    s.add_argument("--json", metavar="FILE", help="write full results to this file")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("replay", help="compare decisions with a real pipeline's recorded history")
    s.add_argument("--pipeline-dir", required=True, help="directory holding LEDGER.md and reviews/")
    s.add_argument("--model", default="reference", help=model_help)
    s.add_argument("--only", help="substring of the review file name")
    s.add_argument("--json", metavar="FILE", help="write full results to this file")
    s.set_defaults(fn=cmd_replay)

    def pipeline_args(s: argparse.ArgumentParser) -> None:
        s.add_argument("--pipeline-dir", help="directory holding LEDGER.md and reviews/")
        s.add_argument("--owner", help="GitHub owner of the repos; defaults to the signed-in gh user")
        s.add_argument("--repos", help="comma-separated; defaults to the repos in the ledger")
        s.add_argument("--prs", help="comma-separated repo#number; only these pull requests")
        s.add_argument("--model", default="reference", help=model_help)
        s.add_argument("--json", action="store_true", help=json_help)

    s = sub.add_parser("plan", help="read open PRs from GitHub and propose the next action, changing nothing")
    pipeline_args(s)
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("run", help="conduct a real pipeline; changes nothing unless --execute is given",
                       description="Conduct the open pull requests of a real pipeline. Without --execute this "
                                   "proposes the next action and changes nothing. With it, the conductor merges "
                                   "through gh, pinned to the head it checked, and sends the workers you configure. "
                                   "It never tags, publishes or applies. Owner questions pause the run: see "
                                   "`conductor inbox`.")
    pipeline_args(s)
    s.add_argument("--execute", action="store_true", help="carry actions out")
    s.add_argument("--unattended-merges", action="store_true",
                   help="let a merge go ahead without the owner when the review's trailer and the ledger's policy "
                        "block cover it; by default every merge pauses for the owner")
    s.add_argument("--require-checks", action="store_true",
                   help="do not merge a head on which no checks have reported (by default no checks counts as "
                        "nothing to wait for)")
    s.add_argument("--reviewer-cmd", help="shell command that reviews $CONDUCTOR_PR and prints the review")
    s.add_argument("--fixer-cmd", help="shell command that fixes $CONDUCTOR_PR and prints a hand-back")
    s.add_argument("--wait-seconds", type=float, default=60, help="how long a wait lasts")
    s.add_argument("--worker-timeout", type=float, default=3600, help="seconds a worker command may run")
    s.add_argument("--max-steps", type=int, default=40, help="decisions before the run stops itself")
    s.add_argument("--thread")
    s.add_argument("--state-dir")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("board", help="a read-only status page of every saved run")
    s.add_argument("--out", metavar="FILE", help="write the page here instead of printing it")
    s.add_argument("--serve", action="store_true", help="serve the page, rebuilt on every request")
    s.add_argument("--port", type=int, help="port for --serve (or $PORT); there is no default")
    s.add_argument("--host", default="127.0.0.1", help="address for --serve")
    s.add_argument("--state-dir")
    s.set_defaults(fn=cmd_board)

    s = sub.add_parser("mcp", help="serve the conductor's runs to an agent over MCP (stdio)")
    s.add_argument("--allow-answers", action="store_true",
                   help="also offer the tool that answers an owner question; off by default, because an agent "
                        "holding it can approve a merge")
    s.add_argument("--state-dir")
    s.set_defaults(fn=cmd_mcp)

    sub.add_parser("graph", help="print the graph as Mermaid").set_defaults(fn=cmd_graph)
    s = sub.add_parser("scenarios", help="list the scenarios")
    s.add_argument("--json", action="store_true", help=json_help)
    s.set_defaults(fn=cmd_scenarios)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (RuntimeError, ValueError, OSError) as e:  # a model backend, a worker, `gh` or a file failing: no traceback
        print(f"error: {e}", file=sys.stderr)
        if getattr(a, "thread", None):
            print(f"the run is saved; continue it with: conductor resume {a.thread}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # Ctrl-C: a worker that was out has been stopped (see `run_worker`)
        print("\ninterrupted", file=sys.stderr)
        if getattr(a, "thread", None):
            print(f"the run is saved; continue it with: conductor resume {a.thread}", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
