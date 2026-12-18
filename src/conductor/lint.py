"""Say what code will make of a review or a ledger, and why.

The parsers in `ledger.py` are strict and say only "unreadable". That is the
right behaviour at merge time and no help to whoever wrote the document, so
this module explains. Two rules keep it honest:

- The finding (`level`) always comes from the real parser and the real
  guards, run on the document. Nothing here decides anything.
- The explanations (`problems`) are a second, looser reading that looks for
  the usual causes. If the parser refuses a document and no cause is found,
  the lint says so instead of guessing.

Levels, worst first:

    unreadable  code cannot read it; nothing merges on it
    blocked     it reads, but no merge can rest on it (an approval naming no head)
    pause       it reads, and a merge resting on it stops for the owner
    ok          it reads the way it was meant
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import guards
from .ledger import (BAD_BLOCK, BARE_KEY_RE, BLOCK_CLOSE, HEAD_RE, MAX_LINE, NO_BLOCK, OPENER_RE, POLICY_OPEN, REPO,
                     REVIEW_FILE_RE, TRAILER_KEYS, TRAILER_OPEN, VERDICT_RE, _first_line, _lines, _one_head,
                     _open_block, load_reviews, parse_ledger, parse_review, read_policy_block, read_trailer)
from .models import METHODS, Policy, new_pr, pr_key, same_sha

LEVELS = ("ok", "pause", "blocked", "unreadable")
FULL_SHA = 40
TRAILER_FORM = ("<!-- conductor\nverdict: APPROVE | REQUEST_CHANGES\nhead: <the commit id reviewed>\n"
                "merge-method: any | squash | merge | rebase\nconditions: none | <one line>\n"
                "blocking: <how many blocking items>\n-->")


def make_trailer(verdict: str, head: str, method: str = "any", conditions: str = "none", blocking: int = 0) -> str:
    """A trailer in the one form the parser takes. Raises ValueError on a
    value the parser would refuse."""
    conditions = " ".join((conditions or "none").split()) or "none"
    if conditions.strip(" .").lower() in ("none", "n/a", "na", "no", "nothing", ""):
        conditions = "none"  # the parser takes only the bare word as "no conditions"
    text = (f"{TRAILER_OPEN}\nverdict: {verdict}\nhead: {head}\nmerge-method: {method}\n"
            f"conditions: {conditions}\nblocking: {blocking}\n{BLOCK_CLOSE}\n")
    state, fields = read_trailer("review\n\n" + text)
    if state != "ok":
        raise ValueError("these values do not make a valid trailer: " + "; ".join(
            _trailer_problems(_lines("review\n\n" + text)) or ["check verdict, head, merge-method and blocking"]))
    if verdict == "APPROVE" and fields["blocking"]:
        raise ValueError("an APPROVE cannot count blocking items")
    return text


def append_trailer(review: str, trailer: str, *, name: str = "") -> str:
    """The review with the trailer at its end. Raises ValueError if the
    result would not read as intended, with the reasons. `name` is the
    review's file name, whose round the text must agree with. The review's
    own line ends are kept."""
    if read_trailer(review)[0] != "absent":
        raise ValueError("the review already carries a trailer, or something shaped like one; fix that first")
    eol = "\r\n" if "\r\n" in review else "\n"
    text = review.rstrip() + eol * 2 + trailer.replace("\n", eol)
    found = lint_review(text, name=name)
    if found["level"] == "unreadable" or not found["trailer"]:
        raise ValueError("with this trailer the review would not be read: " + "; ".join(found["problems"]))
    return text


# --- reviews ----------------------------------------------------------------

def lint_review(text: str, *, name: str = "") -> dict[str, Any]:
    """What code makes of one review document."""
    m = REVIEW_FILE_RE.match(Path(name).name) if name else None
    rec = parse_review(text, round_hint=int(m["round"]) if m else 0)
    problems: list[str] = []
    if m and rec["round"] != int(m["round"]):
        problems.append(f"the first line says round {rec['round']} and the file name says round {int(m['round'])}; "
                        "a review whose text and file disagree about the round is not trusted")
        rec.update(verdict="UNPARSED", head="", trailer=False, required_method=None, conditions="")
    out: dict[str, Any] = {"kind": "review", "name": name, "verdict": rec["verdict"], "round": rec["round"],
                           "head": rec["head"], "trailer": rec["trailer"], "requires": rec["required_method"] or "",
                           "conditions": rec["conditions"], "problems": problems, "notes": []}
    if rec["verdict"] == "UNPARSED":
        problems += _review_problems(text)
        if not problems:
            problems.append("code refuses this review and the lint cannot tell why; compare it with the form "
                            "in the README")
        out.update(level="unreadable", effect="Code cannot read this review. Nothing merges on it, and no second "
                                              "reviewer is sent to the same commits: it goes to the owner.")
        return out
    if rec["verdict"] == "REQUEST_CHANGES":
        out.update(level="ok", effect=f"Requests changes ({len(rec['blocking'])} blocking item(s) listed). "
                                      "A fixer is sent.")
        if not rec["trailer"]:
            out["notes"].append("no trailer; a request for changes is read without one")
        return out
    # An approval. Ask the real guards what a merge resting on it would meet, with everything else in order:
    # the PR open at the reviewed head, checks passing, a convention recorded, a readable policy. The PR's
    # head is a full commit id, as on a forge, so a review that names its head by a prefix is seen as one.
    repo, key = "repo", pr_key("repo", 1)
    full = rec["head"] + "0" * (FULL_SHA - len(rec["head"])) if rec["head"] else ""
    pr = {**new_pr(key, {"repo": repo, "number": 1, "head": full, "ci": "passing"}), "reviews": [rec]}
    policy = Policy(merge_conventions={repo: "squash"})
    method = rec["required_method"] or "squash"
    args = {"pr": key, "method": method, "conditions_addressed": "(addressed)"}
    blocked = guards.check("merge_pr", args, {key: pr}, policy)
    if blocked:
        out.update(level="blocked", effect="No merge can rest on this approval: " + " ".join(blocked))
        return out
    owner = guards.ask_owner("merge_pr", args, {key: pr}, policy)
    how = f"by {rec['required_method']}" if rec["required_method"] else "by the repo's recorded convention"
    if owner:
        if len(rec["head"]) < FULL_SHA:  # say it in the review's own terms, not with the stand-in head
            owner = re.sub(r"the review names the commit it judged by a short id \([0-9a-f]+\), which another commit "
                           r"could share; the head that would be merged is [0-9a-f]+",
                           f"the review names the commit it judged by a short id ({rec['head']}, {len(rec['head'])} "
                           f"of {FULL_SHA} digits), which another commit could share. Name the full commit id",
                           owner)
        out.update(level="pause", effect=f"Approves {rec['head'][:12]}. A merge resting on it pauses for the "
                                         f"owner: {owner}.")
        if not rec["trailer"]:
            out["notes"].append("to let a clean approval merge without the owner, end the review with:\n"
                                + TRAILER_FORM)
    else:
        out.update(level="ok", effect=f"Approves {rec['head'][:12]}. A merge {how} goes ahead without the owner, "
                                      "if the ledger's policy is readable and nothing else stands in the way.")
    return out


def _review_problems(text: str) -> list[str]:
    """The usual reasons a review cannot be read, in the parser's own order."""
    lines = _lines(text)
    first = lines[0]
    m = VERDICT_RE.search(first)
    if not m:
        return ["the first line does not state a verdict. It must read `Agent review (round N): APPROVE` or "
                f"`... REQUEST_CHANGES`, markup allowed around it. It reads: {first[:120]!r}"]
    out = []
    found = HEAD_RE.findall("\n".join(lines))
    if _one_head(found) is None:
        out.append("the head lines name more than one commit: " + ", ".join(sorted({h[:12] for h in found})))
    verdict = m.group(2).replace(" ", "_")
    if verdict == "APPROVE" and not _first_line(first, m)[0]:
        if len(first) >= MAX_LINE:
            out.append(f"the first line is {MAX_LINE} characters or longer, so it was cut and what follows the "
                       "verdict cannot be trusted")
        elif re.search(r"(?i)request[_ ]changes", first):
            out.append("the first line names both verdicts, like an unfilled template")
        else:
            tail = re.sub(r"[*`]", "", first[m.end():]).strip()
            out.append(f"words run straight on after APPROVE ({tail[:60]!r}), which could be turning it into "
                       "something else. End the line at the verdict, or set a condition off with a comma")
    state, fields = read_trailer(text)
    if state == "invalid":
        out += _trailer_problems(lines) or ["the trailer is not in the required form:\n" + TRAILER_FORM]
    elif state == "ok":
        head = _one_head(found)
        if fields["verdict"] != verdict:
            out.append(f"the first line says {verdict} and the trailer says {fields['verdict']}")
        if head and not same_sha(head, fields["head"]):
            out.append(f"the head line names {head[:12]} and the trailer names {fields['head'][:12]}")
        if verdict == "APPROVE" and fields["blocking"]:
            out.append(f"the trailer counts {fields['blocking']} blocking item(s) on an APPROVE")
    return out


def _block_problems(lines: list[str], opener: str, what: str, last: bool) -> tuple[list[str], list[str] | None]:
    """Why a block's frame is refused, and its inner lines if the frame is sound."""
    lines = [ln.rstrip() for ln in lines]
    opens = [i for i, ln in enumerate(lines) if ln == opener]
    near = [i for i, ln in enumerate(lines) if OPENER_RE.match(ln)]
    stray = [i for i in near if i not in opens]
    out = []
    if stray:
        out.append(f"line {stray[0] + 1} looks like the opening of a conductor block but is not exactly "
                   f"`{opener}` at the left margin: {lines[stray[0]][:80]!r}")
    if len(opens) > 1:
        out.append(f"the {what} opens {len(opens)} times (lines {', '.join(str(i + 1) for i in opens)}); "
                   "it may appear once, and a quoted example counts")
    if not opens:
        return out, None
    start = opens[0]
    closes = [i for i in range(start + 1, len(lines)) if lines[i] == BLOCK_CLOSE]
    if not closes:
        out.append(f"the {what} that opens on line {start + 1} is never closed by a line reading exactly `-->`")
        return out, None
    if _open_block(lines[:start]):
        out.append(f"the {what} sits inside a code fence, a <pre> or an HTML comment that was opened above it "
                   "and not closed")
    if last and closes[0] != len(lines) - 1:
        out.append(f"the {what} must be the last thing in the document; text follows its closing line "
                   f"(line {closes[0] + 1})")
    return out, lines[start + 1:closes[0]]


def _trailer_problems(lines: list[str]) -> list[str]:
    out, inner = _block_problems(lines, TRAILER_OPEN, "trailer", last=True)
    if inner is None:
        if not out and BARE_KEY_RE.search("\n".join(lines)):
            out.append("a `merge-method:` line appears with no trailer around it; the keys count only inside "
                       "the block:\n" + TRAILER_FORM)
        return out
    if BARE_KEY_RE.search("\n".join(lines[:len(lines) - len(inner) - 2])):
        out.append("a `merge-method:` line also appears above the trailer; the key may appear only inside it")
    seen: dict[str, str] = {}
    for ln in inner:
        m = re.fullmatch(r"([a-z-]+):[ \t]*(\S.*)", ln)
        if not m:
            out.append(f"this trailer line is not `key: value`: {ln[:80]!r}")
        elif m.group(1) not in TRAILER_KEYS:
            out.append(f"unknown trailer key `{m.group(1)}`; the keys are {', '.join(TRAILER_KEYS)}")
        elif m.group(1) in seen:
            out.append(f"the trailer gives `{m.group(1)}` twice")
        else:
            seen[m.group(1)] = m.group(2).strip()
    missing = [k for k in TRAILER_KEYS if k not in seen]
    if missing:
        out.append("the trailer is missing: " + ", ".join(missing))
    if "verdict" in seen and seen["verdict"] not in ("APPROVE", "REQUEST_CHANGES"):
        out.append(f"trailer verdict must be APPROVE or REQUEST_CHANGES, not {seen['verdict'][:40]!r}")
    if "head" in seen and not re.fullmatch(r"[0-9a-fA-F]{7,40}", seen["head"]):
        out.append(f"trailer head must be a commit id of 7 to 40 hex digits, not {seen['head'][:50]!r}")
    if "merge-method" in seen and seen["merge-method"] not in (*METHODS, "any"):
        out.append(f"trailer merge-method must be any, squash, merge or rebase, not {seen['merge-method'][:40]!r}")
    if "blocking" in seen and not re.fullmatch(r"[0-9]{1,4}", seen["blocking"]):
        out.append(f"trailer blocking must be a count, not {seen['blocking'][:40]!r}")
    return out


# --- the ledger -------------------------------------------------------------

def lint_ledger(text: str, *, name: str = "") -> dict[str, Any]:
    """What code makes of a ledger's merge policy."""
    lines = _lines(text)
    policy, rows = parse_ledger(text)
    state = read_policy_block(lines)[0]
    problems = [u for u in policy.unread if u not in (NO_BLOCK, BAD_BLOCK)]
    notes: list[str] = []
    if state == "invalid":
        problems = _policy_problems(lines) + problems or [BAD_BLOCK]
    out: dict[str, Any] = {"kind": "ledger", "name": name, "block": state, "rows": len(rows),
                           "conventions": dict(sorted(policy.merge_conventions.items())), "order": policy.order,
                           "problems": problems, "notes": notes}
    bare = sorted({r["repo"].lower() for r in rows if r["state"] == "open"} - set(policy.merge_conventions))
    if bare:
        notes.append("open pull requests in repos with no recorded convention (a merge there pauses for the owner "
                     "unless the review's trailer requires a method): " + ", ".join(bare))
    if state == "ok" and not policy.unread:
        out.update(level="ok", effect="The policy block is read and nothing contradicts it. A merge the block and "
                                      "the review's trailer both cover goes ahead without the owner.")
        return out
    if state == "absent":
        why = "it has no conductor-policy block"
        if not problems:
            notes.append("the older `Merge conventions:` and `Order constraint:` lines were read, and they amount "
                         "to this block. Check it against what you mean, then add it to the ledger:\n"
                         + suggest_block(policy))
    elif state == "invalid":
        why = "its conductor-policy block is malformed"
    else:
        why = "something in it contradicts or escapes the conductor-policy block"
    out.update(level="pause", effect=f"Code cannot vouch for this ledger's merge policy ({why}), so every merge "
                                     "pauses for the owner. What could be read is still enforced.")
    return out


def suggest_block(policy: Policy) -> str:
    rows = [f"convention: {repo} {method}" for repo, method in sorted(policy.merge_conventions.items())]
    rows += ["order: " + " ".join(chain) for chain in policy.order]
    return "\n".join([POLICY_OPEN, *rows, BLOCK_CLOSE])


def _policy_problems(lines: list[str]) -> list[str]:
    out, inner = _block_problems(lines, POLICY_OPEN, "policy block", last=False)
    seen: dict[str, str] = {}
    for ln in inner or []:
        conv = re.fullmatch(rf"convention:[ \t]+({REPO})[ \t]+(squash|merge|rebase)", ln)
        chain = re.fullmatch(rf"order:((?:[ \t]+{REPO}#[0-9]{{1,7}}){{2,}})", ln)
        if conv:
            repo = conv.group(1).lower()
            if seen.get(repo, conv.group(2)) != conv.group(2):
                out.append(f"`{repo}` is given two conventions: {seen[repo]} and {conv.group(2)}")
            seen[repo] = conv.group(2)
        elif chain:
            keys = [pr_key(k.split("#")[0], int(k.split("#")[1])) for k in chain.group(1).split()]
            if len(set(keys)) != len(keys):
                out.append(f"this order line names a pull request twice: {ln[:100]!r}")
        else:
            out.append(f"this policy line is neither `convention: <repo> <squash|merge|rebase>` nor "
                       f"`order: <repo>#<n> <repo>#<n> ...`: {ln[:100]!r}")
    return out


# --- files ------------------------------------------------------------------

def lint_path(path: Path, *, as_ledger: bool | None = None) -> list[dict[str, Any]]:
    """Lint a review file, a ledger file, or a pipeline directory holding
    `LEDGER.md` and `reviews/`. A single file is a ledger only if it is named
    `LEDGER` (any case, any extension). Anything else is read as a review,
    unless `as_ledger` says otherwise."""
    if path.is_dir():
        out = []
        if (path / "LEDGER.md").is_file():
            out.append(lint_ledger((path / "LEDGER.md").read_text(), name="LEDGER.md"))
        reviews = path / "reviews" if (path / "reviews").is_dir() else path
        for rv in load_reviews(reviews):
            out.append(lint_review(Path(rv["path"]).read_text(), name=Path(rv["path"]).name))
        return out
    text = path.read_text()
    if as_ledger is None:
        # By name only, and a file named like a review is a review whatever else its name or text contains:
        # reading a review as a ledger would report on a policy block and never look at the verdict.
        as_ledger = not REVIEW_FILE_RE.match(path.name) and path.stem.lower() == "ledger"
    return [lint_ledger(text, name=path.name) if as_ledger else lint_review(text, name=path.name)]


def worst(findings: list[dict[str, Any]]) -> str:
    return max((f["level"] for f in findings), key=LEVELS.index, default="ok")
