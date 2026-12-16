"""Read the pipeline's own records: the ledger and the review files.

The ledger is prose written for people, so parsing is tolerant: anything it
cannot read is skipped, never guessed. Review files follow the reviewer
brief: a first line carrying the verdict, a head SHA, then `##` sections.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import Policy, pr_key

VERDICT_RE = re.compile(r"Agent review \(round (\d+)\):\s*(APPROVE|REQUEST_CHANGES)")
HEAD_RE = re.compile(r"Head(?: SHA)? reviewed:\s*`?([0-9a-f]{7,40})`?", re.I)
ITEM_RE = re.compile(r"^\s*(?:\d+\.|[-*])\s+(.*\S)")
PR_REF_RE = re.compile(r"([A-Za-z][\w.-]*)\s*#(\d+)")
METHOD_WORDS = (
    (re.compile(r"squash", re.I), "squash"),
    (re.compile(r"rebase", re.I), "rebase"),
    (re.compile(r"merge commit", re.I), "merge"),
)


NEGATED_RE = re.compile(r"(?i)\b(?:not|never|no)\s+(?:an?\s+)?(?:squash|rebase|merge commit)[\w-]*")
REQUIREMENT_RE = re.compile(r"(?i)\bmerge (?:with|method|by)\b|\bmust be (?:squash|rebase)|\bapproval is for\b")


def method_in(text: str) -> str | None:
    """The merge method a piece of prose names, if it names exactly one."""
    text = NEGATED_RE.sub("", text)
    found = {name for rx, name in METHOD_WORDS if rx.search(text)}
    return found.pop() if len(found) == 1 else None


def required_method(conditions: str, body: str) -> str | None:
    """A merge method the approval binds itself to.

    The verdict line's conditions win. Otherwise body lines that state a
    merge requirement are read, and they count only if they all agree. This
    is a heuristic over prose: a miss here is caught later, because a merge
    that departs from the repo convention without a parsed requirement goes
    to the owner.
    """
    if method_in(conditions):
        return method_in(conditions)
    found = set()
    for ln in body.splitlines():
        if REQUIREMENT_RE.search(ln):
            m = method_in(re.split(r"(?<=[a-z\"*)])\.\s", ln, maxsplit=1)[0])
            if m:
                found.add(m)
    return found.pop() if len(found) == 1 else None


def parse_review(text: str, *, reviewer: str = "", round_hint: int = 0) -> dict[str, Any]:
    """Turn a review document into the record the guards check.

    Only the verdict line, the head SHA and a merge method named in the
    approval's conditions are treated as structured. The rest stays prose
    for the model to read.
    """
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    m = VERDICT_RE.search(first) or VERDICT_RE.search(text)
    if not m:
        return {
            "round": round_hint, "reviewer": reviewer, "verdict": "UNPARSED", "head": "",
            "conditions": "", "required_method": None, "blocking": [], "owner_decisions": [],
            "text": text,
        }
    verdict = m.group(2)
    line = first if VERDICT_RE.search(first) else text[m.start():].splitlines()[0]
    tail = line[VERDICT_RE.search(line).end():]
    conditions = tail.replace("*", "").strip(" ,.;:()")
    head = HEAD_RE.search(text)
    sections = _sections(lines)
    return {
        "round": int(m.group(1)) or round_hint,
        "reviewer": reviewer,
        "verdict": verdict,
        "head": head.group(1) if head else "",
        "conditions": conditions if verdict == "APPROVE" else "",
        "required_method": required_method(conditions, text) if verdict == "APPROVE" else None,
        "blocking": _items(sections.get("BLOCKING", [])),
        "owner_decisions": _items(sections.get("OWNER DECISIONS", [])),
        "text": text,
    }


def _sections(lines: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    name = None
    for ln in lines:
        if ln.startswith("## "):
            name = ln[3:].strip().upper()
            out[name] = []
        elif name is not None:
            out[name].append(ln)
    return out


def _items(lines: list[str]) -> list[str]:
    items = []
    for ln in lines:
        m = ITEM_RE.match(ln)
        if m and not ln.startswith("   "):
            items.append(m.group(1).replace("**", "")[:200])
    return items


def parse_ledger(text: str) -> tuple[Policy, list[dict[str, Any]]]:
    """Policy and state rows from a pipeline ledger."""
    policy = Policy()
    for ln in text.splitlines():
        low = ln.lower()
        if low.startswith("merge conventions:"):
            for clause in ln.split(":", 1)[1].split(";"):
                method = method_in(clause) or ("merge" if re.search(r"\bmerge\b", clause) else None)
                if not method:
                    continue
                names = re.sub(r"(?i)squash|rebase|merge commit|merge", "", clause)
                for repo in re.findall(r"[A-Za-z][\w.-]*", names):
                    policy.merge_conventions[repo] = method
        elif low.startswith("order constraint:"):
            chain = [pr_key(r, int(n)) for r, n in PR_REF_RE.findall(ln)]
            if len(chain) > 1:
                policy.order.append(chain)
    rows = []
    for ln in text.splitlines():
        if not ln.startswith("|") or set(ln) <= set("|- "):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        m = PR_REF_RE.fullmatch(cells[0]) if cells else None
        if not m or len(cells) < 3:
            continue
        state = cells[2]
        rows.append({
            "key": pr_key(m.group(1), int(m.group(2))),
            "repo": m.group(1),
            "number": int(m.group(2)),
            "branch": cells[1],
            "state_text": state,
            "state": "merged" if state.startswith("merged") else "closed" if state.startswith("closed") else "open",
            "merged_method": method_in(state) if state.startswith("merged") else None,
            "notes": cells[4] if len(cells) > 4 else "",
        })
    return policy, rows


REVIEW_FILE_RE = re.compile(r"^(?P<repo>.+)-(?P<num>\d+)-r(?P<round>\d+)\.md$")


def load_reviews(directory: Path) -> list[dict[str, Any]]:
    """Every `<repo>-<n>-r<round>.md` under a reviews directory, parsed."""
    out = []
    for path in sorted(directory.glob("*-r*.md")):
        m = REVIEW_FILE_RE.match(path.name)
        if not m:
            continue
        rec = parse_review(path.read_text(), reviewer=f"file:{path.name}", round_hint=int(m["round"]))
        rec["key"] = pr_key(m["repo"], int(m["num"]))
        rec["repo"] = m["repo"]
        rec["number"] = int(m["num"])
        rec["path"] = str(path)
        out.append(rec)
    return out
