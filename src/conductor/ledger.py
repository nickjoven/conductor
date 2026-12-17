"""Read the pipeline's own records: the ledger and the review files.

Both are prose written for people, so every reading here can be wrong. The
rule is that a wrong reading may only ever make the conductor more careful:

- a verdict is taken from the first line or not at all,
- a merge method is *required* only when the verdict line states it in a
  plain form with nothing negated, which is the one reading that lets a
  merge depart from the repo convention without the owner,
- every other mention of a method becomes a *hint* (ask the owner) or a
  *forbidden* method (block it), never a permission,
- a policy line in the ledger that cannot be read is kept as `unread`, and
  while any exist no merge runs without the owner.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import Policy, pr_key

VERDICT_RE = re.compile(r"^[\s*#_]*Agent review \(round (\d+)\):\s*(APPROVE|REQUEST[_ ]CHANGES)\b")
HEAD_RE = re.compile(r"Head(?: SHA)? reviewed:\s*`?([0-9a-f]{7,40})(?![0-9a-f])", re.I)
ITEM_RE = re.compile(r"^\s*(?:\d+\.|[-*])\s+(.*\S)")
PR_REF_RE = re.compile(r"([A-Za-z][\w.-]*)\s*#(\d+)")

METHOD_RE = re.compile(r"(?i)\b(squash\w*|rebas\w*|merge[- ]commits?)")
NEGATION_RE = re.compile(r"(?i)\b(?:not|never|no|without|cannot|avoid\w*|instead of|rather than|neither|nor)\b|n['’]t\b")
CLAUSE_RE = re.compile(r"[.;!?](?:\s|$)|\bbut\b")
# The plain forms a verdict line uses to bind the approval to a method.
FRAME_RE = re.compile(r"""(?ix)^(?:but\s+)?(?:only\s+)?
    (?: on\s+(?:the\s+)?condition\s+(?:of|that\s+(?:it|this)\s+(?:is|be))
      | conditional\s+on | provided\s+(?:that\s+)?(?:it|this)\s+is | requires? | must\s+be
      | merge\s+(?:with|by|via|using) | via | by | with )\s+
    (?:an?\s+|the\s+)?["“']?(?:create\s+a\s+)?
    (squash|rebase|merge[- ]commit)["”']?(?:[- ]?merged?)?(?:\s+only)?(?![\w-])""")
# Body lines that talk about how the PR must merge.
REQUIREMENT_RE = re.compile(
    r"(?i)\bmerge (?:with|by|via|using|method)\b|\b(?:is|are) required\b|\bmust (?:not )?be\b"
    r"|\bapproval (?:is for|covers)\b|\bapproves?\b|\bcondition on the approval\b|\bdo(?:es)? not (?:merge|cover)\b")


def _method(word: str) -> str:
    w = word.lower()
    return "squash" if w.startswith("squash") else "rebase" if w.startswith("rebas") else "merge"


def method_claims(text: str) -> tuple[set[str], set[str]]:
    """Merge methods a piece of prose mentions: (affirmed, negated).

    A mention is negated when a negation comes before it in the same clause.
    Everything else counts as affirmed, including mentions that only describe
    the branch. Callers treat affirmed mentions as hints, not permissions.
    """
    affirmed: set[str] = set()
    negated: set[str] = set()
    for clause in CLAUSE_RE.split(text):
        cue = NEGATION_RE.search(clause)
        for m in METHOD_RE.finditer(clause):
            (negated if cue and cue.start() < m.start() else affirmed).add(_method(m.group(1)))
    return affirmed, negated


def read_conditions(conditions: str) -> tuple[str | None, str]:
    """(required method, the part of the conditions left unread).

    The method is required only if the conditions open with one of the plain
    forms, name no other method and negate nothing.
    """
    if not conditions:
        return None, ""
    affirmed, _ = method_claims(conditions)
    m = FRAME_RE.match(conditions)
    if m and not NEGATION_RE.search(conditions) and affirmed == {_method(m.group(1))}:
        return _method(m.group(1)), conditions[m.end():].strip(" ,.;:")
    return None, conditions


def parse_review(text: str, *, reviewer: str = "", round_hint: int = 0) -> dict[str, Any]:
    """Turn a review document into the record the guards check.

    Structured: the verdict (first line only), the head SHA, and what the
    approval says about the merge method. The rest stays prose for the model.
    """
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    m = VERDICT_RE.search(first)
    both = "APPROVE" in first and re.search(r"REQUEST[_ ]CHANGES", first)
    record: dict[str, Any] = {
        "round": round_hint, "reviewer": reviewer, "verdict": "UNPARSED", "head": "",
        "conditions": "", "conditions_extra": "", "required_method": None, "forbidden_methods": [],
        "hinted_methods": [], "blocking": [], "owner_decisions": [], "text": text,
    }
    if not m or both:
        return record
    verdict = m.group(2).replace(" ", "_")
    heads = {h.lower() for h in HEAD_RE.findall(text)}
    sections = _sections(lines)
    record.update(
        round=int(m.group(1)) or round_hint,
        verdict=verdict,
        head=heads.pop() if len(heads) == 1 else "",  # two different heads is no head
        blocking=_open_items(sections.get("BLOCKING", [])),
        owner_decisions=_items(sections.get("OWNER DECISIONS", [])),
    )
    if verdict != "APPROVE":
        return record
    conditions = first[m.end():].replace("*", "").strip(" ,.;:()")
    required, extra = read_conditions(conditions)
    hinted, forbidden = method_claims(conditions) if not required else (set(), set())
    for ln in lines[1:]:
        if REQUIREMENT_RE.search(ln):
            aff, neg = method_claims(ln)
            hinted |= aff
            forbidden |= neg
    if required in forbidden:  # the review contradicts itself: nothing is required, the owner decides
        hinted.add(required)
        required = None
    record.update(conditions=conditions, conditions_extra=extra, required_method=required,
                  forbidden_methods=sorted(forbidden), hinted_methods=sorted(hinted - forbidden))
    return record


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


def _open_items(lines: list[str]) -> list[str]:
    """Blocking items still open. A section that opens with "None" has none:
    reviewers list what they re-tested under it."""
    body = [ln for ln in lines if ln.strip()]
    if body and re.match(r"^[\s*_]*none\b", body[0], re.I):
        return []
    return _items(lines)


def _policy_line(ln: str, name: str) -> str | None:
    """The text after `name:` when the line is that policy line, else None."""
    m = re.match(rf"^[\s*_#>-]*{name}s?[*_]*\s*:[*_]*(.*)$", ln, re.I)
    return m.group(1).strip() if m else None


def _conventions(rest: str, policy: Policy) -> None:
    clauses = [c.strip(" .") for c in rest.split(";") if c.strip(" .")]
    if not clauses:
        policy.unread.append(f"merge conventions: {rest or '(nothing on the line)'}")
    for clause in clauses:
        m = re.match(r"^([A-Za-z][\w.-]*(?:\s*(?:,|and)\s*[A-Za-z][\w.-]*)*)\s*[:=]?\s+"
                     r"(squash|rebase|merge commit|merge)$", clause, re.I)
        if not m:
            policy.unread.append(f"merge convention: {clause}")
            continue
        method = _method(m.group(2)) if m.group(2).lower() != "merge" else "merge"
        for repo in re.split(r"\s*(?:,|\band\b)\s*", m.group(1)):
            if repo:
                policy.merge_conventions[repo] = method


def _order(rest: str, policy: Policy) -> None:
    refs = list(PR_REF_RE.finditer(rest))
    names_ok = all(r.group(1).lower() not in ("pr", "prs", "pull", "issue") for r in refs)
    between = [rest[a.end():b.start()].strip().lower() for a, b in zip(refs, refs[1:])]
    edges = rest[:refs[0].start()].strip() + rest[refs[-1].end():].strip(" .") if refs else "x"
    chain = [pr_key(r.group(1), int(r.group(2))) for r in refs]
    forward = {",", "then", ", then", "and then", ", and then", "->", "→", "before"}
    if len(refs) > 1 and names_ok and not edges and all(b in forward for b in between):
        policy.order.append(chain)
    elif len(refs) == 2 and names_ok and not edges and between[0] in ("after", "only after"):
        policy.order.append(chain[::-1])
    else:
        policy.unread.append(f"order constraint: {rest}")


def parse_ledger(text: str) -> tuple[Policy, list[dict[str, Any]]]:
    """Policy and state rows from a pipeline ledger."""
    policy = Policy()
    for ln in text.splitlines():
        if ln.lstrip().startswith("|"):
            continue
        conv, order = _policy_line(ln, "merge convention"), _policy_line(ln, "order constraint")
        if conv is not None:
            _conventions(conv, policy)
        elif order is not None:
            _order(order, policy)
    rows = []
    for ln in text.splitlines():
        if not ln.startswith("|") or set(ln) <= set("|- "):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        m = PR_REF_RE.fullmatch(cells[0]) if cells else None
        if not m or len(cells) < 3:
            continue
        state = cells[2]
        low = state.lower()
        how = re.match(r"^merged\b[^()]*\(\s*(squash|rebase|merge commit)\b", low)
        rows.append({
            "key": pr_key(m.group(1), int(m.group(2))),
            "repo": m.group(1),
            "number": int(m.group(2)),
            "branch": cells[1],
            "state_text": state,
            "state": "merged" if low.startswith("merged") else "closed" if low.startswith("closed") else "open",
            "merged_method": _method(how.group(1)) if how else None,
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
