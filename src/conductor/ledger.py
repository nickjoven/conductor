"""Read the pipeline's own records: the ledger and the review files.

Both are prose written for people, so every reading here can be wrong. The
rule is that a reading may remove a safeguard in exactly one case, and
everything else can only add one:

- a verdict is taken from the first line or not at all,
- a merge method is *required* only when the verdict paragraph states it in
  one plain form (`on condition of a squash merge`) with nothing negated.
  That is the one reading that lets a merge depart from the repo convention
  without the owner,
- anything else an approval says about how it merges, or on what condition,
  is not interpreted. It is kept as a reason to ask the owner: an unread
  remainder of the conditions, a mention of a merge method in the body, a
  line that reads like a condition, a blocking section that is not plainly
  empty,
- a policy-looking line in the ledger that cannot be read is kept as
  `unread`, and while any exist no merge runs without the owner.

What stays out of reach is a requirement that uses none of the words this
looks for. Only the model, reading the review, can catch that.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import Policy, pr_key

VERDICT_RE = re.compile(r"^[\s*#_]*Agent review \(round (\d+)\):\s*(APPROVE|REQUEST[_ ]CHANGES)\b")
TAIL_OK_RE = re.compile(r"(?i)^(?:$|[,(]|(?:on condition|conditional|provided|with)\b)")
HEAD_RE = re.compile(r"Head(?: SHA)? reviewed:\s*`?([0-9a-f]{7,40})(?![0-9a-f])", re.I)
ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+(.*\S)")
PR_REF_RE = re.compile(r"([A-Za-z][\w.-]*)\s*#(\d+)")

METHOD_RE = re.compile(r"(?i)\b(squash\w*|rebas\w*|merge[- ]commits?)")
MERGE_TALK_RE = re.compile(r"(?i)\bmerge (?:method|strategy|type)\b|\bfast[- ]forward|\bff[- ]only\b"
                           r"|\bhow (?:this|it) (?:merges|lands|is merged)\b")
NEGATION_RE = re.compile(r"(?i)\b(?:not|never|no|without|cannot|avoid\w*|instead of|rather than|neither|nor"
                         r"|except|but|unless|other than|ruled out)\b|n['’]t\b")
# The one plain form that binds an approval to a method. A bare "rebase" is
# not accepted: it usually means the act of rebasing the branch.
FRAME_RE = re.compile(r"""(?ix)^(?:only\s+)?
    (?: on\s+(?:the\s+)?condition\s+(?:of|that\s+(?:it|this)\s+(?:is|be))
      | conditional\s+on | provided\s+(?:that\s+)?(?:it|this)\s+is | with )\s+
    (?:an?\s+|the\s+)?["“']?(?:create\s+a\s+)?
    (squash(?:[- ]merged?)?|rebase[- ]merged?|merge[- ]commit)["”']?(?:\s+only)?(?![\w-])""")
# Body lines that read like a condition on the approval or the merge.
CONDITION_RE = re.compile(
    r"(?i)\bapprov\w*.*\b(?:condition\w*|provided|only|unless|until|before|sign\w*[- ]?off|must|not|except|assum\w*|depend\w*)\b"
    r"|\b(?:condition\w*|provided|only|unless|until|before|must|except)\b.*\bapprov\w*"
    r"|\bbefore (?:this|it) (?:merges|is merged|lands|goes in)\b|\bsign\w*[- ]?off\b"
    r"|\b(?:do not|don['’]t|must not|never) (?:be )?merge|\b(?:not|never|cannot) approv\w*")
KNOWN_SECTIONS = (("NON", "NON-BLOCKING"), ("BLOCKING", "BLOCKING"), ("OWNER", "OWNER DECISIONS"), ("RAN", "RAN"))


def _method(word: str) -> str:
    w = word.lower()
    return "squash" if w.startswith("squash") else "rebase" if w.startswith("rebas") else "merge"


def read_conditions(conditions: str) -> tuple[str | None, str]:
    """(required method, the part of the conditions left unread).

    The method is required only if the conditions open with the plain form,
    name no other method and negate nothing. Whatever follows the plain form
    is returned unread, and so is everything when the form does not match.
    """
    if not conditions:
        return None, ""
    m = FRAME_RE.match(conditions)
    named = {_method(w) for w in METHOD_RE.findall(conditions)}
    if m and not NEGATION_RE.search(conditions) and named == {_method(m.group(1))}:
        return _method(m.group(1)), conditions[m.end():].strip(" ,.;:")
    return None, conditions


def method_doubt(lines: list[str], required: str | None) -> str:
    """Why the body leaves the merge method in doubt, or "".

    Nothing here is interpreted. Any talk of a merge method is doubt, unless
    the verdict already requires that same method and no line that names it
    carries a negation or an exception.
    """
    named: set[str] = set()
    hedged = talk = False
    for ln in lines:
        here = {_method(w) for w in METHOD_RE.findall(ln)}
        talk = talk or bool(MERGE_TALK_RE.search(ln))
        if here:
            named |= here
            hedged = hedged or bool(NEGATION_RE.search(ln))
    if not named and not talk:
        return ""
    if required and named <= {required} and not hedged:
        return ""
    what = ", ".join(sorted(named)) or "how it merges"
    return f"the review body talks about {what}" + (", with a negation or an exception" if hedged else "")


def parse_review(text: str, *, reviewer: str = "", round_hint: int = 0) -> dict[str, Any]:
    """Turn a review document into the record the guards check.

    Structured: the verdict (first line only), the head SHA, a merge method
    the verdict paragraph requires, and the reasons to ask the owner. The
    rest stays prose for the model.
    """
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    m = VERDICT_RE.search(first)
    record: dict[str, Any] = {
        "round": round_hint, "reviewer": reviewer, "verdict": "UNPARSED", "head": "",
        "conditions": "", "conditions_extra": "", "required_method": None, "method_doubt": "",
        "body_conditions": [], "blocking": [], "owner_decisions": [], "text": text,
    }
    if not m:
        return record
    verdict = m.group(2).replace(" ", "_")
    para = [first[m.end():]]
    rest = 1
    while rest < len(lines) and lines[rest].strip():  # the verdict paragraph may wrap
        para.append(lines[rest])
        rest += 1
    tail = " ".join(para).replace("*", "").strip()
    cut = HEAD_RE.search(tail)  # a head line that sits in the verdict paragraph is not a condition
    stated = (tail[:cut.start()] if cut else tail).strip()
    if verdict == "APPROVE" and (re.search(r"REQUEST[_ ]CHANGES", first) or not TAIL_OK_RE.match(stated)):
        return record  # "APPROVE / REQUEST_CHANGES", "APPROVE NOT GIVEN": not a verdict
    heads = {h.lower() for h in HEAD_RE.findall(text)}
    sections = _sections(lines[1:])
    record.update(
        round=int(m.group(1)) or round_hint,
        verdict=verdict,
        head=heads.pop() if len(heads) == 1 else "",  # two different heads is no head
        blocking=_open_items(sections.get("BLOCKING", [])),
        owner_decisions=_items(sections.get("OWNER DECISIONS", [])),
    )
    if verdict != "APPROVE":
        return record
    conditions = stated.strip(" ,.;:()")
    required, extra = read_conditions(conditions)
    body = [ln for name, sec in sections.items() if name != "RAN" for ln in sec if ln != AGAIN]
    record.update(
        conditions=conditions, conditions_extra=extra, required_method=required,
        method_doubt=method_doubt(body, required),
        body_conditions=[" ".join(ln.replace("*", "").split())[:200] for ln in body if CONDITION_RE.search(ln)][:5],
    )
    return record


def _section_name(ln: str) -> str | None:
    """The section a heading line opens, or None if the line is not one.

    `##` headings always open a section. The four known names are recognised
    at any heading level and as a bold line. Deeper headings under a section
    are its content, because reviewers number blocking items with `###`.
    """
    s = ln.strip()
    hashed = re.match(r"^(#{1,6})\s*(.+)$", s)
    bold = re.match(r"^\*\*(.+?)\*\*:?$", s)
    if not hashed and not bold:
        return None
    name = re.sub(r"[*_:]", "", hashed.group(2) if hashed else bold.group(1)).strip().upper()
    for prefix, known in KNOWN_SECTIONS:
        if name.startswith(prefix):
            return known
    return name if hashed and len(hashed.group(1)) == 2 else None


AGAIN = "\x00"  # marks where a section's heading appeared, so a repeated heading starts a new part


def _sections(lines: list[str]) -> dict[str, list[str]]:
    """Lines by section. Text before the first heading is under "". A heading
    that repeats adds to its section."""
    out: dict[str, list[str]] = {"": []}
    name = ""
    for ln in lines:
        opened = _section_name(ln)
        if opened is not None:
            name = opened
            out.setdefault(name, []).append(AGAIN)
        else:
            out[name].append(ln)
    return out


def _items(lines: list[str]) -> list[str]:
    items = []
    for ln in lines:
        m = ITEM_RE.match(ln)
        if m and not ln.startswith("    "):  # four spaces in: a continuation, not an item
            items.append(m.group(1).replace("**", "")[:200])
    return items


def _open_items(lines: list[str]) -> list[str]:
    """What a blocking section still holds open.

    Empty only when the section is empty or its first sentence is the single
    word "None": reviewers write "None." and then list what they re-tested.
    Anything else in the section counts, list item or not.
    """
    found: list[str] = []
    part: list[str] = []
    for ln in [*lines, AGAIN]:
        if ln != AGAIN:
            part.append(ln)
            continue
        body = [x for x in part if x.strip()]
        first = re.sub(r"[*_`]", "", body[0]).strip() if body else ""
        if body and re.split(r"[.!]", first, maxsplit=1)[0].strip().lower() != "none":
            found += _items(part) or [first[:200]]
        part = []
    return found


POLICY_LINE_RE = re.compile(r"(?i)^[\s*_#>-]*(?:merge\s+)?(order\w*|convention\w*|method\w*)\b[^:|]{0,40}:")
NOTHING = ("", "none", "n/a", "nothing")


def _policy_line(ln: str, name: str) -> str | None:
    """The text after `name:` when the line is exactly that policy line, else None."""
    m = re.match(rf"^[\s*_#>-]*{name}s?[*_]*\s*:[*_]*(.*)$", ln, re.I)
    return m.group(1).strip() if m else None


def _conventions(rest: str, policy: Policy) -> None:
    clauses = [c.strip(" .") for c in rest.split(";") if c.strip(" .")]
    if not clauses:
        policy.unread.append("merge conventions: (nothing on the line)")
    for clause in clauses:
        m = re.match(r"^([A-Za-z][\w.-]*(?:(?:\s*,\s*|\s+and\s+)[A-Za-z][\w.-]*)*)\s*[:=]?\s+"
                     r"(squash|rebase|merge commit|merge)$", clause, re.I)
        repos = re.split(r"\s*,\s*|\s+and\s+", m.group(1)) if m else []
        if not m or NEGATION_RE.search(clause) or any(METHOD_RE.match(r) or r.lower() == "merge" for r in repos):
            policy.unread.append(f"merge convention: {clause}")
            continue
        for repo in repos:
            policy.merge_conventions[repo] = _method(m.group(2)) if m.group(2).lower() != "merge" else "merge"


def _order(rest: str, policy: Policy) -> None:
    if rest.strip(" .").lower() in NOTHING[1:]:
        return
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
    """Policy and state rows from a pipeline ledger.

    A line that starts like a policy line (order, convention, method) but is
    not one of the two forms read here goes to `unread` whole.
    """
    policy = Policy()
    for ln in text.splitlines():
        if ln.lstrip().startswith("|"):
            continue
        conv, order = _policy_line(ln, "merge convention"), _policy_line(ln, "order constraint")
        if conv is not None:
            _conventions(conv, policy)
        elif order is not None:
            _order(order, policy)
        elif POLICY_LINE_RE.match(ln):
            policy.unread.append(" ".join(ln.split())[:160])
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln.startswith("|") or set(ln) <= set("|-: "):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        m = PR_REF_RE.fullmatch(re.sub(r"[*_`]", "", cells[0])) if cells else None
        if not m or len(cells) < 3:
            continue
        state = cells[2]
        low = re.sub(r"[*_`]", "", state).strip().lower()
        how = re.match(r"^merged\b[^()]*\(\s*(squash|rebase|merge commit)\b", low)
        named = {_method(w) for w in METHOD_RE.findall(low)}
        undone = "revert" in low
        rows.append({
            "key": pr_key(m.group(1), int(m.group(2))),
            "repo": m.group(1),
            "number": int(m.group(2)),
            "branch": cells[1],
            "state_text": state,
            "state": ("merged" if low.startswith("merged") and not undone
                      else "closed" if low.startswith("closed") else "open"),
            # The method is recorded only when the cell names exactly one.
            "merged_method": _method(how.group(1)) if how and len(named) == 1 and not undone else None,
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
