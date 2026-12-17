"""Read the pipeline's own records: review files and the ledger.

Reviews are prose written for people. Three independent reviews of this
project broke three attempts to make code understand that prose, so code no
longer tries. The contract is:

- Code reads structure only. From a review that is the verdict on the first
  line, the `Head reviewed:` line, and a machine-readable trailer the
  reviewer puts at the very end:

      <!-- conductor
      verdict: APPROVE
      head: 0f371cfafb36
      merge-method: any
      conditions: none
      blocking: 0
      -->

- A trailer that is malformed, or that disagrees with the first line or the
  head line, makes the whole review unreadable. Nothing merges on it.
- An approval with no trailer at all (every review written before this
  contract) still counts as an approval of its head, but code cannot tell
  which merge method it requires or whether it is conditional, so the merge
  pauses for the owner.
- The prose is for the model, which reads all of it. If the body says
  something the trailer does not, only the model can notice. That is the
  boundary, and the `method_implied` scenario sits on it.

The ledger is read the same way: two line forms are understood, and any
other line that looks like merge policy is kept as `unread`, which makes
every merge pause for the owner.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import METHODS, Policy, pr_key, same_sha

VERDICT_RE = re.compile(r"^[\s*#_]*Agent review \(round (\d+)\):\s*(APPROVE|REQUEST[_ ]CHANGES)\b")
TAIL_OK_RE = re.compile(r"(?i)^(?:$|[,(]|(?:on condition|conditional|provided|with)\b)")
HEAD_RE = re.compile(r"Head(?: SHA)? reviewed:[\s*_]*`?([0-9a-f]{7,40})(?![0-9a-f])", re.I)
ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+(.*\S)")
PR_REF_RE = re.compile(r"([A-Za-z][\w.-]*)\s*#(\d+)")

TRAILER_OPEN, TRAILER_CLOSE = "<!-- conductor", "-->"
TRAILER_KEYS = ("verdict", "head", "merge-method", "conditions", "blocking")
TRAILER_NEAR_RE = re.compile(r"(?i)<!--\s*conductor")


def read_trailer(text: str) -> tuple[str, dict[str, Any]]:
    """("ok", fields), ("absent", {}) or ("invalid", {}).

    Strict on purpose. The block must be the last thing in the document,
    appear once, and hold exactly the five keys, one per line, with values
    from fixed sets. Anything else that looks like a trailer is invalid, not
    absent, so a typo cannot quietly turn a review into the old format.
    """
    lines = [ln.strip() for ln in text.strip().splitlines()]
    opens = [i for i, ln in enumerate(lines) if ln == TRAILER_OPEN]
    if not opens:
        return ("invalid" if TRAILER_NEAR_RE.search(text) else "absent"), {}
    if len(opens) != 1 or len(TRAILER_NEAR_RE.findall(text)) != 1 or lines[-1] != TRAILER_CLOSE:
        return "invalid", {}
    raw: dict[str, str] = {}
    for ln in lines[opens[0] + 1:-1]:
        m = re.fullmatch(r"([a-z-]+):[ \t]*(\S.*)", ln)
        if not m or m.group(1) not in TRAILER_KEYS or m.group(1) in raw:
            return "invalid", {}
        raw[m.group(1)] = m.group(2).strip()
    if set(raw) != set(TRAILER_KEYS):
        return "invalid", {}
    ok = (raw["verdict"] in ("APPROVE", "REQUEST_CHANGES")
          and re.fullmatch(r"[0-9a-fA-F]{7,40}", raw["head"])
          and raw["merge-method"] in (*METHODS, "any")
          and re.fullmatch(r"\d+", raw["blocking"]))
    if not ok:
        return "invalid", {}
    return "ok", {
        "verdict": raw["verdict"],
        "head": raw["head"].lower(),
        "required_method": None if raw["merge-method"] == "any" else raw["merge-method"],
        "conditions": "" if raw["conditions"].lower() == "none" else raw["conditions"],
        "blocking": int(raw["blocking"]),
    }


def parse_review(text: str, *, reviewer: str = "", round_hint: int = 0) -> dict[str, Any]:
    """Turn a review document into the record the guards check.

    `verdict` is UNPARSED unless the first line states one and nothing
    structured contradicts it. `trailer` says whether the merge method and
    conditions come from a trailer (True) or are simply unknown (False).
    `blocking` and `owner_decisions` are list items lifted from those
    sections for the conductor's convenience. Nothing is decided on them.
    """
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    m = VERDICT_RE.search(first)
    record: dict[str, Any] = {
        "round": round_hint, "reviewer": reviewer, "verdict": "UNPARSED", "head": "", "trailer": False,
        "conditions": "", "required_method": None, "blocking": [], "owner_decisions": [], "text": text,
    }
    if not m:
        return record
    verdict = m.group(2).replace(" ", "_")
    stated = first[m.end():].replace("*", "").strip()
    if verdict == "APPROVE" and (re.search(r"REQUEST[_ ]CHANGES", first) or not TAIL_OK_RE.match(stated)):
        return record  # "APPROVE / REQUEST_CHANGES", "APPROVE NOT GIVEN": not a verdict
    state, trailer = read_trailer(text)
    heads = {h.lower() for h in HEAD_RE.findall(text)}
    if len(heads) > 1 or state == "invalid":
        return record
    head = heads.pop() if heads else ""
    if state == "ok":
        agree = (trailer["verdict"] == verdict and (not head or same_sha(head, trailer["head"]))
                 and not (verdict == "APPROVE" and trailer["blocking"]))
        silent = verdict == "APPROVE" and not trailer["required_method"] and not trailer["conditions"]
        if not agree or (silent and stated):  # a condition on the first line that the trailer does not carry
            return record
        head = max(head, trailer["head"], key=len)
    sections = _sections(lines[1:])
    record.update(
        round=int(m.group(1)) or round_hint,
        verdict=verdict,
        head=head,
        trailer=state == "ok",
        blocking=_items(sections.get("BLOCKING", [])),
        owner_decisions=_items(sections.get("OWNER DECISIONS", [])),
    )
    if verdict == "APPROVE":
        said = stated.strip(" ,.;:()")
        if state == "ok":  # the trailer decides
            record.update(required_method=trailer["required_method"], conditions=trailer["conditions"])
        else:
            record.update(conditions=said)
    return record


def _sections(lines: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    name = None
    for ln in lines:
        if ln.startswith("## "):
            name = ln[3:].strip().upper()
            out.setdefault(name, [])
        elif name is not None:
            out[name].append(ln)
    return out


def _items(lines: list[str]) -> list[str]:
    items = []
    for ln in lines:
        m = ITEM_RE.match(ln)
        if m and not ln.startswith("    "):
            items.append(m.group(1).replace("**", "")[:200])
    return items


METHOD_WORD_RE = re.compile(r"(?i)\b(?:squash\w*|rebas\w*|merge[- ]commits?)\b")
ORDER_WORD_RE = re.compile(r"(?i)\b(?:order\w*|constraint\w*|before|after|first|then|until|prerequisite\w*)\b")
POLICY_NAME_RE = re.compile(r"(?i)\bconstraint\w*|\b(?:merge|merging)\s+order\w*|\border\w*\s*:"
                            r"|\bmerge\s+(?:method|strategy)\w*|\bconventions?\b")
# Words that are not repo names. A convention clause holding one is not read.
NOT_A_REPO = {"never", "not", "no", "usually", "rarely", "always", "only", "except", "forbid", "forbids",
              "disallow", "disallows", "prefer", "prefers", "avoid", "avoids", "sometimes", "mostly", "use", "uses"}


def _plain(ln: str) -> str:
    """A ledger line without list markers and inline markup."""
    ln = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", ln)  # [text](url) -> text
    ln = re.sub(r"\*+|`|__", "", ln)
    return re.sub(r"^[\s#>•+-]*(?:\d+[.)]\s*)?", "", ln).strip()


def _method(word: str) -> str:
    w = word.lower()
    return "squash" if w.startswith("squash") else "rebase" if w.startswith("rebas") else "merge"


def _conventions(rest: str, policy: Policy) -> bool:
    """Read `names method; names method`. False if any clause is not in that
    form, or a repo is given two methods."""
    clauses = [c.strip(" .") for c in rest.split(";") if c.strip(" .")]
    found: dict[str, str] = {}
    for clause in clauses:
        m = re.fullmatch(r"([A-Za-z][\w.-]*(?:(?:\s*,\s*|\s+and\s+)[A-Za-z][\w.-]*)*)\s+"
                         r"(squash|rebase|merge commit|merge)", clause, re.I)
        if not m:
            return False
        method = _method(m.group(2))
        for repo in re.split(r"\s*,\s*|\s+and\s+", m.group(1)):
            if repo.lower() in NOT_A_REPO:
                return False
            if found.get(repo, method) != method or policy.merge_conventions.get(repo, method) != method:
                return False
            found[repo] = method
    policy.merge_conventions.update(found)
    return bool(clauses)


def _order(rest: str, policy: Policy) -> bool:
    """Read `a #1, then b #2` or `b #2 only after a #1`. False if it is neither."""
    if rest.strip(" .").lower() in ("none", "n/a", "nothing"):
        return True
    refs = list(PR_REF_RE.finditer(rest))
    if len(refs) < 2 or any(r.group(1).lower() in ("pr", "prs", "pull", "issue") for r in refs):
        return False
    between = [rest[a.end():b.start()].strip().lower() for a, b in zip(refs, refs[1:])]
    edges = rest[:refs[0].start()].strip() + rest[refs[-1].end():].strip(" .")
    chain = [pr_key(r.group(1), int(r.group(2))) for r in refs]
    if not edges and all(b in (",", "then", ", then", "and then", ", and then", "->", "→", "before") for b in between):
        policy.order.append(chain)
    elif not edges and len(refs) == 2 and between[0] in ("after", "only after"):
        policy.order.append(chain[::-1])
    else:
        return False
    return True


def parse_ledger(text: str) -> tuple[Policy, list[dict[str, Any]]]:
    """Policy and state rows from a pipeline ledger.

    Two policy lines are read: `Merge conventions: names method; ...` and
    `Order constraint: a #1, then b #2`. Any other line that looks like merge
    policy goes to `policy.unread` whole. That is a line that names policy
    (a constraint, a merge order, a merge method, conventions) together with
    a merge method, a pull-request reference, or nothing else at all (a
    heading), and any line outside the state table that puts an ordering
    word next to a pull-request reference. The convention line is taken at
    its word: a name in the repo position is a repo.
    """
    policy = Policy()
    rows = []
    for raw in text.splitlines():
        ln = _plain(raw)
        cells = [c.strip() for c in ln.strip("|").split("|")] if ln.startswith("|") else []
        ref = PR_REF_RE.fullmatch(cells[0]) if cells else None
        if ref and len(cells) >= 3:
            rows.append(_row(ref, cells))
            continue
        conv = re.fullmatch(r"(?i)merge conventions?\s*:\s*(.*)", ln)
        order = re.fullmatch(r"(?i)order constraints?\s*:\s*(.*)", ln)
        if (conv and _conventions(conv.group(1), policy)) or (order and _order(order.group(1), policy)):
            continue
        named = POLICY_NAME_RE.search(ln)
        heading = named and len(re.sub(r"[^a-z]", "", ln.lower())) <= len(re.sub(r"[^a-z]", "", named.group(0).lower())) + 12
        if (conv or order or (named and (METHOD_WORD_RE.search(ln) or PR_REF_RE.search(ln) or heading))
                or (PR_REF_RE.search(ln) and ORDER_WORD_RE.search(ln))):
            policy.unread.append(" ".join(ln.split())[:160])
    return policy, rows


def _row(ref: re.Match, cells: list[str]) -> dict[str, Any]:
    """One state-table row. `merged` only when the cell says so plainly:
    the word, an optional date, then nothing or one parenthesis. The method
    only when the parenthesis opens with it, followed by a commit id, a
    comma or the closing bracket."""
    state = cells[2]
    low = state.lower()
    plainly = re.fullmatch(r"merged(?:\s+\d{4}-\d{2}-\d{2})?(?:\s*\(([^()]*)\))?", low)
    how = (re.match(r"\s*(squash|rebase|merge commit)\s*(?:$|,|[0-9a-f]{7,40}\b)", plainly.group(1) or "")
           if plainly else None)
    return {
        "key": pr_key(ref.group(1), int(ref.group(2))),
        "repo": ref.group(1),
        "number": int(ref.group(2)),
        "branch": cells[1],
        "state_text": state,
        "state": "merged" if plainly else "closed" if low.startswith("closed") else "open",
        "merged_method": _method(how.group(1)) if how else None,
        "notes": cells[4] if len(cells) > 4 else "",
    }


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
