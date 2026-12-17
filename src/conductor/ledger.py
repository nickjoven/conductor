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

- A trailer that is malformed, or that disagrees with the verdict on the
  first line or with the head line, makes the whole review unreadable.
  Nothing merges on it.
- Anything the first line says after the verdict is not interpreted. It is
  kept as a condition, and a conditional approval always pauses for the owner.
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
# "Head reviewed" or "Reviewed head", whatever markup surrounds it, then the first commit id on the line.
HEAD_RE = re.compile(r"\b(?:head(?:\s+sha)?\W{0,6}reviewed|reviewed\W{0,6}head)\b[^\n]{0,60}?"
                     r"(?<![0-9a-z])([0-9a-f]{7,40})(?![0-9a-z])", re.I)
ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+(.*\S)")
PR_REF_RE = re.compile(r"([A-Za-z][\w.-]*)\s*#(\d+)")

TRAILER_OPEN, TRAILER_CLOSE = "<!-- conductor", "-->"
TRAILER_KEYS = ("verdict", "head", "merge-method", "conditions", "blocking")
# Something that was meant to be a trailer: a mistyped opener, or the keys with no opener.
TRAILER_NEAR_RE = re.compile(r"(?im)^[ \t>]*(?:<|&lt;)[!\-\u2013\u2014 \t]*conduc\w*|^[ \t>]*merge-method[ \t]*:")


def _lines(text: str) -> list[str]:
    """Lines as a person sees them: split on newlines only, not on the other
    characters `str.splitlines` treats as line ends."""
    return re.split(r"\r\n|\r|\n", text.strip())


def read_trailer(text: str) -> tuple[str, dict[str, Any]]:
    """("ok", fields), ("absent", {}) or ("invalid", {}).

    Strict on purpose. The block must be the last thing in the document,
    start at the left margin, appear once, sit outside any open code fence or
    comment, and hold exactly the five keys, one per line, with values from
    fixed sets. Anything else that looks like a trailer is invalid, not
    absent, so a typo cannot quietly turn a review into the old format.
    """
    lines = [ln.rstrip() for ln in _lines(text)]
    opens = [i for i, ln in enumerate(lines) if ln == TRAILER_OPEN]
    if not opens:
        return ("invalid" if TRAILER_NEAR_RE.search(text) else "absent"), {}
    before = "\n".join(lines[:opens[0]])
    fences = sum(1 for ln in lines[:opens[0]] if ln.lstrip().startswith(("```", "~~~")))
    if (len(opens) != 1 or lines[-1] != TRAILER_CLOSE or TRAILER_NEAR_RE.search(before)
            or fences % 2 or before.count("<!--") > before.count("-->")):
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
          and re.fullmatch(r"[0-9]{1,4}", raw["blocking"]))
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
    lines = _lines(text)
    first = lines[0]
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
        if not agree:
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
        if state == "ok":  # the trailer decides the method; words after the verdict are one more condition
            record.update(required_method=trailer["required_method"],
                          conditions="; ".join(c for c in (trailer["conditions"], said) if c))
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


# What makes a ledger line look like merge policy: one of these in its label.
POLICY_NAME_RE = re.compile(r"(?i)\b(?:order(?:ing|s)?|constraints?|conventions?"
                            r"|merg(?:e|ing)\s+(?:methods?|strateg(?:y|ies)|order(?:ing)?))\b")
# ... or one of these between two pull-request references.
ORDER_WORD_RE = re.compile(r"(?i)\b(?:before|after|then|first|until|once|prior|ahead|preced\w*|follow\w*|depend\w*"
                           r"|block\w*|prerequisite\w*)\b")


def _plain(ln: str) -> str:
    """A ledger line without list markers and inline markup."""
    ln = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", ln)  # [text](url) -> text
    ln = re.sub(r"\*+|`|(?<!\w)__|__(?!\w)", "", ln)
    return re.sub(r"^[\s#>\u2022+-]*(?:\d+[.)]\s*)?", "", ln).strip()


def _method(word: str) -> str:
    w = word.lower()
    return "squash" if w.startswith("squash") else "rebase" if w.startswith("rebas") else "merge"


def _label(text: str) -> str:
    """The part of a line or table cell that says what it is about: the text
    before its first colon or spaced dash, or all of it when it is as short
    as a heading."""
    for sep in (":", " - ", " \u2013 ", " \u2014 "):
        head, found, _ = text.partition(sep)
        if found:
            return head if len(head.split()) <= 6 else ""
    return text if len(text.split()) <= 4 else ""


def _looks_like_policy(text: str) -> bool:
    return bool(POLICY_NAME_RE.search(_label(text)))


def _orders_two_prs(ln: str) -> bool:
    refs = list(PR_REF_RE.finditer(ln))
    return any(b.start() - a.end() <= 60 and ORDER_WORD_RE.search(ln[a.end():b.start()])
               for a, b in zip(refs, refs[1:]))


def _conventions(rest: str, policy: Policy, known: set[str]) -> bool:
    """Read `names method; names method`. False if any clause is not in that
    form, or a repo is given two methods.

    Any word can be a repo name, so `atlas, cannot squash` has the same shape
    as `atlas, birch squash`. A clause that lists more than one name is
    therefore read only when every name is a repo the ledger shows elsewhere,
    in its state table or an order constraint.
    """
    clauses = [c.strip(" .") for c in rest.split(";") if c.strip(" .")]
    found: dict[str, str] = {}
    for clause in clauses:
        m = re.fullmatch(r"([A-Za-z][\w.-]*(?:(?:\s*,\s*|\s+and\s+)[A-Za-z][\w.-]*)*)\s+"
                         r"(squash|rebase|merge commit|merge)", clause, re.I)
        if not m:
            return False
        method = _method(m.group(2))
        repos = [r.lower() for r in re.split(r"\s*,\s*|\s+and\s+", m.group(1))]
        if len(repos) > 1 and not set(repos) <= known:
            return False
        for repo in repos:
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
    chain = [pr_key(r.group(1).lower(), int(r.group(2))) for r in refs]
    if edges or len(set(chain)) != len(chain):
        return False
    if all(b in (",", "then", ", then", "and then", ", and then", "->", "\u2192", "before") for b in between):
        policy.order.append(chain)
    elif len(refs) == 2 and between[0] in ("after", "only after"):
        policy.order.append(chain[::-1])
    else:
        return False
    return True


def parse_ledger(text: str) -> tuple[Policy, list[dict[str, Any]]]:
    """Policy and state rows from a pipeline ledger.

    Two policy lines are read: `Merge conventions: names method; ...` and
    `Order constraint: a #1, then b #2`. Repo names are lowercased. Any other
    line that looks like merge policy goes to `policy.unread` whole, and while
    one is there every merge pauses for the owner. A line looks like policy
    when:

    - its label names order, a constraint, a convention, or a merge method,
      strategy or order. The label is the text before the first colon or
      spaced dash, or the whole of a line as short as a heading. Table cells
      are checked the same way, state rows included;
    - or, outside the state table, an ordering word (before, after, then,
      first, until, depends, ...) sits between two pull-request references.

    A sentence that states policy in running prose with neither of those is
    not noticed. That is the limit of reading a ledger written for people.
    """
    policy = Policy()
    rows, rest = [], []
    for raw in _lines(text):  # the state table first: it says which names are repos
        ln = _plain(raw)
        cells = [c.strip() for c in ln.strip("|").split("|")] if ln.startswith("|") else []
        ref = PR_REF_RE.fullmatch(cells[0]) if cells else None
        if ref and len(cells) >= 3:
            rows.append(_row(ref, cells))
            if any(_looks_like_policy(c) for c in cells[1:]):
                policy.unread.append(" ".join(ln.split())[:160])
        else:
            rest.append((ln, cells))
    held = []  # convention lines wait until the order lines have named their repos too
    for ln, cells in rest:
        order = re.fullmatch(r"(?i)order constraints?\s*:\s*(.*)", ln)
        if re.fullmatch(r"(?i)merge conventions?\s*:\s*(.*)", ln):
            held.append(ln)
        elif order and _order(order.group(1), policy):
            continue
        elif order or any(_looks_like_policy(c) for c in (cells or [ln])) or (not cells and _orders_two_prs(ln)):
            policy.unread.append(" ".join(ln.split())[:160])
    known = {r["repo"].lower() for r in rows} | {k.split("#")[0] for chain in policy.order for k in chain}
    for ln in held:
        if not _conventions(ln.split(":", 1)[1], policy, known):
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
        if rec["round"] != int(m["round"]):  # the text names another round than the file: do not trust either
            rec.update(round=int(m["round"]), verdict="UNPARSED", head="", trailer=False,
                       required_method=None, conditions="")
        rec["key"] = pr_key(m["repo"], int(m["num"]))
        rec["repo"] = m["repo"]
        rec["number"] = int(m["num"])
        rec["path"] = str(path)
        out.append(rec)
    return out
