"""Read the pipeline's own records: review files and the ledger.

Both are prose written for people. Independent reviews of this project broke
every attempt to make code understand that prose, first in reviews and then
in the ledger, so code no longer tries. It reads structure only, and where
the structure is missing the merge pauses for the owner.

Reviews. Code reads the verdict on the first line, the `Head reviewed:`
line, and a machine-readable trailer the reviewer puts at the very end:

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
- The first line is a plain approval only when nothing follows the verdict
  but closing punctuation (`. : !` or a check mark). Anything else is not
  interpreted. Set off by punctuation or a word like `with` or `provided`,
  it is kept as a condition, and a conditional approval always pauses for
  the owner. Run straight on (`APPROVE NOT GIVEN`), it makes the review
  unreadable.
- A trailer names the head too. If no head line in the review confirms it,
  the merge pauses for the owner.
- An approval with no trailer at all (every review written before this
  contract) still counts as an approval of its head, but code cannot tell
  which merge method it requires or whether it is conditional, so the merge
  pauses for the owner.

The ledger. Code takes merge policy from one block:

    <!-- conductor-policy
    convention: atlas squash
    convention: birch merge
    order: cedar#39 elm#2 atlas#1
    -->

- Every repo an `order:` line names must have a `convention:` line or a row
  in the state table, so a mistyped name is caught.
- A ledger with no such block, or a malformed one, has policy code cannot
  vouch for, and every merge pauses for the owner. The two line forms older
  ledgers use (`Merge conventions: ...`, `Order constraint: ...`) are still
  read, so the conductor knows what to propose, and they are still enforced.
- With a block, those two line forms must agree with it where they appear.
- Nothing else in the ledger is interpreted.

In both, the prose is for the model. If a review's body or a ledger's
sentences say something the structure does not, only the model can notice.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import METHODS, Policy, pr_key, same_sha

VERDICT_RE = re.compile(r"^[\s*#_\ufeff]*Agent review \(round ([0-9]{1,3})\):[\s*_`]*(APPROVE|REQUEST[_ ]CHANGES)\b")
# Words that open a condition when they follow the verdict with no punctuation between.
CONDITION_OPENER_RE = re.compile(r"(?i)^(?:on condition|conditional|provided|with|if|once|after|pending|subject to)\b")
# "Head reviewed" or "Reviewed head" opening a line, after any markup, list number or table bar, then the
# first commit id. Not in the middle of a sentence: "the previously reviewed head 1111111" is prose.
HEAD_RE = re.compile(r"^[^A-Za-z\n]{0,12}(?:<(?:b|strong|code)>)?(?:head(?:\s+sha)?\W{0,6}reviewed|reviewed\W{0,6}head)\b"
                     r"[^\n]{0,60}?"
                     r"(?<![0-9a-z])([0-9a-f]{7,40})(?![0-9a-z])", re.I | re.M)
ITEM_RE = re.compile(r"^ {0,3}(?:[0-9]{1,9}[.)]|[-*+])[ \t]+(\S.*)$")
REPO = r"[A-Za-z][A-Za-z0-9_.-]{0,99}"  # ASCII only: a look-alike letter is not the same repo
# An owner is only ever a word handed to `gh`, so it may begin with a digit, as a GitHub login may. Never a dash.
OWNER = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}"
PR_REF_RE = re.compile(r"(?<![\w.-])([A-Za-z][\w.-]{0,99})\s*#([0-9]{1,7})(?![0-9])")
MAX_LINE = 2000  # longer lines are cut before any pattern runs over them

TRAILER_OPEN, POLICY_OPEN, BLOCK_CLOSE = "<!-- conductor", "<!-- conductor-policy", "-->"
TRAILER_KEYS = ("verdict", "head", "merge-method", "conditions", "blocking")
# A line that was meant to open one of the two blocks, however it is typed.
OPENER_RE = re.compile(r"(?i)^[ \t>]*(?:<|&lt;)[!\-–— \t]+conduc\w*")
# ... or a trailer's keys with no opener at all.
BARE_KEY_RE = re.compile(r"(?im)^[ \t>]*merge-method[ \t]*:")


def _lines(text: str) -> list[str]:
    """Lines as a person sees them: split on newlines only, not on the other
    characters `str.splitlines` treats as line ends."""
    return [ln[:MAX_LINE] for ln in re.split(r"\r\n|\r|\n", text.strip())]


def _open_block(lines: list[str]) -> bool:
    """True if these lines end inside a code fence, a `<pre>` or an HTML
    comment that was never closed."""
    fence = ""
    for ln in lines:
        m = re.match(r" {0,3}(`{3,}|~{3,})", ln)
        if not m:
            continue
        mark = m.group(1)
        if not fence:
            fence = mark
        elif mark[0] == fence[0] and len(mark) >= len(fence) and ln.strip() == mark:
            fence = ""
    text = "\n".join(lines).lower()
    return bool(fence) or any(_unclosed(text, a, b) for a, b in (
        ("<!--", "-->"), ("<pre", "</pre"), ("<code>\n", "</code"), ("<script", "</script"),
        ("<textarea", "</textarea"), ("<xmp", "</xmp")))


def _unclosed(text: str, opener: str, closer: str) -> bool:
    """Read in order, so a stray closer earlier in the text does not cancel a later opener."""
    at, inside = 0, False
    while True:
        nxt = text.find(closer if inside else opener, at)
        if nxt < 0:
            return inside
        at, inside = nxt + 1, not inside


def _block(lines: list[str], opener: str, last: bool) -> tuple[str, list[str]]:
    """Find one `opener ... -->` block. ("ok", its inner lines), ("absent", [])
    or ("invalid", []). The block starts at the left margin, appears once and
    sits outside any open fence or comment. With `last`, it also ends the
    document."""
    lines = [ln.rstrip() for ln in lines]
    opens = [i for i, ln in enumerate(lines) if ln == opener]
    near = [i for i, ln in enumerate(lines) if OPENER_RE.match(ln)]
    if not opens:
        return ("invalid" if near else "absent"), []
    start = opens[0]
    closes = [i for i in range(start + 1, len(lines)) if lines[i] == BLOCK_CLOSE]
    if len(opens) != 1 or near != opens or not closes or _open_block(lines[:start]):
        return "invalid", []
    if last and closes[0] != len(lines) - 1:
        return "invalid", []
    return "ok", lines[start + 1:closes[0]]


def read_trailer(text: str) -> tuple[str, dict[str, Any]]:
    """("ok", fields), ("absent", {}) or ("invalid", {}).

    Strict on purpose. The block holds exactly the five keys, one per line,
    with values from fixed sets. Anything else that looks like a trailer is
    invalid, not absent, so a typo cannot quietly turn a review into the old
    format. A review that quotes a trailer as an example is invalid too.
    """
    lines = _lines(text)
    state, inner = _block(lines, TRAILER_OPEN, last=True)
    if state == "absent" and BARE_KEY_RE.search("\n".join(lines)):
        state = "invalid"
    if state != "ok":
        return state, {}
    if BARE_KEY_RE.search("\n".join(lines[:len(lines) - len(inner) - 2])):
        return "invalid", {}
    raw: dict[str, str] = {}
    for ln in inner:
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


def _one_head(found: list[str]) -> str | None:
    """The head a document names: "" if none, None if it names two commits.
    The same commit written at two lengths is one commit."""
    heads = sorted({h.lower() for h in found}, key=len, reverse=True)
    if not heads:
        return ""
    return heads[0] if all(same_sha(heads[0], h) for h in heads[1:]) else None


def _first_line(first: str, m: re.Match) -> tuple[bool, str]:
    """(is this an approval, the words after the verdict)."""
    stated = re.sub(r"[*`]", "", first[m.end():]).strip()
    if len(first) >= MAX_LINE or re.search(r"(?i)request[_ ]changes", first):
        return False, ""  # cut short, or "APPROVE / REQUEST_CHANGES": a template, not a verdict
    if not stated.strip(" \t.:!\u2705\u2714\ufe0f"):
        return True, ""  # nothing but closing punctuation
    if stated[0].isalnum() and not CONDITION_OPENER_RE.match(stated):
        return False, ""  # "APPROVE NOT GIVEN", in any script
    return True, stated.strip(" \t,.;:()") or stated  # "?", a cross, a dash: not empty, so it pauses


def parse_review(text: str, *, reviewer: str = "", round_hint: int = 0) -> dict[str, Any]:
    """Turn a review document into the record the guards check.

    `verdict` is UNPARSED unless the first line states one and nothing
    structured contradicts it. `trailer` says whether the merge method and
    conditions come from a trailer (True) or are simply unknown (False).
    `seen_head` is the head the document names, kept even when the verdict
    cannot be read, and `head_line` says whether a head line named it. `blocking` and `owner_decisions` are list items lifted
    from those sections for the conductor's convenience. Nothing is decided
    on them.
    """
    lines = _lines(text)
    first = lines[0]
    m = VERDICT_RE.search(first)
    head = _one_head(HEAD_RE.findall("\n".join(lines)))
    head_line = bool(head)
    record: dict[str, Any] = {
        "round": round_hint, "reviewer": reviewer, "verdict": "UNPARSED", "head": "", "trailer": False,
        "conditions": "", "required_method": None, "blocking": [], "owner_decisions": [], "text": text,
        "seen_head": head or "", "head_line": head_line,
    }
    if not m or head is None:
        return record
    verdict = m.group(2).replace(" ", "_")
    approves, said = _first_line(first, m) if verdict == "APPROVE" else (False, "")
    if verdict == "APPROVE" and not approves:
        return record
    state, trailer = read_trailer(text)
    if state == "invalid":
        return record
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
        seen_head=head,
        trailer=state == "ok",
        blocking=_items(sections.get("BLOCKING", [])),
        owner_decisions=_items(sections.get("OWNER DECISIONS", [])),
    )
    if verdict == "APPROVE":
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
        m = ITEM_RE.match(ln.rstrip())
        if m:
            items.append(m.group(1).replace("**", "")[:200])
    return items


# --- the ledger -----------------------------------------------------------

NO_BLOCK = "the ledger has no conductor-policy block, so code cannot vouch for its merge policy"
BAD_BLOCK = "the ledger's conductor-policy block is malformed"


def _plain(ln: str) -> str:
    """A ledger line without list markers and inline markup."""
    ln = re.sub(r"\[([^\]\n]{0,200})\]\([^)\n]{0,500}\)", r"\1", ln)  # [text](url) -> text
    ln = re.sub(r"\*+|`|(?<!\w)__|__(?!\w)", "", ln)
    return re.sub(r"^[\s#>•+-]*(?:\d+[.)]\s*)?", "", ln).strip()


def _method(word: str) -> str:
    w = word.lower()
    return "squash" if w.startswith("squash") else "rebase" if w.startswith("rebas") else "merge"


def read_policy_block(lines: list[str]) -> tuple[str, dict[str, str], list[list[str]]]:
    """("ok", conventions, order), ("absent", {}, []) or ("invalid", {}, []).

    Inside the block: `convention: <repo> <squash|merge|rebase>` and
    `order: <repo>#<n> <repo>#<n> ...`, one per line, nothing else. A repo
    given two methods, or a chain that names a pull request twice, makes the
    block invalid. Keys are normalised, so `atlas#05` is `atlas#5`.
    """
    state, inner = _block(lines, POLICY_OPEN, last=False)
    if state != "ok":
        return state, {}, []
    conventions: dict[str, str] = {}
    order: list[list[str]] = []
    for ln in inner:
        conv = re.fullmatch(rf"convention:[ \t]+({REPO})[ \t]+(squash|merge|rebase)", ln)
        chain = re.fullmatch(rf"order:((?:[ \t]+{REPO}#[0-9]{{1,7}}){{2,}})", ln)
        keys = [pr_key(k.split("#")[0], int(k.split("#")[1])) for k in chain.group(1).split()] if chain else []
        if conv and conventions.get(conv.group(1).lower(), conv.group(2)) == conv.group(2):
            conventions[conv.group(1).lower()] = conv.group(2)
        elif chain and len(set(keys)) == len(keys):
            order.append(keys)
        else:
            return "invalid", {}, []
    return "ok", conventions, order


def _conventions(rest: str, policy: Policy, known: set[str]) -> bool:
    """Read the older form, `names method; names method`. False if any clause
    is not in that form, or a repo is given two methods.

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
    """Read the older form, `a #1, then b #2` or `b #2 only after a #1`.
    False if it is neither."""
    if rest.strip(" .").lower() in ("none", "n/a", "nothing"):
        return True
    refs = list(PR_REF_RE.finditer(rest))
    if len(refs) < 2 or any(r.group(1).lower() in ("pr", "prs", "pull", "issue") for r in refs):
        return False
    between = [rest[a.end():b.start()].strip().lower() for a, b in zip(refs, refs[1:])]
    edges = rest[:refs[0].start()].strip() + rest[refs[-1].end():].strip(" .")
    chain = [pr_key(r.group(1), int(r.group(2))) for r in refs]
    if edges or len(set(chain)) != len(chain):
        return False
    if all(b in (",", "then", ", then", "and then", ", and then", "->", "→", "before") for b in between):
        policy.order.append(chain)
    elif len(refs) == 2 and between[0] in ("after", "only after"):
        policy.order.append(chain[::-1])
    else:
        return False
    return True


def parse_ledger(text: str) -> tuple[Policy, list[dict[str, Any]]]:
    """Policy and state rows from a pipeline ledger.

    Policy comes from the `conductor-policy` block. Without a valid block the
    two older line forms are read instead and `policy.unread` says why code
    cannot vouch for the result, so every merge pauses for the owner. With a
    block, a line in one of the older forms that cannot be read, or that says
    something the block does not, also lands in `unread`. Repo names are
    lowercased. No other line is interpreted.
    """
    lines = _lines(text)
    state, conventions, order = read_policy_block(lines)
    rows, labelled = [], []
    for raw in lines:  # the state table first: it says which names are repos
        ln = _plain(raw)
        cells = [c.strip() for c in ln.strip("|").split("|")] if ln.startswith("|") else []
        ref = PR_REF_RE.fullmatch(cells[0]) if cells else None
        if ref and len(cells) >= 3:
            rows.append(_row(ref, cells))
        elif re.match(r"(?i)(?:merge conventions?|order constraints?)\s*:", ln):
            labelled.append(ln)
    old, unread = Policy(), []
    for ln in labelled:  # order lines before convention lines: they name repos too
        if ln.lower().startswith("order") and not _order(ln.split(":", 1)[1], old):
            unread.append(" ".join(ln.split())[:160])
    known = {r["repo"].lower() for r in rows} | {k.split("#")[0] for chain in old.order + order for k in chain}
    for ln in labelled:
        if ln.lower().startswith("merge") and not _conventions(ln.split(":", 1)[1], old, known):
            unread.append(" ".join(ln.split())[:160])
    if state != "ok":
        old.unread = [NO_BLOCK if state == "absent" else BAD_BLOCK, *unread]
        return old, rows
    policy = Policy(merge_conventions=conventions, order=order, unread=unread)
    strangers = sorted({k.split("#")[0] for chain in order for k in chain}
                       - set(conventions) - {r["repo"].lower() for r in rows})
    if strangers:
        policy.unread.append("the conductor-policy block orders a repo that has no convention line and no row in "
                             "the state table: " + ", ".join(strangers))
    if not old.merge_conventions.items() <= conventions.items():
        policy.unread.append("a `Merge conventions:` line says something the conductor-policy block does not")
    if any(chain not in order for chain in old.order):
        policy.unread.append("an `Order constraint:` line says something the conductor-policy block does not")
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


REVIEW_FILE_RE = re.compile(r"^(?P<repo>.+)-(?P<num>[0-9]{1,7})-r(?P<round>[0-9]{1,3})\.md$")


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
