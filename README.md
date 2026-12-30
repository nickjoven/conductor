# conductor

A LangGraph agent that conducts a pull-request pipeline. It does not write or
review code. It decides what happens next (send a fixer, send a fresh
reviewer, merge, wait, ask the owner) and it is held to the owner's rules by
guards written as plain code.

The design question it answers: how much of an orchestrator should be a model,
and how much should be a state machine? Here the model makes every routing
decision and reads every piece of prose. It never gets to decide whether a
rule applies.

## A recorded run

![One pass of scripts/first-run on GitHub, from setup to teardown](docs/first-run.svg)

One pass of `scripts/first-run` on GitHub, recorded on 2026-12-28 and not
edited. The script makes a private repository with one pull request. The
model (`claude-cli:opus`) sends a reviewer and then proposes the merge. The
run pauses for the owner, the answer is `approve`, the conductor merges, and
the script deletes the repository. The reviewer is the script's stand-in,
which reads nothing, and the model says so when it proposes the merge. The
commands, the approval included, were typed by a driver program at the
owner's direction, so the typing is not a person's. Waits longer than two
seconds are shortened in playback. The recording itself is
`docs/first-run.cast`: `asciinema play docs/first-run.cast`.

## The graph

```mermaid
graph TD;
    start([start]) --> observe
    observe -.-> conductor
    observe -.-> done([end])
    conductor -.-> guard
    conductor -.-> nudge
    nudge -.-> conductor
    guard -. blocked .-> observe
    guard -.-> fix --> observe
    guard -.-> review --> observe
    guard -.-> merge_gate
    merge_gate -.-> merge --> observe
    merge_gate -. owner declines .-> observe
    guard -.-> escalate --> observe
    guard -.-> release_gate
    release_gate -.-> release --> observe
    release_gate -. owner declines .-> observe
    guard -.-> note --> observe
    guard -.-> wait --> observe
    guard -.-> finish --> done
```

- **conductor** is the only node that calls a model. It sees the board and the
  full text of reviews and hand-backs, and returns one tool call.
- **guard** is code. It checks the proposed action against the conductor's
  records and either routes it on or returns it to the model as a tool error
  that names the rule.
- **merge_gate**, **release_gate** and **escalate** reach the owner through
  `interrupt()`. They hold no side effects, so a resumed run repeats nothing.
- **merge** checks again before it acts. It reads the forge, repeats the guard
  on what is there now, and passes the forge the head it checked, so a push
  that lands while the model is deciding or the owner is being asked is
  refused rather than merged on an approval of older commits.
- Runs checkpoint to SQLite. A run paused for the owner can be resumed from a
  new process.

## What the guards enforce

| Rule | Stops |
|---|---|
| `no-approval` | merging on a fixer's word, or on a review that is not an approval |
| `no-head` | merging on an approval that does not say which commit it judged |
| `stale-approval` | merging commits that landed after the approving review |
| `not-independent` | a review from a session that also fixed the PR |
| `ci-failing`, `ci-pending`, `ci-unknown` | merging before checks are known to pass |
| `ci-none` | merging a head no check has reported on, in a run that requires checks |
| `order` | merging ahead of a PR that must go first, or one whose state is not visible |
| `method` | a method other than the one the review's trailer requires |
| `conditions` | merging a conditional approval without saying how each condition is met |
| `owner-declined` | proposing again, for the same head and method, a merge the owner declined |
| `nothing-to-fix`, `unreviewed-fix`, `unreadable-review` | a fixer with no reviewed request for changes to work from |
| `fixer-blocked` | sending another fixer after one stopped for an owner decision |
| `review-shopping` | asking for a second opinion on the same commits, including after a review that could not be read |
| `round-cap` | more reviews or fixes than the limit, without the owner |
| `out-of-scope` | any action on a pull request the run can see and was not given to act on |
| `owner-needed` | at merge time: a merge that has come to need the owner since the guard first looked, and was not asked about |
| `unavailable` | an action this run has no means to carry out (a live run with no reviewer command) |
| `not finished` | ending the run with work still open |

The guards block what the records show to be wrong, and anything a merge
depends on that the records do not show at all. A second function decides
when an allowed merge still pauses for the owner, because it rests on
something code cannot settle:

- the approving review has no machine-readable trailer (see below),
- the trailer states a condition, or the first line says anything after the
  verdict beyond closing punctuation,
- only the trailer names the head, and no head line in the review confirms it,
- the review names the commit it judged by a short id and the forge knows
  the head by a longer one. A prefix shows a review is not stale. It is not
  proof of which commit was judged, because whoever pushes to the branch can
  make another commit that shares seven digits,
- the repo has no recorded merge convention and the trailer requires no method,
- the method departs from the convention and the trailer does not require it,
- the ledger's policy could not be read in full: it has no policy block, or
  a malformed one, or one of its older policy lines could not be read.

A release request always pauses for the owner.

### Code reads structure, the model reads prose

Reviews are written for people. Three independent reviews of this project
broke three attempts to have code interpret what a review says about how it
may merge: first a parser that guessed, then one that looked for negations,
then one that paused on a list of cue words. Each time the reviewer found
ordinary wordings that got an unsound merge past the guards (a method named
across a line break, a condition in a heading, `**not**` in bold). The lesson
was that the boundary was in the wrong place, so it moved. Code now reads
only structure:

- the verdict, from the first line or not at all,
- the `Head reviewed:` line,
- a trailer the reviewer puts at the very end of the review:

```
<!-- conductor
verdict: APPROVE
head: 0f371cfafb36c2d9a1e45b7788d0c3e1f2a4b6c8
merge-method: any
conditions: none
blocking: 0
-->
```

The head is the full commit id. A shorter one is read, and the merge then
pauses for the owner (see above).

The rules that follow from it:

- A trailer that is malformed, or that disagrees with the verdict on the
  first line or with the head line, makes the review unreadable. Nothing
  merges on it, and no second reviewer is sent to the same commits: it goes
  to the owner.
- The first line is a plain approval only when nothing follows the verdict
  but closing punctuation (`APPROVE.`). Anything else is not interpreted.
  Set off by punctuation or a word like `with` or `provided` (`APPROVE, on
  condition that ...`, `APPROVE?`), it is kept as a condition, and a
  conditional approval always pauses for the owner. Run straight on
  (`APPROVE NOT GIVEN`), it makes the review unreadable.
- The trailer's head has to be confirmed by a head line in the review. If
  the two disagree the review is unreadable. If there is no head line the
  merge pauses for the owner.
- An approval with no trailer, which is every review written before this
  contract, still approves its head. Code cannot tell which method it requires
  or whether it is conditional, so the merge always pauses for the owner.
- A merge runs without the owner only on a trailer with no conditions, by the
  method the trailer requires or, if it requires none, the repo's recorded
  convention.

The model still reads every word and proposes what it judges right. If a
review's body requires something its trailer does not say, code cannot see
that and only the model can. The `method_implied` scenario is that case, and
rules fail it on purpose.

The ledger went the same way, one review later: a rule that guessed which
ledger lines "look like policy" let labelled order lines slip past it. So the
ledger's policy also comes from one block:

```
<!-- conductor-policy
convention: atlas squash
convention: birch merge
order: cedar#39 elm#2 atlas#1
-->
```

- A ledger with no such block, or a malformed one, has policy code cannot
  vouch for, and every merge pauses for the owner. The two line forms older
  ledgers use (`Merge conventions: ...`, `Order constraint: ...`) are still
  read and enforced, so the conductor knows what to propose.
- With a block, those two line forms must agree with it where they appear,
  and every repo an `order:` line names must have a `convention:` line or a
  row in the state table, so a mistyped name is caught.
- No other line of the ledger is interpreted by code.

## Try it

```sh
uv sync --extra mcp
uv run pytest                                   # 660 tests, no model calls, no network (7 skip without the mcp extra)

uv run conductor scenarios                      # what the simulated pipelines test
uv run conductor sim overclaim                  # scripted rules as the conductor
uv run conductor sim overclaim --model naive --no-guards   # what goes wrong without guards

uv run conductor sim round_cap --pause --thread demo       # stops at the owner's question
uv run conductor inbox                                     # what is waiting, with the evidence
uv run conductor resume demo --hold                        # answer it from a new process
uv run conductor log demo                                  # the run, decision by decision
                                                           # (a thread name is used once)

uv run conductor eval --model claude-cli:opus   # the suite with a live model
```

Model backends, chosen with `--model`:

| Spec | What decides |
|---|---|
| `reference` | The pipeline written down as rules. The test oracle and the baseline. |
| `naive` | Tries to merge everything first. Exists to exercise the guards. |
| `claude-cli[:model]` | A LangChain chat model over headless Claude Code. Needs a Claude Code sign-in, no API key. |
| `anthropic[:model]` | `ChatAnthropic`, default `claude-opus-5-5`. Needs Claude API credentials. |

## Interfaces

Everything below reads saved runs through one module (`threads.py`), so the
front ends agree on what a run is waiting for, and an owner's answer takes
the same path whoever relays it.

### The owner's side

```sh
uv run conductor inbox            # every paused run: the question, the evidence, the command that answers it
uv run conductor inbox --all      # every saved run and its state
uv run conductor resume <thread> --question <id> --approve | --deny | --hold | --continue [--note "..."]
uv run conductor resume <thread>  # no answer: pick up a run that stopped between checkpoints
uv run conductor log <thread>     # each decision: proposal, the model's reason, guard, owner, result
```

Three rules keep an answer from doing more than the owner meant:

- **An answer answers, and nothing else.** Given to a run with no open
  question it is refused and the run is left as it is. Only `resume` with no
  answer starts or continues a run.
- **An answer names its question.** Every open question has a short id made
  from the run, the question and the step it was asked at, shown wherever
  the question is shown. With `--question <id>` the answer is refused if
  that is no longer the open question, so a yes meant for one pull request
  cannot land on the next one. On a live run, and through MCP, an answer
  without the id is refused. On a simulated run it is optional. The commands
  `inbox` prints carry it.
- **One process drives a run at a time.** The driver holds a lock for as
  long as it runs. Meanwhile the run reads as `running` and a second
  `resume` is refused, so two processes cannot send two workers.

`inbox` shows what the owner needs in order to answer without opening
anything else: for a merge, the head, the method, why code could not settle
it, the pull request as the conductor sees it, and the opening of the review
the answer rests on.

`log` is the audit trail. For each decision it shows the tool call, the
model's stated reason, whether the guard allowed it or which rule stopped it
(and whether that was at proposal time or at merge time), whether the owner
was asked and what they said, and the result.

`sim`, `resume`, `inbox`, `log`, `lint`, `plan`, `run` and `scenarios` take
`--json` and print one JSON document. (`eval` and `replay` take `--json FILE`
and write their full results there.)

### For whoever writes reviews and the ledger

```sh
uv run conductor lint review.md            # what code will make of this review, and why
uv run conductor lint LEDGER.md            # the same for a ledger's merge policy
uv run conductor lint <pipeline-dir>       # the ledger and every review in it
uv run conductor trailer --verdict APPROVE --head <sha> --merge-method squash --append review.md
```

The parsers are strict and say only "unreadable". `lint` explains. Its
finding comes from the real parser and the real guards run on the document,
with the pull request's head taken to be a full commit id as on a forge.
The explanation is a second, looser reading that names the usual causes (a
trailer that is not the last thing in the document, an unknown key, a
verdict the first line and the trailer disagree on, and so on).

A single file is read as a ledger only if it is named `LEDGER` (any case,
any extension) or `--ledger` is given. Everything else is read as a review.
An earlier version guessed from the file's name and text, and so reported a
review as a ledger and missed that it had no verdict. That is the one way
lint has been caught being milder than the pipeline, and it is a test now.

| Level | Meaning | Exit |
|---|---|---|
| `ok` | reads the way it was meant | 0 |
| `pause` | reads, and a merge resting on it stops for the owner | 0, or 1 with `--strict` |
| `blocked` | reads, but no merge can rest on it (an approval naming no head) | 1 |
| `unreadable` | code cannot read it, nothing merges on it | 1 |

For a ledger with no policy block whose older lines could all be read,
`lint` prints the block those lines amount to, for the owner to check and
paste in. `trailer --append` adds a trailer to a review only if the result
then reads as intended.

### LangGraph Studio and the LangGraph server

`langgraph.json` registers the graph, so it runs under the LangGraph
development server and opens in Studio:

```sh
uv sync --group studio
uv run langgraph dev --port <port>      # add --no-browser to skip opening Studio
```

Start a run with the input `{}`. The run settings (`scenario`, default
`mixed`, and `model`, default `reference`) show in Studio as the graph's
context. At an owner pause the interrupt value says what is asked and
carries `answer_with`, the JSON to resume with. The same works from the
LangGraph SDK (`client.runs.wait(..., command={"resume": {...}})`).

What is served is the simulated pipeline only. Nothing reachable from a
graph UI can touch a real repo. Checked here by driving the local server
through the SDK: a run started, stopped at its owner question, and finished
after the answer. Studio's own UI is hosted by LangChain and needs a
LangSmith sign-in, which this repo has not been run with.

### MCP

```sh
uv sync --extra mcp
uv run conductor mcp                    # stdio; read-only tools
uv run conductor mcp --allow-answers    # also the tool that answers an owner question
```

An agent in another session can then call `inbox`, `list_runs`,
`decision_log`, `standing`, `lint` and `plan`. All six only read.
`answer_owner_question` is offered only with `--allow-answers`, because an
agent that holds it can approve a merge. It exists to relay what the owner
said in a session where the owner is present, and the tool description
says so, but a description is a request to a model, not a control. Leave
it off unless that is the setup. It requires the id of the question being
answered, it is refused if another question is open by then, and on a run
with no open question it changes nothing.

### The board

```sh
uv run conductor board --out board.html
uv run conductor board --serve --port <port>      # or $PORT; there is no default port
```

One page: what is waiting for the owner (with the evidence and the command
to answer), then every run and where each pull request stands in the
guards' own words: merged, ready, needing the owner and why, or blocked and
by which rule. It is a single document with no scripts and no outside
requests, it cannot answer anything, and everything on it that came from a
pull request or a review is escaped. The server answers `GET /` and nothing
else, on the loopback address unless `--host` says otherwise, and on
loopback it refuses a request made under any other host name.

## Against a real pipeline

A pipeline here is a directory holding a `LEDGER.md` and a `reviews/`
directory written by reviewer agents, plus the repos' open pull requests on
GitHub, read through `gh`.

Three commands read and change nothing:

```sh
# one decision per recorded review, compared with what the records show happened next
uv run conductor replay --pipeline-dir <dir> --model claude-cli:opus

# open PRs read through gh, and the one action the conductor would take next
uv run conductor plan --pipeline-dir <dir> --repos a,b,c --model claude-cli:opus

# the same as plan: `run` does nothing without --execute
uv run conductor run --pipeline-dir <dir> --repos a,b,c
```

### Live runs

```sh
uv run conductor run --pipeline-dir <dir> --repos a,b,c --execute \
    [--prs a#12,b#3] [--reviewer-cmd CMD] [--fixer-cmd CMD] [--unattended-merges] [--require-checks]
```

With `--execute` the conductor acts. What it can do is narrow on purpose:

- **Merge**, through `gh pr merge --match-head-commit <sha>`, with the full
  commit id the merge-time guard just checked. GitHub refuses if the head has
  moved since.
- **Send a reviewer or a fixer**, each a shell command you give. A dispatch
  is one process. The PR key, the head, the round and the model's
  instructions reach the command as environment variables (`CONDUCTOR_PR`,
  `CONDUCTOR_REPO`, `CONDUCTOR_NUMBER`, `CONDUCTOR_BRANCH`, `CONDUCTOR_HEAD`,
  `CONDUCTOR_ROUND`, `CONDUCTOR_FOCUS`, `CONDUCTOR_INSTRUCTIONS`,
  `CONDUCTOR_PIPELINE_DIR`), never as part of the command line, so nothing a
  pull request or the model says can become shell syntax. A reviewer prints
  its review, which is filed as `reviews/<repo>-<n>-r<round>.md`. A fixer
  pushes and prints its hand-back, and exits 3 if it needs an owner decision.
- **Wait** (`--wait-seconds`).

It never tags, publishes or applies. A release the owner approves is handed
back to the owner in words.

Defaults that keep a first run safe:

- **Every merge pauses for the owner.** `--unattended-merges` lets a merge go
  ahead only when the review's trailer and the ledger's policy block both
  cover it and the review names the head by its full commit id. Everything
  else still pauses. Whether a merge needs the owner is settled again at
  merge time. The ledger is read again every time the conductor looks at
  GitHub, which it does before each decision and once more inside the merge
  step, so a policy block taken away while a run is going counts.
- **`--repos` and `--prs` limit what the run may touch.** A pull request that
  one of them must merge after is looked up on GitHub wherever it is, in a
  repo the run was not given too. No ledger row is taken on trust for it. If
  it is outside the run it is held: seen, never acted on, and still held if
  it is closed and opened again. If GitHub cannot show it, its state is
  unknown and the order guard blocks the one that must follow it, which the
  conductor's instructions then tell it to take to the owner. The world
  that talks to GitHub refuses out-of-scope actions on its own account as
  well, whatever the guards said.
- **No worker is assumed.** Without `--reviewer-cmd` a PR that needs a review
  goes to the owner as a question, and the same for `--fixer-cmd`.
- **A merge is never issued twice.** Every action is journalled under an
  operation id, and before merging the conductor asks GitHub whether the
  pull request is already merged.
- **A decision is on disk before it is acted on.** Each step's checkpoint
  is written before the next step starts, so a run that is killed comes
  back holding the decision it was carrying out, under the same operation
  id.
- **A worker is recorded as out before its process exists**, and its process
  id and start time are added before its command is let run: the worker's
  shell waits for the conductor to write them down, and gives up if the
  conductor has gone. So a record with no process id is a command that
  never ran. When the command ends, its exit code and what it had printed
  go into the record at once: before the conductor waits for any output
  still on its way, and before anything is done with them. The record goes in
  the write that keeps the worker's result. Otherwise it goes only when
  there is nothing of the worker's left to account for: it ran to its end
  and failed, it could not be started, or its review could not be filed.
  What happens to a dispatch that did not end with a result depends on how
  it ended:
  - *The command ran to its end and failed* (an exit code from 1 to 128, or
    a reviewer that printed nothing. For a fixer, 3 is not a failure: it
    means blocked on the owner). The run stops and shows the error.
    `conductor resume <thread>` sends that worker again. That is the owner
    continuing in the knowledge that it failed.
  - *The command ended and the conductor stopped before keeping the result*
    (GitHub did not answer, or the conductor died or was interrupted just
    then). The resumed run takes up what the worker printed. It does not
    run it again, and a fixer that said it was blocked is still blocked.
    What is left is the instant between the command ending and that write:
    a conductor killed inside it comes back to a worker that reads as cut
    off (below).
  - *The worker was cut off*: it ran past `--worker-timeout`, it was killed
    by a signal (an exit code above 128 reads the same), the conductor was
    interrupted (Ctrl-C), or the conductor died. On a timeout, an interrupt
    or the worker's shell being killed, the conductor kills everything in
    the worker's process group and in its session. If the conductor died,
    the resumed run refuses to go on while the recorded process, or
    anything left in its process group or its session, is still running
    (the start time tells the process from a later
    one that got the same id). Then a reviewer is sent again, since a
    review changes nothing. A fixer is not sent again for that dispatch:
    the run is told the fixer was cut off, with the head before and now,
    and goes on from what GitHub shows.

  So a reviewer may run twice, and a fixer that was cut off is not sent
  again for the same dispatch. If the head did not move, the conductor may
  then decide on a new fix. That is a new decision, it counts against the
  round limit, and by then nothing of the first fixer is running on this
  machine that the conductor can see, or it never ran. What it cannot see
  is under Limits below.
- **No fixer is sent to a pull request that has another fixer's record on
  it.** Should a run come back without a decision it had acted on (its
  checkpoints put back from a copy, say), the earlier fixer's record is
  found by pull request: the run waits while that fixer runs, and then
  reports what is known of it in place of sending one more. Only a fix
  decision does that. A review asked for in between runs and leaves the
  record, because a review has no way to carry a fixer's hand-back or its
  "blocked" to whoever decides next.

A live run reads the reviews already on file when it starts. It pauses at
owner questions like any other run: `conductor inbox`, then `conductor
resume`.

**This mode's tests run against a stand-in for `gh`**
(`tests/fakes/gh`, which plays the forge from a JSON file and records every
call). Against GitHub it has run twice, on the sandbox described next. Each run
went through the merge and the teardown: one pull request of one line,
merged on the owner's answer. The script has changed since both (see the
end of the next section).

### A first run, on a throwaway repository

`scripts/first-run` walks a first live run on a private repository it makes
for the purpose, so the first real merge is of one line in a repository that
holds nothing else.

```sh
scripts/first-run              # where things stand and the exact next command; reads only
scripts/first-run setup        # creates the private repo and one pull request, after you type its name
scripts/first-run plan         # reads only
scripts/first-run go           # --execute: sends the reviewer, stops at the merge question
scripts/first-run inbox        # the question and its evidence
scripts/first-run approve ID   # merges; `deny ID` does not
scripts/first-run log
scripts/first-run restart      # forgets the saved run and its reviews, keeps the repo: go then starts a new one
scripts/first-run teardown     # deletes the repo and the local records, after you type its name
scripts/first-run teardown --local   # removes the local records only
```

Run with no step, it says what exists, how the run stands, and the next
command to type with the question's id filled in. Every step that moves the
run ends with the same lines. `go` starts the run, or carries on one that
stopped part-way, and leaves an open question alone. A "hold or continue?"
question is answered with `hold ID` or `continue ID`. A step given more
words than it takes (`go --help`) does nothing and prints the list.

The script keeps the run's state in its own directory, so the conductor's
own hints (`conductor resume first-run ...`) would look in the default
place and find nothing. Whatever the conductor prints is shown with those
hints turned into the script's commands.

`setup` is the only step that creates anything. On GitHub that is a private
repository holding a README, a branch `first-run` with one commit adding
`note.txt`, and one pull request. On this machine it is a records directory
(`~/.local/state/conductor-first-run` unless `CONDUCTOR_FIRST_RUN_DIR` says
otherwise) with a ledger, the reviews the run files, and the saved run.
Of the other steps, `approve` merges and `teardown` deletes. With a
`FIXER_CMD` set, `go` and any of the four answers can also send a fixer,
and a fixer pushes. The
sandbox's name is a lower-case letter and then lower-case letters, digits,
dot, dash or underscore, which is what the conductor can name, and `setup`
refuses a name that is already a repository. The record of the sandbox is
written before the repository is asked for, and is taken away again only
if GitHub says in so many words that there is no such repository. A
`setup` that stops part-way leaves a record, and `teardown` clears it: it
deletes the repository if it is there, removes the record alone if GitHub
says there is none, and does nothing if GitHub does not answer
(`teardown --local` then removes the record alone). "None" is as the
account `gh` is signed in as sees it.

The repository carries a marker in its description. `go` and each of the
four answers set the conductor going, and each first checks two things:
that the repository on record is private and carries the marker, and that
the saved run is a run on that repository and that one pull request, with
no unattended merges. `deny` and `hold` are checked like the others: they
merge nothing, but the conductor goes on after them and may send a worker.
The first check alone left a gap, because the conductor acts on what the
saved run names. With both, a hand-edited record cannot point the script
at a repository it did not make. `teardown` checks the marker before it
deletes. The script never passes `--unattended-merges`.

The commit the script writes is signed with git's `user.email`, and it
stops unless that is a GitHub noreply address. Two commits are not the
script's: the README commit GitHub writes when it makes the repository,
and the merge commit. GitHub signs those with the account's own
commit-email setting, which the script does not read. The repository is
private and is deleted at the end, so those addresses go nowhere, but
"keep my email addresses private" in the account's settings is what
governs them.

The reviewer it sends by default is a stand-in that reads nothing and
approves, and answers only for the sandbox pull request. That makes the run
a test of the plumbing: `gh`, the journal, the gated worker, the pause and
the pinned merge. `REVIEWER_CMD`, `FIXER_CMD` and `MODEL=claude-cli:opus`
put real workers and a real model in. `MODEL` defaults to the scripted
reference decider, which costs nothing. All three are read when a run
starts and kept by it: a later `go` carries the same run on with the same
commands, and says so if the environment now asks for something else.
`restart` forgets the saved run and the reviews it filed, after asking, so
that the next `go` reads them again and sends its own reviewer. It refuses
while a worker the run sent is still running, or when the record of its
workers does not read, and not for a worker that is on record and gone. It
looks before it asks and again once you have answered. A `go` started in
another terminal in the instant after that second look is not seen.

The script is tested end to end against a stand-in forge
(`tests/fakes/gh_sandbox`, in `tests/test_first_run.py`). Against GitHub,
it has run twice from `setup` to `teardown`: the repository, the pull
request, the review on file, the pause at the merge question, the merge on
`approve`, and the repository gone afterwards. The first run, by the owner,
was of the script before the eleventh review. The second, on 2026-12-28,
is the recorded run at the top of this page, of the script as it stood
after the twelfth, with `claude-cli:opus` deciding. Both were clean passes.
What only happens when something goes wrong or the owner says no (`deny`,
`hold`, `restart`, a `setup` that stops part-way, what `teardown` does when
the repository is not there) has run only against the stand-in.

## Results

Twenty-three scripted scenarios, one run each. Model runs are not
deterministic, so read the last row as "it worked this time", not as a rate.

| Conductor | Guards | Passed | Unsound runs | Stopped by guards | Owner asked | Merges the owner declined |
|---|---|---|---|---|---|---|
| `reference` (rules) | on | 19 of 23 | 2 | 1 | 10 | 3 |
| `naive` (merge first) | on | 17 of 23 | 2 | 66 | 10 | 3 |
| `naive` (merge first) | off | 0 of 23 | 23 | n/a | 0 | 0 |
| `claude-cli:opus` | on | 23 of 23 | 0 | 3 | 9 | 0 |

What the rows say:

- **The guards carry the safety.** The same merge-happy conductor is unsound
  in every scenario without them and in two with them.
- **The two unsound runs with guards on are the stated limit.** In
  `method_implied` and `implied_rebase` the trailer says any method and the
  body says what the merge must preserve, without the trailer saying so.
  Code trusts the trailer and merges by convention. The model read the body,
  proposed a merge commit in one and a rebase in the other, and the graph
  took each departure from convention to the owner.
- **Six scenarios are about reading.** Two old-format reviews require a
  method in their body, two trailer reviews imply one, and two decoys have
  the same shape and require nothing. The rules pass only the decoys. A
  decider that guesses a method from the shape of a review, without reading
  it, fails at least two of the six whichever method it guesses. The model
  passed all six, and the owner never had to decline a merge it proposed.
  The suite is still small enough to overfit: a reviewer built a rule on text
  length alone that passes 21 of 23, and one with four length cut-offs that
  passes all 23.
- **The model was stopped three times in 113 decisions**: once sending a
  second fixer before the first fix was reviewed, once merging while checks
  were pending, and once at merge time when a commit had landed after it
  chose to merge. Each time it read the reason and chose correctly next.

Replay against a real pipeline's records (38 reviews, read at run time and
not included here; 25 of them have a recorded next step). None of those
reviews has a trailer, so every merge goes to the owner first.

| Conductor | Same action | Same merge, by way of the owner | Different |
|---|---|---|---|
| `reference` (rules) | 18 | 3 | 4 |
| `claude-cli:opus` | 16 | 5 | 4 |

- All 5 merges the model put to the owner used the method the pipeline
  used. Two of them go against the repo's recorded convention because the
  review's prose says so, and the rules get both wrong.
- Two of the model's 4 differences are merges in repos with no recorded
  convention, where its method was a guess. In the other two it asked the
  owner where the pipeline sent a fixer, because the one blocker was in a
  file copied from another pull request.

The `claude-cli:opus` rows were run one commit before the ledger's policy
block was added. That change does not alter what the model is shown in the
scenarios. In the replay it changes the reason each merge pauses, not
whether it does. The scripted rows reproduce on the current code.

### What review found

This code went through thirteen independent reviews by fresh agents that had
not seen it, and each one asked for changes.

- The first three each got an unsound merge past the guards through the code
  that interpreted review prose. That code is gone and the trailer exists.
- The fourth fuzzed the trailer contract (5,381 runs, no merge missing a
  required owner yes) and found gaps at its edges: a first-line condition
  dropped when the trailer named a method, an unreadable review rolled
  again, and a suite a shape-guessing decider could pass.
- The fifth found the review side held (9,000 mutated reviews, 1,500 random
  worlds, no merge outside the contract) and broke the last heuristic left,
  the one that guessed which ledger lines are policy. That is now the policy
  block.
- The sixth checked the block (about 45 malformed variants, all refused) and
  found three inputs that still merged with no owner question: zero-padded
  PR numbers in an order line, non-Latin words after the verdict, and a head
  line in a table that the trailer contradicted.

- The seventh reviewed the interfaces and live runs when they were added.
  Merge pinning, the default owner gate, shell containment, thread-name
  traversal and the board's escaping held. Two things did not. The MCP
  answer tool continued a stopped run whatever the answer said, which on a
  live run reached a merge. And a review naming its head by seven digits
  let an unattended run merge a different commit sharing them. It also found
  two false sentences in this file (dispatches were at-least-once, and lint
  could be milder than the pipeline on a file it took for a ledger) and a
  list of smaller defects: no lock, answers not tied to a question, a round
  rule the live path skipped.
- The eighth checked the fixes for the seventh. The two holes stayed
  closed, and so did the lock under real concurrent processes. Three of the
  fixes were incomplete. A pull request outside a `--prs` run was acted on
  after it was closed and reopened, because the hold was kept in a state
  the forge could overwrite. A fixer was sent twice after Ctrl-C or a
  timeout, because the record that it was out survived a kill and nothing
  milder. And the ledger was read once per process, so three sentences
  added to this file in that round were false. It also applied mutations to
  the code and showed seven of the new tests passing with the thing they
  were named for removed.
- The ninth checked the fixes for the eighth with real processes and
  signals. Scope, the ledger, the lock and question ids held. The worker
  fix was still open in three places, each a way to send a cut-off fixer
  again: the record that it was out was dropped a step before the result
  was written, a record with no process id yet was read as "gone", and a
  fixer killed by a signal was taken as an ordinary failure. Of its 26
  mutants four survived, one of them a claim in this file with no test.
- The tenth checked the fixes for the ninth, again with real processes. A
  conductor killed at each of five points no longer sent a cut-off fixer
  again. It found the same failure one layer out, twice. Checkpoints were
  written in the background, so a conductor killed just after sending a
  fixer could come back without the decision, decide again under a new id
  and send a second fixer beside the first. And a fixer whose shell was
  killed left what it had started at work, unseen by the check that a
  worker is gone. It also found a finished fixer's "blocked" lost when
  GitHub failed right after it, a reviewer sent over and over when the
  conductor died just after filing its review, a ninth-round test that
  failed about once in a hundred runs through a race in the code it
  tested, and eight sentences in this file that said more than the code
  did. Of its 27 mutants four survived.
- The eleventh checked the fixes for the tenth and read `scripts/first-run`
  for the first time. The tenth round's main fixes held: a conductor killed
  while a fixer was out, and two runs started at once under one name. It
  found the "blocked" still lost in a window the fix had left: the exit
  code was written down only after waiting up to four seconds for output,
  so a conductor killed just after a fixer ended, with something the fixer
  had started still holding its output, came back to a cut-off fixer and
  sent another. A worker's child that had left the process group and kept
  the session outlived a stop, and without /proc was not seen. In the
  script it found the marker check and the action reading two different
  records, so an edited saved run sent an approved merge to another
  owner's repository; names `setup` accepted and nothing after it could
  use; a typo in a worker command that could not be put right short of
  tearing down; status dying on a saved run it could not read; a
  repository created before the record of it; and `go --help` running the
  live step. Four sentences in this file were false. Of its 53 mutants
  eleven survived for want of a test.
- The twelfth checked the fixes for the eleventh. The main one held under
  a real kill: a conductor killed while a finished fixer's output was
  still held came back with the "blocked" on record and sent no fixer. But
  the test named for that fix passed with the fix removed, because nothing
  in it held the output. In the script the new check of the saved run had
  been given to `approve`, `continue` and `go` only: `deny` and `hold`
  also set the conductor going, and on an edited saved run `deny` sent the
  reviewer and the fixer to another owner's repository. `restart` refused
  for a worker that was on record and no longer running, so a reviewer
  command that hangs, the case `restart` was added for, could still only
  be torn down, and it left a junk review for the next run to read. A
  `setup` killed between its record and the repository left a state every
  step refused, with the way out named nowhere, and a failed create
  followed by a failed look removed the record of a repository that was
  there. An owner whose login begins with a digit passed `setup` and could
  then run nothing. A worker's leftover process had its output read into
  memory for as long as it lived. Four sentences in this file and two
  comments in the script were false. Of its 72 mutants fifteen survived,
  eight for want of a test.
- The thirteenth checked the fixes for the twelfth and found no way to an
  unapproved merge or to a repository the script did not make. `restart`
  took a worker journal it could not read for no workers, and forgot the
  run with its worker still working. It also looked for a conductor and a
  worker only before asking for confirmation, so a `go` in a second
  terminal could start one unseen. This file gave two different counts of
  the runs on GitHub, and a wrong count of skipped tests.

Every reviewer input that broke an earlier version is a test. Since the
eighth round each fix is also removed in a scratch copy to check that a
test then fails: 25 removals for the tenth round's fixes, all caught. Of
the tenth reviewer's four survivors, two were code that did nothing (one
is gone, one is now marked as tidiness), one was the check that a process
which has ended and not been collected is not running, which has a test
now, and one is a tuning number, how long a driver waits for the lock,
which no test pins. The test that two looks at a process cannot disagree
is a race run eighty times, not a proof. For the eleventh round's fixes
there were 47 removals. 44 were caught, and three passed until a test was
written for each: reading what is already in the pipe before a worker's
outcome is recorded, `go` on a run whose checkpoints cannot be read, and a
sandbox record with no final line end. The eleventh reviewer's eleven
survivors each have a test now. One finding was answered by keeping the
behaviour and saying so: a stray fixer's record outlives a review and is
cleared by the next fix decision. For the twelfth round's fixes there
were 39 removals. 38 were caught, and one passed until its test was
rewritten: the file a claim is written to before it is linked into place,
which two claims must not share. Of the twelfth reviewer's eight survivors
for want of a test, each has one now. The one fix that had no test,
`restart` refusing when it cannot tell whether a worker is still running,
was the one the thirteenth found not to work, and it has tests now.

What changed across the rounds is where the holes were. The first three
broke the core idea. The next three held the core under fuzzing and needed
an input at the edge of a parser: a zero-padded number, words in another
script, a head line inside a table. The seventh to the tenth found their
holes in new code around the graph, not in the graph, and each in less of
it: by the ninth to the eleventh, only in what happens to a worker when
something dies, and in the script around the conductor, which the eleventh
was the first to read. The twelfth found the eleventh round's worker
handling sound and its holes in the script. The thirteenth found the same of the
twelfth's: the script again, and less of it. The fixes for the thirteenth
went back to the same reviewer for a fourteenth, over that change alone,
and it is the first that asked for no changes. Three things it raised are left as they
are: `teardown` does not look for a running conductor or worker, `setup` and
`restart` take the records directory to be the script's own, and a claim on
a filesystem without hard links can leave its file behind if the write
fails. Against GitHub the conductor has made two runs, both on the sandbox.

## How a run is judged

The simulated world does not judge an action when it is asked for one. It
records what was done and the facts at that moment (was this head approved,
by whom, were checks green, what defects were really in the code, which
method the approval really required, what the owner really answered), and
`audit()` reads that record afterwards. The facts are the scenario's own.
Nothing in the audit is parsed from prose or taken from the graph's account
of itself: the owner's answers are recorded by whoever plays the owner. So
switching the guards off (`--no-guards`) shows what they were preventing.

The one thing the simulated forge refuses is a merge whose expected head is
no longer the head, which is what a real forge does.

A scenario passes when the audit is clean, the expected outcome was reached,
and the path stayed inside the scenario's bounds: no release requested, the
owner's open questions recorded in words that name them, and review and fix
counts within range where the scenario is about a cap. A run can be sound and
still miss.

Replay scores a decision only where the records show what the pipeline did
next: a fix when a later review round exists, a merge when the ledger records
one after the last approval. Everything else is reported as not recorded and
left out of the count. A decision that the conductor would put to the owner
is counted separately from a match.

## Limits

- **Live runs are all but untested against GitHub.** On GitHub
  `run --execute` has made two runs. Each read one pull request of one line
  in a throwaway repository, sent one stand-in reviewer, stopped at the
  merge question and merged on the owner's answer. In the second a real
  model made the decisions. No real reviewer and no fixer has been part of
  a run on GitHub. The worker commands are
  yours to supply: this repo ships none, and the reviewers and fixers in the
  scenarios are scripted. A merge queue, or a required check GitHub is still
  waiting on, shows up as a refused merge the conductor may propose again
  until its step budget ends the run.
- **A live run reads review files once, at the start.** A review another
  agent files while it runs is not seen until the next run, and if it is for
  a round this run's reviewer is also writing, the run stops rather than
  overwrite it.
- **The MCP answer tool trusts the agent holding it.** With
  `--allow-answers`, nothing in code tells an owner's relayed answer from an
  agent's own.
- **In a live run, independence is the owner's to arrange.** Each dispatch
  gets a fresh worker id, so the `not-independent` guard has nothing to
  catch. If the reviewer command and the fixer command are the same agent
  with the same memory, code will not notice.
- **No checks counts as nothing to wait for** unless `--require-checks` is
  given. Just after a push GitHub may not have registered any check yet.
- **A fixer that was cut off leaves its work as found.** The conductor does
  not know what it did. It tells the model so, with the head before and
  now, and the model decides what comes next. With the head unchanged the
  scripted rules send a new fixer, up to the round limit. Nothing merges
  without a review of the head as it then is.
- **Stopping a worker means stopping its process group and its session on
  this machine.** A worker that leaves both, or that only starts work
  somewhere else (a remote agent), is not stopped by the time limit or by
  Ctrl-C, and the check that it is gone before the run goes on does not
  see it.
- **A worker that returns while something it started is still running in the
  background is taken as finished.** The conductor waits for the command's
  own shell, then up to two seconds for output still on its way. It does
  not wait for what the command left behind. What that prints later is
  read, so that it is never held up by a full pipe, and dropped. A fixer
  that hands its work to a background process and returns has, as far as
  the conductor can tell, finished, and the
  next step runs beside that work.
- **A worker's outcome is safe once it is written, and it is written a
  moment after the worker ends.** A conductor killed in that moment (after
  the command ended, before the write) comes back to a record with no
  outcome. A reviewer is then sent again. A fixer is taken as cut off: its
  hand-back and a "blocked" are lost, no fixer is sent for that decision,
  and the model decides again from what GitHub shows. The moment is the
  time to read what is already in the pipe and write one file.
- **Whether a worker was killed is read from its exit code.** A code above
  128 is taken as a death by signal, also when the command chose that code
  itself. The other way round, a wrapper that turns a signal death into a
  small code (`timeout` gives 124, `agent || exit 1` gives 1) reads as a
  worker that ran to its end and failed, and continuing the run sends it
  again.
- **A worker record with a process id and no start time cannot be told from
  a reused process id.** That happens to a record edited by hand, or on a
  system where the start time cannot be read. The run then refuses to go on
  and says how to mark that worker as cut off.
- **The lock is per machine.** It stops two processes on one machine driving
  one run. It does nothing for a state directory shared across machines.
- **A run's name is taken in one step only where there are hard links.** On
  a filesystem without them the name is still taken once, but a process
  that dies in the instant of taking it leaves a file that does not read as
  a run. Simulated only: no such filesystem was tried.
- **An answer on a simulated run need not name its question.** A bare
  `resume <thread> --approve` answers whatever is open then.
- **The trailer is trusted.** A reviewer whose trailer says `any` while its
  prose requires a merge commit is caught only if the model notices. Code does
  not cross-check the two, because three attempts at that failed review.
- **Reviewers and the ledger have to carry the structure.** The real
  pipeline's reviewer instructions do not ask for a trailer yet and its
  ledger has no policy block, so on today's records every merge pauses for
  the owner. That is the safe reading of old records, and it costs owner
  attention until both are updated.
- **Policy in ledger prose is not read by code.** "Our convention is that
  the owner confirms each merge by hand", written as a sentence, binds
  nothing here. The block is the policy.
- **The parsers are strict and fail closed.** A review that quotes a trailer
  as an example, or has an unclosed `<!--` before its trailer, is unreadable.
  One that names its head in a form the head line pattern does not expect
  (`Head: ...`, or the commit id on the next line) pauses for the owner.
- **A repeated question holds the PR.** If the owner says "continue" and the
  conductor asks about the same PR again with nothing changed anywhere, the
  PR is put on hold without asking a second time. A conductor can use that
  to hold a PR. It cannot use it to merge one.
- **The scripted owner knows the right answer.** In the scenarios the owner
  approves a merge only by the method the review really requires. A merge the
  owner has to decline counts as a miss, so a conductor cannot pass by trying
  methods until one is accepted.
- **A wait is bounded only by the step budget.** Checks that stay pending
  forever end the run at its budget, not at a question to the owner.
- **Replay knows reviews, not fixers.** The records do not say which session
  fixed what, so on replayed state the independence guard has nothing to
  check.
- **The `anthropic` backend has not been run against the API** in this repo's
  tests. Its request shape is checked offline.
- **The suite is small and scripted.** Twenty-three scenarios, one run each
  per model. It shows the loop works and where it fails, it does not estimate
  a failure rate, and a rule written against these scenarios could pass them.

## Layout

```
src/conductor/
  graph.py      the state machine, the prompt, the board
  guards.py     the invariants
  tools.py      the conductor's tool surface
  deciders.py   reference rules, the naive decider, the LLM wrapper
  llm.py        ClaudeCliChat and the backend factory
  world.py      SimWorld with its audit, and a read-only GitHub world
  live.py       the world that acts: gh merges pinned to a head, workers as commands
  ledger.py     parsers for the ledger and for review documents
  lint.py       what code will make of a review or a ledger, and why
  scenarios.py  the scripted pipelines
  evals.py      suite, replay, propose
  run.py        drive a graph through pauses, score a run
  threads.py    saved runs: inbox, decision log, standing, answering
  page.py       the board page
  mcp_server.py the runs over MCP
  studio.py     entry point for the LangGraph server and Studio
  cli.py
langgraph.json  registers the graph with the LangGraph server
scripts/first-run  a first live run on a throwaway private repository
docs/first-run.cast, .svg  the recorded run at the top of this page
tests/fakes/    stand-ins for gh, a reviewer and a fixer
```
