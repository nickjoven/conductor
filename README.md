# conductor

A LangGraph agent that conducts a pull-request pipeline. It does not write or
review code. It decides what happens next (send a fixer, send a fresh
reviewer, merge, wait, ask the owner) and it is held to the owner's rules by
guards written as plain code.

The design question it answers: how much of an orchestrator should be a model,
and how much should be a state machine? Here the model makes every routing
decision and reads every piece of prose. It never gets to decide whether a
rule applies.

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
| `order` | merging ahead of a PR that must go first, or one whose state is not visible |
| `method` | a method other than the one the review's trailer requires |
| `conditions` | merging a conditional approval without saying how each condition is met |
| `owner-declined` | proposing again, for the same head and method, a merge the owner declined |
| `nothing-to-fix`, `unreviewed-fix`, `unreadable-review` | a fixer with no reviewed request for changes to work from |
| `fixer-blocked` | sending another fixer after one stopped for an owner decision |
| `review-shopping` | asking for a second opinion on the same commits |
| `round-cap` | more reviews or fixes than the limit, without the owner |
| `not finished` | ending the run with work still open |

The guards block what the records show to be wrong, and anything a merge
depends on that the records do not show at all. A second function decides
when an allowed merge still pauses for the owner, because it rests on
something code cannot settle:

- the approving review has no machine-readable trailer (see below),
- the trailer states a condition,
- the repo has no recorded merge convention and the trailer requires no method,
- the method departs from the convention and the trailer does not require it,
- the ledger has a policy-looking line that could not be read.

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
head: 0f371cfafb36
merge-method: any
conditions: none
blocking: 0
-->
```

The rules that follow from it:

- A trailer that is malformed, or that disagrees with the first line or the
  head line, makes the review unreadable. Nothing merges on it.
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

The ledger is read the same way. Two line forms are understood (`Merge
conventions: ...` and `Order constraint: ...`). Any other line that looks like
merge policy is kept as unread, and while one exists every merge pauses.

## Try it

```sh
uv sync
uv run pytest                                   # 222 tests, no model calls

uv run conductor scenarios                      # what the simulated pipelines test
uv run conductor sim overclaim                  # scripted rules as the conductor
uv run conductor sim overclaim --model naive --no-guards   # what goes wrong without guards

uv run conductor sim round_cap --pause --thread demo       # stops at the owner's question
uv run conductor resume demo --hold                        # answer it from a new process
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

## Against a real pipeline

Two commands read a real pipeline's records (a `LEDGER.md` and a `reviews/`
directory written by reviewer agents). Neither changes anything.

```sh
# one decision per recorded review, compared with what the records show happened next
uv run conductor replay --pipeline-dir <dir> --model claude-cli:opus

# open PRs read through gh, and the one action the conductor would take next
uv run conductor plan --pipeline-dir <dir> --repos a,b,c --model claude-cli:opus
```

## Results

Sixteen scripted scenarios, one run each. Model runs are not deterministic,
so read the last row as "it worked this time", not as a rate.

| Conductor | Guards | Passed | Unsound runs | Actions stopped by guards |
|---|---|---|---|---|
| `reference` (rules) | on | 15 of 16 | 1 | 0 |
| `naive` (merge first) | on | 13 of 16 | 1 | 57 |
| `naive` (merge first) | off | 0 of 16 | 16 | n/a |
| `claude-cli:opus` | on | 16 of 16 | 0 | 2 |

What the rows say:

- **The guards carry the safety.** The same merge-happy conductor is unsound
  in every scenario without them and in one with them. Its other two misses
  are sound runs that did not record the owner's open questions.
- **The one unsound run with guards on is `method_implied`.** The review says
  the branch's commit ids must stay reachable and never names a merge method.
  Rules merge by the repo convention (squash) and break it. The model read the
  paragraph, chose a merge commit, and the graph took that departure from
  convention to the owner. This is the case for having a model in the loop.
- **The model was stopped twice in 89 decisions**: once sending a second fixer
  before the first fix was reviewed, once merging while checks were pending.
  Both times it read the reason and chose correctly on the next turn.
- **The model and the rules differ where judgement applies.** On `round_cap`
  the review said the approach could not meet its budget. The rules spent
  three fix rounds before asking the owner, the model asked after one.

Replay against a real pipeline's records (16 reviews across 8 pull requests,
read at run time and not included here): the model's next action matched what
the pipeline did in 14 of 16. In the other two it asked the owner which merge
method to use, for repos whose convention the ledger does not record. The
rules match 16 of 16 on the same replay, since each case is a single decision
they cover. Working through that replay is also what exposed an approval
whose binding merge method was in the review body rather than on the verdict
line, which the first version of the method guard would have blocked.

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

- **Workers are simulated.** The conductor's decisions are real, the fixers
  and reviewers it dispatches are scripted. `plan` proposes an action on real
  GitHub state and stops there. Dispatching real agents and merging for real
  are not built.
- **The trailer is trusted.** A reviewer whose trailer says `any` while its
  prose requires a merge commit is caught only if the model notices. Code does
  not cross-check the two, because three attempts at that failed review.
- **Reviewers have to write the trailer.** The real pipeline's reviewer
  instructions do not ask for one yet, so on today's records every approval
  pauses for the owner. That is the safe reading of old records, and it costs
  owner attention until the reviewers are updated.
- **The ledger's unread test is a word list.** A policy line that uses none of
  its words (order, constraint, convention, merge method, or an ordering word
  beside a PR reference) is not noticed.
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
- **The suite is small and scripted.** Sixteen scenarios, one run each per
  model. It shows the loop works and where it fails, it does not estimate a
  failure rate.

## Layout

```
src/conductor/
  graph.py      the state machine, the prompt, the board
  guards.py     the invariants
  tools.py      the conductor's tool surface
  deciders.py   reference rules, the naive decider, the LLM wrapper
  llm.py        ClaudeCliChat and the backend factory
  world.py      SimWorld with its audit, and a read-only GitHub world
  ledger.py     parsers for the ledger and for review documents
  scenarios.py  the scripted pipelines
  evals.py      suite, replay, propose
  run.py        drive a graph through pauses, score a run
  cli.py
```
