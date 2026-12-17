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
| `method` | a method other than the one the verdict line requires, or one the review rules out |
| `conditions` | merging a conditional approval without saying how each condition is met |
| `owner-declined` | proposing again a merge the owner just declined |
| `nothing-to-fix`, `unreviewed-fix`, `unreadable-review` | a fixer with no reviewed request for changes to work from |
| `fixer-blocked` | sending another fixer after one stopped for an owner decision |
| `review-shopping` | asking for a second opinion on the same commits |
| `round-cap` | more reviews or fixes than the limit, without the owner |
| `not finished` | ending the run with work still open |

The guards block what the records show to be wrong, and anything a merge
depends on that the records do not show at all. A second function decides
when an allowed merge still pauses for the owner, because it rests on
something code cannot settle:

- the repo has no recorded merge convention,
- the method departs from the convention and the verdict line does not itself
  require it,
- the review mentions another method in a way that could not be read,
- the approval carries a condition beyond a merge method,
- the approving review still lists blocking items,
- the ledger has a policy line that could not be read.

A release request always pauses for the owner.

### Reading prose

Reviews and the ledger are written for people, so every reading of them can
be wrong. The parser is built so that a wrong reading can only make the
conductor more careful. The verdict is taken from the first line or not at
all. A merge method counts as *required* only when the verdict line states it
in a plain form with nothing negated, which is the one reading that lets a
merge depart from convention without the owner. Every other mention of a
method becomes a hint (ask the owner) or a forbidden method (block it).

## Try it

```sh
uv sync
uv run pytest                                   # 160 tests, no model calls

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
- **Guards read prose through a parser.** The verdict, the reviewed head and
  what a review says about the merge method are parsed from text. The parser
  fails toward asking the owner, but a requirement that names no method at
  all is invisible to it: only the model can catch that, by reading the review
  and departing from convention, which then goes to the owner. The
  `method_implied` scenario is that case. A machine-readable trailer in the
  reviewer's output would close it.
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
