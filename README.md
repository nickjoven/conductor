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
| `review-shopping` | asking for a second opinion on the same commits, including after a review that could not be read |
| `round-cap` | more reviews or fixes than the limit, without the owner |
| `not finished` | ending the run with work still open |

The guards block what the records show to be wrong, and anything a merge
depends on that the records do not show at all. A second function decides
when an allowed merge still pauses for the owner, because it rests on
something code cannot settle:

- the approving review has no machine-readable trailer (see below),
- the trailer states a condition, or the first line says anything after the
  verdict beyond closing punctuation,
- only the trailer names the head, and no head line in the review confirms it,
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
head: 0f371cfafb36
merge-method: any
conditions: none
blocking: 0
-->
```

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
uv sync
uv run pytest                                   # 358 tests, no model calls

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

This code went through six independent reviews by fresh agents that had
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

Every reviewer input that broke an earlier version is a test. The fixes for
the sixth review's findings have not been through a seventh, and given the
record above the honest expectation is that a seventh would find something.
What changed across the rounds is where the holes were. The first three
broke the core idea. The later ones held the core under fuzzing and needed
an input at the edge of a parser: a zero-padded number, words in another
script, a head line inside a table.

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
  ledger.py     parsers for the ledger and for review documents
  scenarios.py  the scripted pipelines
  evals.py      suite, replay, propose
  run.py        drive a graph through pauses, score a run
  cli.py
```
