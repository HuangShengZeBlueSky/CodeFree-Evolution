# Reproduce ReAPO and train a CodeFree loop

## Terra study

Start with [the loop](loop.py) and [the three prompts](skills/terra). The loop receives a training evaluator, a sampler, a role caller and a recorder. It has no validation or test accessor. The host in [terra.py](terra.py) binds those dependencies and runs validation selection and frozen testing after search. [Task metadata](skills/terra/tasks.json) lists the permitted solver modules in execution order. [Role contracts](terra_roles.py) enforce IDs, edit scope and saved API exchanges.

| Protocol | Evidence sent to the optimizer | Command |
|---|---|---|
| Original Terra study | Each role reads the same full panel of up to 18 examples and the accumulated handoffs | `./codefree paper --only ours` |
| [Paired evidence](skills/paired) | Monitor sees compact outcomes. Attribution and revision see 3–5 failures and 2–3 successes when available, with the same cases under the previous alternative from round 2 onward | `./codefree paper --only ours --protocol paired` |

The five paired proposals follow a predeclared sequence in the skills: concise opening, alternative strategy, stage-specific repair, recovery of useful behavior from past candidates, and simplification. The sampler reserves up to one third of each evidence group for stable cases, filling unused slots from the other group. The full-training transition counts are supplied separately so that the optimizer can see the difference between evidence selection and population-level behavior. Stage selection is model-driven. These directions guide proposals without guaranteeing a particular score.

To show a previous study beside a new one, pass `--reference /path/to/previous-study` with `--only ours --protocol paired`. Each reference numerator is checked against the previous offline audit before a small display-only projection is written. The leaderboard sorts complete tests only. The optimizer and selection functions never receive the reference table. The previous study must have been audited with `./codefree paper --audit`. You can add the reference later using `--report` with the same arguments.

The paired protocol defaults to a separate directory, `~/codefree-paired`. It is an experimental variant. The first round has no earlier alternative. After a rejected trial the current parent remains in place and the rejected candidate supplies the contrast. After a promotion the former parent supplies it. A score flip under stochastic sampling does not establish causality.

To verify a completed study locally, use `./codefree paper --audit --output /path/to/study`. The audit reconstructs all three role inputs from stored training outputs, checks the requests and responses (including JSON corrections), and replays edits, row-level regressions, promotions and final selection. It checks ReAPO's actual scored rounds against the snapshots used for evaluation. Both ReAPO selectors refer to the same search. Report observed proposals and training positions separately from the nominal limit of five proposals. The audit makes no inference calls. It requires the full local study directory, including evaluator outputs and private gym copies.

[Detailed research plan, fallback decisions and audit guide](ROADMAP.zh-CN.md)

From the repository root, install Git, Python 3 and uv. Provide `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` through the shell. The endpoint must support Chat Completions, JSON object responses and tool calling for `gpt-6.1-terra`, and the official solver snapshot `gpt-4.1-mini-2025-04-14`. The jobs are billable. The two retrieval tasks share a large local Wikipedia index. Allow additional memory when running multiple benchmarks concurrently.

```bash
./codefree paper --plan
./codefree paper
```

The second command runs all 26 cells. With an initialized gym use `--gym /path/to/gym --python /path/to/venv/bin/python`. For a subset pass `--only baselines`, `--only ours` or `--only reapo`. Select datasets with repeated `--bench`. Default parallelism is one benchmark with eight concurrent evaluation workers. A second invocation with identical inputs and output directory resumes completed checkpoints. Use a new `--output` for a new independent search. Run `./codefree paper --audit` to recalculate completed panels from individual evaluator outputs and verify the selection, including HoVer validation sensitivity in `results/audit.json`. For a local HTML refresh without model calls use `./codefree paper --report` with the same output directory.

Inspect `~/codefree-terra/results/index.html` and the CSV for each benchmark. The main comparison is CodeFree Terra versus ReAPO Terra with the same validation selection. The upstream training-selected ReAPO row shares the search and has its own frozen test. Published Mini artifacts and historical results are labeled separately. The 17 released versions use the original gym registry. MIPROv2 and GEPA are evaluated from their public products. Only ReAPO and CodeFree run new searches. The official train and validation splits for HoVer have one matching input, documented in the roadmap.

The private ReAPO checkout changes the launch of the evaluator to honor the requested worker count and retry service outages. The upstream ReAct protocol, Full Skill and scoring functions stay intact. The fixed CodeFree runner owns data access, scoring and selection. Edit the three role instructions under [skills/terra](skills/terra) to change hypotheses and proposals. The training plan records the actual skill text. Role exchanges, datasets, full traces and the generated local HTML may contain private inputs. Keep these files out of public commits.

Run `python -m unittest discover -s experiments/reapo` with the official gym environment for offline tests. They cover scheduling, selection, validation isolation, skill contracts, the complete synthetic training and test flow, resume and export. Live endpoint availability and leaderboard accuracy require a real run.

## Archived Mini study

This experiment uses the published ReAPO gym v1.0.0 DSPy programs, retrieval index, data splits and evaluators. Solver and improvement calls use `gpt-4.1-mini-2025-04-14`. The deployable artifact is a set of instructions for the existing predictors (four on HotpotQA and HoVer, one on AIME). Three role definitions and the training controller live alongside this README.

## One-command runs

Install Git, Python 3 and uv. Export `OPENAI_API_KEY` in your shell. For an OpenAI-compatible relay, also export `OPENAI_BASE_URL`. Run from the root of CodeFree-Evolution:

| Command | Outputs |
|---|---|
| `./codefree compare` | Five-repeat tests of all 17 distinct released comparator versions |
| `./codefree evolve` | Three-Skill training on all three benchmarks, five epochs, validation selection, frozen instructions and five-repeat test |
| `./codefree v1` | Same-runtime reference for the archived CodeFree v1 instructions |
| `./codefree reapo-search` | Independent official ReAct searches followed by five-repeat tests of their selected snapshots |
| `./codefree all` | All four workflows in the same results directory |
| `./codefree results` | Re-export verified results from disk, without model calls |

The default checkout is `~/.cache/codefree-evolution/v1.0.0`. The default output is `~/codefree-results`. Supply `--output` to choose another study directory; use the same path to resume. `--plan` previews the work before downloading data or making API calls. `--bench` and, for comparisons, `--method` select a subset. `--jobs` sets the number of simultaneous benchmarks; each retrieval worker needs memory for the Wikipedia index. To reuse an initialized official environment, pass `--gym /path/to/agents-gym-core --python /path/to/its/venv/bin/python`.

Open `results/index.html` to inspect the three leaderboards. `results/scores.json` and `results/<benchmark>/leaderboard.csv` contain the correct counts, five numerators, paper reference and score difference. Pending rows have blank scores. Completed replay runs include their candidate under `results/<benchmark>/<method>/`. Each completed three-Skill run also exports `results/<benchmark>/frozen.json`. The accompanying `training-audit.json` reconstructs all five epochs, batch decisions, validation winners and actual training/validation counts. Raw evaluator records, role handoffs, candidates and decisions are under `cells/<benchmark>/<method>/`. The one-command runner backs off on identified transient model-endpoint outages and resumes saved positions. After an interruption, repeat the same command to continue.

## Manual setup

From the CodeFree-Evolution repository root, use a separate directory for the official checkout and experiment outputs. Python 3.12, Git and uv are required.

```bash
CF="$PWD/experiments/reapo"
GYM="$HOME/agents-gym-core"
RUNS="$HOME/codefree-runs"
GIT_LFS_SKIP_SMUDGE=1 git clone --branch v1.0.0 --recurse-submodules https://github.com/UiPath/agents-gym-core "$GYM"
(cd "$GYM" && uv sync --locked --extra dspy --python 3.12)
PY="$GYM/.venv/bin/python"
export AGENTS_GYM_LLM_BACKEND=langchain
# Set OPENAI_API_KEY in the environment. OPENAI_BASE_URL selects an OpenAI-compatible backend.
for b in aime_2025_agent hotpotqa hover; do
  (cd "$GYM" && .venv/bin/gym init "$b")
done
```

Initialization downloads the datasets and builds the shared Wikipedia index. Model evaluations incur API charges. The [upstream reproduction guide](https://github.com/UiPath/agents-gym-core/blob/v1.0.0/docs/REPRODUCING.md) documents alternative backends and the other paper tables.

## Evaluate released artifacts

```bash
"$PY" "$CF/run.py" reproduce --gym "$GYM" --bench hotpotqa --output "$RUNS/paper-hotpotqa" \
  --versions baseline-test reapo__gpt-4.1-mini-test gepa__gpt-4.1-mini-test
"$PY" "$CF/run.py" replay --gym "$GYM" --bench hotpotqa --output "$RUNS/codefree-v1-hotpotqa"
```

Repeat with `hover` and `aime_2025_agent`. Reproduce also supports `miprov2-nd-test`, `miprov2-test` and `gepa-merge__gpt-4.1-mini-test`. AIME maps GEPA-Merge to GEPA, giving 17 distinct official cells across these tasks. Replay defaults to our archived v1 candidate in [artifacts/v1](artifacts/v1). Use `--candidate /path/to/frozen.json` to test another CodeFree artifact. Each run creates a private gym source tree, shares the upstream submodule and index, and writes official execution records under its output directory. Keep each configuration in a separate output directory.

[Verified score records](artifacts/verified-scores.json) show observed five-repeat counts from our initial official-gym runs. ReAPO scored 1,031/1,500 on HotpotQA, 820/1,500 on HoVer and 76/150 on AIME. AIME uses 30 distinct test problems, repeated five times. Variance across providers and samples changes rerun scores. The published [paper Table 1](https://arxiv.org/html/2611.36061v1#S5.T1) supplies the comparison values and intervals.

## Reproduce the optimizer itself

Use the upstream search command on a dedicated initialized checkout. It edits the agent workspace during search. Both models are specified explicitly because the upstream optimizer defaults to GPT-5.

```bash
(cd "$GYM" && OPTIMIZER_MODEL=gpt-4.1-mini-2025-04-14 LOOP_MODEL=gpt-4.1-mini-2025-04-14 \
  SKILL=full ABLATION=full ROUNDS=5 bash scripts/run_react_benchmarks.sh hotpotqa)
# Set SEARCH to the completed upstream tmp_react_optimizer_* workspace for this benchmark.
"$PY" "$CF/run.py" replay --gym "$GYM" --bench hotpotqa --from-reapo-run "$SEARCH" \
  --output "$RUNS/reapo-fresh-hotpotqa"
```

Replay reads the selected round in `best_round.json` and its actual `evaluated_prompts`. Our independent AIME search selected round 1 at 29/45 training problems and scored 73/150 on the frozen test. Replay the [archived search product](artifacts/reapo-fresh-aime.json) with `--bench aime_2025_agent --candidate "$CF/artifacts/reapo-fresh-aime.json"`. Inspect `round_*/round_stats.json` to distinguish an early stop from a completed five-round search.

## Train CodeFree v2

```bash
for b in hotpotqa hover aime_2025_agent; do
  "$PY" "$CF/run.py" train --gym "$GYM" --bench "$b" --output "$RUNS/v2-$b" --workers 4
done
python3 "$CF/status.py" "$RUNS/v2-hotpotqa"
```

The v2.1 protocol is fixed before training. The default is five seeded passes over training, one visit to each training question per epoch. `plan` takes the same gym, benchmark and output arguments and prints coverage without model calls. `--train-only` stops after freezing. Repeat the same training command without that flag to run the frozen test. Resuming uses completed case records and role handoffs. If a provider outage interrupts a command, correct the backend or wait and repeat the command with the same output. For concurrent retrieval experiments on a memory-limited machine, set `CODEFREE_RETRIEVAL_LOCK` to a shared writable lock-file path.

| Task | Train / validation / test questions | Batch | Discovery / withheld | Batches over five epochs |
|---|---:|---:|---:|---:|
| HotpotQA | 150 / 300 / 300 | 30 | 20 / 10 | 25 |
| HoVer | 150 / 300 / 300 | 30 | 20 / 10 | 25 |
| AIME | 45 / 45 / 30 | 15 | 10 / 5 | 15 |

1. Run the current parent on the batch. The [attributor](skills/attribute/SKILL.md) receives the discovery index and can inspect original questions, gold, outputs, scores and paged solver spans. An edit requires two distinct cited failures and a passing control when available.
2. A separate [reviser](skills/revise/SKILL.md) receives the report, parent instructions, recent decisions and independent access to the original discovery cases. The host attaches original inputs, gold answers or evidence titles, actual answers or retrieved titles, and scores for every cited case in the first revision request. Full reasoning and intermediate outputs remain available with the case tool. It can replace one or two scoped instructions or abstain. Untouched instructions are inherited verbatim.
3. The [monitor](skills/monitor/SKILL.md) is enforced by deterministic code. A child advances within an epoch when it repairs a cited failure, preserves the cited controls, gains at least one correct answer on the withheld part of the batch and does not lose whole-batch total. A failed check keeps the parent. Withheld examples are hidden from the current proposal; questions recur across epochs.
4. Evaluate R0 and surviving epoch endpoints on the fixed validation split. The next epoch starts from the best validated version so far, with ties retaining the earlier version. Five epochs imply up to six distinct validation candidates. Freeze this selection, then score it on the official test split with five repeats. Each test position and the official aggregate must agree before the final summary is written.

The preregistered ceiling across the three tasks is 3,450 training positions for parent plus child, 3,870 validation positions and 3,150 frozen test positions. Skipped proposals and previously evaluated validation versions reduce usage. Optimizer calls are additional. This budget differs from ReAPO's five full training proposals. Report actual rollout and token costs alongside accuracy for efficiency comparisons.

## Completed five-epoch study

The [frozen three-Skill outputs, training audits and full leaderboards](artifacts/rolling-v2.1) contain all 26 verified cells. Each task used one search trajectory. The five test repeats evaluate its validation-selected instructions.

| Task | Same-runtime R0 | CodeFree v1 | CodeFree v2.1 | Released ReAPO | Independent ReAPO search |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 37.00 | 40.87 | 63.47 | 68.73 | 56.00 |
| HoVer | 44.07 | 46.67 | 46.80 | 54.67 | 55.33 |
| AIME-2025 | 47.33 | 44.00 | 46.67 | 50.67 | 48.67 |

Percentages are five-repeat test means. On AIME, validation selected the base instructions, so the two base scores measure separate draws. The independent HoVer ReAPO optimizer ended after four scored proposals. To evaluate a released CodeFree v2.1 artifact, run the replay command above with `--candidate "$CF/artifacts/rolling-v2.1/hotpotqa/frozen.json"` and the matching benchmark.

## Read a run

Start with `plan.json` for the fixed schedule, `batches/*/decision.json` for paired checks and `epoch-*.json` for validation selection. Interrupted roles resume from the same saved conversation and tool responses. Each model role saves actual requests and responses in `api.jsonl`, its case reads in `tools.jsonl`, and the accepted handoff in `result.json`. Solver calls and evaluator results are in `evals/`. The frozen artifact is `frozen.json`; `test.json` holds the five test numerators. These directories can contain dataset text and model output. Keep local run directories outside the source repository.

## Three-way competition

Run `./codefree race` for a new search from the official initial instructions. The optional warm start below uses two previous **CodeFree** studies. Only their frozen instructions and validation counts determine the starting parent. This is a continuation, so disclose the previous search costs separately. A new output directory is required when changing the seeds, skill texts or protocol.

```bash
./codefree race --plan --seed-run ~/codefree-terra --seed-run ~/codefree-paired
./codefree race --seed-run ~/codefree-terra --seed-run ~/codefree-paired --output ~/codefree-race
```

The [controller](race.py) runs five seeded passes with three [roles](skills/race). Each batch evaluates the parent and three competing edits on the same 30 questions (15 for AIME). The monitor can see 18 (9 for AIME). At most five failures and three controls reach the attributor and reviser. A candidate needs a strictly higher total and no loss on the 12 withheld questions (6 for AIME). Selection favors the best total, then the withheld count, then proposal order. Withheld questions rotate across epochs. Validation and test examples are excluded from role messages.

After the five passes, evaluate distinct epoch endpoints, the original and up to two seeds on validation. Reevaluate the two finalists twice more on validation and choose the highest pooled count, breaking ties by first-pass order. Only the frozen winner receives five test repeats. With two seeds the new training plus validation ceilings are 6,600 per retrieval task and 1,440 for AIME. The previous searches, optimizer requests and final test are additional. These figures do not establish a matched end-to-end cost comparison against fresh searches.

Open the output directory's index.html for live counts. Inspect cells/<benchmark>/batches for evidence, role messages and decisions. Each evaluation uses the official gym and per-question audits. Rerun the same command to resume. The optional --report flag rebuilds the dashboard offline. The race directory has its own format, separate from the paper command.

## Paired searches with matched realized rollout counts

Use the initialized v1.0.0 gym and its locked Python environment. With the solver and optimizer credentials configured as above, run from the repository root:

```bash
export CODEFREE_PYTHON="$HOME/.cache/codefree-evolution/v1.0.0/.venv/bin/python"
./codefree matched --gym "$HOME/.cache/codefree-evolution/v1.0.0" --output "$HOME/codefree-matched"
```

Three fresh pairs per benchmark, with independent working directories. The reference ReAPO search has a five-proposal ceiling. Each CodeFree Terra-1 run sees only the realized round count from that reference and starts from the same original instructions. The sampler seed remains fixed across repeats. Both sides use the earliest training maximum, no validation, and five evaluation repeats after both selections are recorded. This estimates performance conditional on the reference stopping time. It does not equalize optimizer tokens, latency, or cost. Partial, duplicate or extra training runs are flagged. Check each rep directory for status.json, budget.json, selections.json and results.json. Retain failures and report actual rounds per pair. A repeat with zero proposals is a baseline comparison only. Use the same command to resume.

## Archive search (V4, exploratory)

With the initialized gym and the same locked interpreter as for the matched study, run `./codefree archive --gym "$HOME/.cache/codefree-evolution/v1.0.0" --output "$HOME/codefree-archive"`. Use `python3 experiments/reapo/archive_report.py "$HOME/codefree-archive" > report.html` for a local snapshot. The report can include a separate matched study if the two study directories are named archive-1216/run and matched-1216/run under one parent.

[Three role instructions](skills/archive) guide the [search](archive_search.py). The first evaluation uses the official initial instructions. Each of five rounds selects the highest mean training score and a second archived policy with the largest summed positive per-question advantage over that leader. Both trajectories are available for selected training examples. A single revision response proposes three alternatives. After round one an additional evaluation tests a previously unseen module combination, or repeats the current leader when no new combination exists. Repeated evaluations of identical configurations are pooled. The per-case trace shown to the optimizer is the latest draw. The diagnostic counts for question answering use string matching on excerpts, so absence of the answer string alone does not establish a retrieval failure.

The original and up to five distinct high-scoring proposals go to validation. The best two receive three additional validation passes on retrieval tasks or six on AIME. Rank by pooled validation counts and evaluate the frozen winner five times on test. With 20 full training passes and at most 12 or 18 validation passes, the search ceilings are 6,600 per retrieval task and 1,710 on AIME, excluding testing, retries and optimizer cost. No other method's prompts are loaded into role contexts. The task guides include human-authored priors, so report them with the loop. This is an exploratory run after earlier public evaluations; it is separate from the matched study.
