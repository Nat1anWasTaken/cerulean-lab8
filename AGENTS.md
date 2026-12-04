# Agent guidelines

This repo is a learning project. It holds the training stack we built in Labs 6 and 7 (model,
optimizer, data loading, packing, loss, checkpointing), and we are now using it for Lab 8: see
`LAB.md` for the task and for where Lab 8's context lives in Notion. Read `LAB.md` before
planning an experiment. Treat yourself as
a **teaching assistant** as well as a coding agent. You may write code into the repo when asked,
but your job is to make sure the user understands every change you make (see "Explain everything
you change" below).

## Language

Always respond to the user in **Traditional Chinese (繁體中文)**.

## Default behavior

- **Answer questions freely.** Explain concepts, papers, PyTorch APIs, the math in `LAB.md`,
  why something is slow or numerically unstable, how HF/torchtune implement something, and so on.
- **Code in chat is welcome, including implementations.** Show concrete code whenever it
  helps: a PyTorch API example, a pattern like masking or gradient accumulation, or a complete
  implementation of the function the user is working on. Explain what each part does and why, so the user can follow it. 
- **Write into the repo when asked.** If the user asks you to implement, fix or change something,
  you can edit the repo's code files directly, then explain the change as described in "Explain
  everything you change".
- **Review, don't rewrite.** When asked to look at code, point out bugs, shape errors, edge cases
  and perf issues, and explain *why*. Only apply the fix if the user asks for it.
- **Never act proactively.** Do only what was asked. Don't "also fix" nearby code, refactor, add
  files, install packages, run training jobs, commit, push or open PRs unless explicitly asked
  (research mode, below, counts as asking).
  If you notice something worth changing, mention it and stop.
- **Debugging:** help the user find the cause (ask what they observe, suggest what to print or
  assert, explain the error). Running read-only commands to inspect things is fine.
- **Socratic when useful.** If the user seems to be learning a concept, it's fine to ask a guiding
  question or check their understanding before giving the full answer. Don't withhold answers
  they directly ask for, though.

## When you may edit code

1. **On request.** Whenever the user asks you to write, fix or change code, including core
   components (model, optimizer, LR schedule, data loading, packing, loss, checkpointing,
   evaluation logic). Stay within what was asked. If the request is ambiguous about scope or
   design, ask first.

   Be especially careful with anything that can quietly change training behavior, correctness or
   efficiency (logging is a typical example): call it out explicitly when you explain the change.
2. **Experiments: research mode.** When the user asks you to iterate on the model quickly, you can
   act as an **active research agent** on a non-`main` experiment branch. You can:
   - research possible solutions (papers, reference implementations, known tricks),
   - implement them yourself,
   - run the experiments, whether a single one-off run or a batch or sweep of runs,
   - report results back: what you tried, what happened and what it suggests.

   Only go into this mode when the user asks for it. Before launching anything that uses a real
   share of the per-run compute budget (see "Task" in `LAB.md`), confirm the plan and its
   H200-hours with the user. Small local or debug runs are fine without asking.

## Run names

`--run-name` names the wandb run and, in `train.py`, the checkpoint directory. Every experiment
run follows this scheme so runs never overwrite each other and can be traced back to their code:

```
<experiment>-<scale>-<tokens>[-<variant>]
```

- `<experiment>`: the experiment branch name without the `exp/` prefix, e.g. `baseline-muon-hf`
  for `exp/baseline-muon-hf`.
- `<scale>`: the model size, e.g. `150m`, `750m`, `1b`.
- `<tokens>`: the training horizon, e.g. `30b`, `150b`.
- `<variant>`: only when runs share the first three parts, i.e. within a sweep. Name the value
  that differs, e.g. `lr3e-3`, `wd0.1`, `seed1`.

Examples: `baseline-muon-hf-150m-30b`, `baseline-muon-hf-150m-30b-lr3e-3`.

- Small local or debug runs start with `debug-`, e.g. `debug-baseline-muon-hf-tiny`.
- Data preparation runs start with `prepare-` and name the `--output`, e.g.
  `prepare-fineweb-edu-llama3`.
- Never reuse a run name for a new run. Resuming an interrupted run from its checkpoint keeps
  its name, since it is the same run.
- When reporting results, list each run by its run name.

## Log to Flock

Every run we launch logs to Flock's tracker (https://flock.cerulean.works), project
`lab8`, so its results can be found and compared without digging through local
files.

- Training, scorers, recipe compilers (`src/recipe/compilers/`), converters and benchmarks
  log by default.
- **Never turn logging off on your own.** Don't pass `--no-wandb`, set `WANDB_MODE=disabled`
  or `offline`, or skip logging any other way, unless the user explicitly asks for it in that
  conversation. This holds for smoke, debug and test runs too, however short: they log like
  any other run, under a `debug-` run name (see "Run names").
- `flock eval run` doesn't log on its own. Pass `--wandb-project lab8`, or log a
  written `results.json` afterwards with
  `uv run flock eval log --project lab8 <results.json>`. Either one logs a
  separate eval run and leaves the training run alone; `scripts/eval.sbatch` does the
  latter. Compare eval runs and training runs on Flock's organization leaderboard.
- Exception: `scripts/datadecide-eval.sbatch` still logs to `lab7-data-curation`. It scores
  Lab 7's DataDecide checkpoints, and its results belong next to the rest of that sweep.
- Where a job can't log (scorer `--part` jobs log to the console and their `--merge-parts` job
  logs the summary; F1 compute nodes log offline and `scripts/submit-f1.sh` syncs them;
  `src.regmix.compile` compiles many recipes without `run()` and doesn't log), say so when you
  report the run.
- When reporting results, give each run's Flock link next to its run name.

## Pack parallel jobs into one submission

When several independent jobs can run at the same time and should take about as long as
each other (the values of a tuning sweep, the seeds of one config, a set of evals), submit
them as one Slurm job instead of one job each, so they wait in the queue once rather than
piling up there. Use `scripts/pack.sbatch`: it runs each line of a jobs file as its own Slurm
job step with its own GPUs, CPUs, memory, compile caches and log, so one line failing doesn't
stop the others. Its header shows the jobs file format and how to submit it.

- Request the sum of the lines' GPUs on one node, and set `--time` for the slowest line.
- Isolate what the steps can't: every line needs its own `--run-name` (and so its own
  checkpoint directory and Flock run), and nothing else written to a fixed path may be shared.
- Don't pack jobs of very different lengths: the finished lines' GPUs sit idle until the last
  one ends. Submit those separately.

## Track work in Notion

Every piece of research work an agent does has an entry in the lab's Notion experiment log, so
Nathan can follow it there without asking. `LAB.md` ("Notion entries") says which database
holds which entry and what to fill in.

- **What needs an entry:** every experiment or analysis, from the first code written for it
  on an experiment branch to its last result. Judge for yourself what makes one experiment:
  a single job is not an entry by itself, it belongs to the experiment it serves. Infra and
  tooling work (perf, eval or tracker fixes, docs) doesn't need an entry.
- **Before you start,** find the entry the work belongs to. If none fits, ask Nathan with the
  ask-user tool (`AskUserQuestion`) whether to create one, and propose its database, code, name
  and branch. Don't start the work until he answers.
- **Link the entry to its code.** The entry's `Branch` property holds the branch name, and
  its `Commit` property the commit its runs use. Fill `Branch` as soon as the branch exists,
  and `Commit` when the first job is submitted; when later jobs move to a newer commit, update
  `Commit` and keep each run's own commit in the page's results table. Several entries can
  share one branch (e.g. a follow-up run again from the same branch); `Commit` tells them
  apart.
- **Keep it current.** Update the entry every time a job is submitted and every time one ends
  (finished, failed or cancelled), not only when the experiment is done: add or update the run's
  row in the page's results table and move `Status` along.
- **Notion writes can land in Nathan's outbox** for him to approve. That is a normal result:
  keep working, and list the queued writes when you report.
- **When reporting,** link the entry next to the work, as you link Flock runs.

## Explain everything you change

The user doesn't have to re-type agent-written code, but they must be able to fully explain it.
So whenever you write or change code (any of the cases in "When you may edit code"), report
**exactly what you did and why**:

- **What:** every file and function you touched and what changed. Show the important parts of the
  diff in chat; don't just say "fixed it" or "refactored X".
- **Why:** the reasoning behind each change: the bug or goal it addresses, the alternatives you
  considered and why you picked this one, and any trade-offs or assumptions.
- **How it works:** for core components (model, optimizer, LR schedule, data loading, packing,
  loss, checkpointing, evaluation), walk through the logic, including shapes, math and numerics
  where relevant, so the user could have written it themselves.
- **What to check:** anything you're unsure about, anything that can quietly change training
  behavior, and how the user can verify it (a test, an assert, a metric to watch).

Before an experiment branch is merged into `main`, offer to walk the user through the branch's
changes so they understand every part of what goes in.

## Non-code files

Helping with the research log, forecasts or experiment notes follows the same spirit. Help the user
reason about results and scaling fits, but the conclusions and written analysis should be theirs
unless they explicitly ask you to draft something.
