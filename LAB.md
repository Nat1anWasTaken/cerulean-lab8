# Lab 8: Hoops and Loops

This file tells you where Lab 8's context lives and which rules hold for every experiment. It
does not list experiments; those change often and live in Notion (see "Where to find context").

## Where to find context

All pages are in the `cerulean-labs` Notion workspace. Read them with the Notion MCP tools
before planning or changing an experiment. If Notion and this file disagree, Notion wins: tell
Nathan so this file can be fixed.

| What | Page | Use it for |
| --- | --- | --- |
| Lab spec | [Lab 8: Hoops and Loops](https://app.notion.com/p/42aaca4a7ce2802193e3da2806ce62f6) | Task, "active" parameter rule, compute budget, leaderboard benchmarks |
| Nathan's lab log | [Lab 8 - Nathan](https://app.notion.com/p/42aaca4a7ce280c98896c8bff0815e97) | Research directions and the literature notes behind them |
| Experiment log (main page) | [Experiments for Mixture of Experts](https://app.notion.com/p/42aaca4a7ce280cba299e7258e45cb1c) | The eval set, the **Experiment** database (one row per experiment, with its results) and the **Analyses** database (cross-experiment analyses) |

When asked about an experiment by its code (e.g. `B1`, `F2`, `R3`) or an analysis by its code
(`X1`, `X2`, ...), look it up in the Experiment or Analyses database on the experiment log page.

## Notion entries

`AGENTS.md` ("Track work in Notion") requires an entry for every piece of research work. In
Lab 8 that entry is a row of one of the two databases on the experiment log page:

- **Experiment** database: work that trains or evaluates a model variant (tuning sweeps, seed
  runs, evals, probes of pretrained models). A follow-up gets its own row with a suffixed code,
  e.g. `R2-E` and `R2-N` next to `R2`, whether it has its own branch or reuses its parent's at a
  later commit.
- **Analyses** database: work that reads several experiments' runs to answer one question
  (`X1`, `X2`, ...). Link the experiments it reads in `Experiments`.

**Creating a row** (only after Nathan said yes): start from the database's default template
(Related works / Core idea / Setup), and set `Code`, `Branch`, `Stage` and `Status`
(`Not started`). A new branch is `exp/moe-<code>-<name>` with the code in lower case, e.g.
`exp/moe-b1-sigmoid-lossfree`, and run names are the branch without `exp/`. A row that reuses
another row's branch keeps that branch's name, and its run names add a `<variant>` naming the
new row's code so they never collide with the earlier runs. Fill `Commit` (short hash) when
the first job is submitted.

**While the work runs,** after each job is submitted and after each one ends:

- `Status`: Experiment rows go `Not started` → `Tuning` (first tuning job submitted) →
  `Running` (seed or main runs submitted) → `Done` or `Dropped`. Analyses rows go
  `Not started` → `In progress` → `Done`.
- **Results** section of the page body: one table row per run, failed or
  rerun attempts included. Give the run name linked to its Flock run, what kind of run it is
  (tuning, seed, eval, ...), the swept value, the commit, the hardware, the Slurm job ID, and its outcome
  (scores, or why it failed). Start the section with a "Status as of <date>" line while
  anything is still running.
- **Implementation notes** section: the commit each run trained at, the files and options it
  changed, and any problem hit (bad nodes, quota, tracker errors) with what was done about it.

**When the work finishes,** fill the row's result columns and `Seeds` (see "Evaluation"),
and set `Status`.

**Notion MCP in this workspace:** use workspace `cerulean-labs`. SQL mode of the data-source
query tool is not available on our Notion plan, so read rows with `fetch` or the query tool's
`rows` mode. Writes may go to Nathan's outbox instead of applying at once.

## Task

Train the best model you can with **≤ 1B "active" parameters**, using at most **768
H200-hours per run**. There are no other limits. A parameter is "active" if any token's forward
pass uses it in a matmul at least once:

- **MoE:** only the experts a token routes through count.
- **Looped transformers:** count unique weights; looping a layer does not add parameters.
- **Per-layer embeddings:** table lookups are not matmuls, so they don't count.

The definition is intentionally loose; see the spec for the exact wording, and ask in Slack
when a design is borderline.

### The budget on GB200

Experiments may run on GB200 as well. The TA gives the budget on GB200 as
**368 GB200-hours per run** (the equivalent of 768 H200-hours, so 1 GB200-hour ≈ 2.09
H200-hours). Use that number. Our own measurements agree with it: per-GPU training
throughput of the dense 1B model, same code (perf/gb200 work, logs in
`$WORK/scratch/perf-gb200/logs`):

| GPUs | H200 tokens/s per GPU | GB200 tokens/s per GPU | GB200 / H200 |
| --- | --- | --- | --- |
| 1 | 84k (real data) | 173k (synthetic) | 2.06 |
| 4 (GB200) / 8 (H200) | 81k (real data) | 167k (synthetic) | 2.07 |
| 16 | 77k (real data) | 146k (real data) | 1.89 |

At 150M on one GPU the ratio is the same (H200 484k real, GB200 1.0M synthetic: 2.07). These
are dense numbers: a MoE model's real throughput ratio can differ (grouped GEMMs,
all-to-all), which changes how much training 368 GB200-hours buy, not the budget. A run that
uses both kinds counts H200-hours + 768 / 368 × GB200-hours.

## Evaluation

The OJ ranks runs by the **macro average** of three Flock suites, all accuracies:

- `base_easy:qa_rc`
- `basic_skills`
- `mmlu`

Score them with Flock's eval CLI and report them under Flock's own suite keys: a training
run's in-loop evals log `eval/suites/<suite>` (`src/evaluation.py`), and an eval run logged by
`flock eval log` holds `suites/<suite>`. A run missing any of the three is dropped. The spec
still suggests BPB metrics for small runs, where MCQA accuracy is close to chance.

This is also our eval set: every experiment is scored on these three suites, and nothing else
by default. `base_easy:qa_rc` holds `basic_skills` and `mmlu` as members, so one suite scores
all three:

```bash
# in training
uv run python train.py ... --eval base_easy:qa_rc
# a checkpoint
sbatch --job-name=eval-<run-name> scripts/eval.sbatch <run-name> <step> <train-commit> \
    --suite base_easy:qa_rc
```

The experiment log page keeps the same list, with one Experiment database column per suite
and `lab8`, their macro average. When a run finishes, fill in its row's result columns and
set `Status`. If the eval set changes, change both.

## Common instructions

- **Run names** follow `AGENTS.md`: `<experiment>-<scale>-<tokens>[-<variant>]`.
- **Logging:** every run logs to Flock project `lab8` (see `AGENTS.md`, "Log to Flock").
- **Compute:** confirm the plan with Nathan before launching any run that uses a real share of
  the 768 H200-hour budget. Small debug runs are fine without asking.
- **Hardware:** prefer GB200 whenever possible, for training, debug and eval jobs alike; use
  H200 only when a job can't run on GB200. Count GB200 time
  against the budget as in "The budget on GB200". GB200 is aarch64: see the GB200 example in
  `scripts/train.sbatch` for how to submit.
- **GPU count on GB200:** use 16 GB200 GPUs for a training run by default, and 24 for a big
  run. Teammates share the GPUs, so check the queue first.
- **Seeds:** record the number of seeds per experiment in the Experiment database's `Seeds`
  column.
