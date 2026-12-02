import importlib

# The Flock tracker project every run logs to (training, and eval runs from scripts/eval.sbatch).
# Defined once so training, eval, benchmarks, converters and scorers can't drift apart.
WANDB_PROJECT = "lab7-data-curation"


class ConsoleLogger:
    def log(self, data: dict[str, float], step: int) -> None:
        metrics = " ".join(f"{key}={value:.6g}" for key, value in data.items())
        print(f"step {step}: {metrics}", flush=True)

    def record_validation(self, validation: dict[str, object], step: int) -> None:
        # The console has no run config to keep it in
        pass


class WandbLogger:
    def __init__(
        self, project: str, name: str | None, config: dict[str, object]
    ) -> None:
        # Load wandb lazily so it only have to be installed when used
        self.wandb = importlib.import_module("wandb")
        # The run name doubles as the wandb id, so a resumed run (which keeps its name)
        # continues the same wandb run instead of starting a new one
        self.run = self.wandb.init(
            project=project, name=name, id=name, resume="allow", config=config
        )
        self.console = ConsoleLogger()

    def log(self, data: dict[str, float], step: int) -> None:
        self.run.log(data, step=step)
        self.console.log(data, step)

    def record_validation(self, validation: dict[str, object], step: int) -> None:
        """
        Writes the run config's `validation` key as flock's Trainer does, for Flock's
        leaderboard: the hashes and settings behind the eval/... scores, and `since` and
        `since_row`, the first step and history row they hold for. Every log passes
        step=, so the row (_step) is the step. Rewritten only when they change (a resume
        with other evals), so the boundary stays where they began; the leaderboard counts
        a score as verified only from its boundary on
        """
        logged = self.run.config.get("validation")
        if (
            isinstance(logged, dict)
            and type(logged.get("since_row")) is int
            and {k: v for k, v in logged.items() if k not in ("since", "since_row")}
            == validation
        ):
            return
        self.run.config.update(
            {"validation": {**validation, "since": step, "since_row": step}},
            allow_val_change=True,
        )

    def finish(self) -> None:
        self.run.finish()
