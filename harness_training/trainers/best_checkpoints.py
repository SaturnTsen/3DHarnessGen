"""Keep the best evaluated checkpoints together with the latest ones needed for resume."""

from pathlib import Path
import re
import shutil

from transformers import TrainerCallback


class BestCheckpointsCallback(TrainerCallback):
    def __init__(self, best_limit: int, latest_limit: int):
        self.best_limit, self.latest_limit = best_limit, latest_limit

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        metric = args.metric_for_best_model
        metric = metric if metric.startswith("eval_") else f"eval_{metric}"
        # log_history is restored from the checkpoint, so scores survive resumed runs.
        scores = {entry["step"]: entry[metric] for entry in state.log_history if metric in entry}
        checkpoints = sorted(
            (int(path.name.removeprefix("checkpoint-")), path) for path in Path(args.output_dir).iterdir()
            if re.fullmatch(r"checkpoint-\d+", path.name)
        )
        keep = {step for step, _ in checkpoints[-self.latest_limit:]}
        scored = sorted((scores[step], step) for step, _ in checkpoints if step in scores)
        if args.greater_is_better:
            scored.reverse()
        keep.update(step for _, step in scored[:self.best_limit])
        for step, path in checkpoints:
            if step not in keep:
                shutil.rmtree(path)
