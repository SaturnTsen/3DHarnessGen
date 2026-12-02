from types import SimpleNamespace

from harness_training.training.best_checkpoints import BestCheckpointsCallback


def test_keeps_best_and_latest_checkpoints(tmp_path):
    accuracies = {10: .5, 20: .8, 30: .6, 40: .9, 50: .1}
    for step in accuracies:
        (tmp_path / f"checkpoint-{step}").mkdir()
    (tmp_path / "other").mkdir()
    args = SimpleNamespace(output_dir=str(tmp_path), metric_for_best_model="mean_token_accuracy", greater_is_better=True)
    state = SimpleNamespace(is_world_process_zero=True,
                            log_history=[{"loss": 1.0, "step": 1}] + [{"eval_mean_token_accuracy": v, "step": k} for k, v in accuracies.items()])
    BestCheckpointsCallback(best_limit=2, latest_limit=1).on_save(args, state, None)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "checkpoint-20", "checkpoint-40", "checkpoint-50", "other"]
