"""Build one complete two-field training trajectory per scene/instance.

Original model-visible tool replies are preserved, including output truncation
markers. These markers do not split the conversation or reset its context.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from harness_training.data.contract import Trajectory, TrainingSegment, load_json
from scripts.build_sft_trajectories.clean_astra_trajectories import ImageCopier, image_blocks

SETTINGS = ("ActiveVisual", "Full3DInteraction")
TRUNCATION = re.compile(
    r"Warning:\s*truncated output|(?:…|\.{3})\s*\d[\d,]*\s+tokens?\s+truncated\s*(?:…|\.{3})",
    re.IGNORECASE,
)


def truncated_reply(message: dict) -> bool:
    if message["role"] != "tool":
        return False
    content = message.get("content")
    texts = [content] if isinstance(content, str) else [
        block["text"] for block in content or [] if block["type"] == "text"
    ]
    return any(TRUNCATION.search(text) for text in texts)


def build_instance_record(row: dict):
    """Keep the original causal prefix once and supervise every recorded target."""
    Trajectory.model_validate(row)
    steps = row["metadata"]["steps"]
    if not steps:
        raise ValueError("An instance trajectory must contain training targets")
    targets = sorted(step["target_index"] for step in steps)
    for step in steps:
        if step["context_indices"] != list(range(step["target_index"])):
            raise ValueError("One instance trajectory requires a shared, continuous causal history")
    stop = targets[-1] + 1
    compact = {"messages": copy.deepcopy(row["messages"][:stop]), "target_indices": targets}
    TrainingSegment.model_validate(compact)
    info = {"source_step_ids": [step["id"] for step in steps],
            "selected_original_indices": list(range(stop)),
            "excluded_trailing_indices": list(range(stop, len(row["messages"]))),
            "preserved_truncated_replies": sum(truncated_reply(m) for m in compact["messages"])}
    return compact, info


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_dataset(root: Path) -> dict:
    """Check every two-field row against original messages, targets and images."""
    counts = Counter()
    images = set()
    originals = {}
    outputs = {}
    coverage = Counter()
    expected_targets = {}
    for raw in (root / "processing_manifest.jsonl").read_text().splitlines():
        info = json.loads(raw)
        source = Path(info["source_file"])
        if source not in originals:
            payload = source.read_bytes()
            if hashlib.sha256(payload).hexdigest() != info["source_sha256"]:
                raise ValueError(f"Source changed: {source}")
            originals[source] = [load_json(line) for line in payload.decode().splitlines()]
        key = (str(source), info["source_line"])
        original = originals[source][info["source_line"] - 1]
        expected_targets[key] = {step["id"] for step in original["metadata"]["steps"]}
        if "output_line" not in info:
            continue
        path = root / info["output_file"]
        if path in outputs:
            raise ValueError("Duplicate instance in processing manifest")
        outputs[path] = [load_json(line) for line in path.read_text().splitlines()]
        if len(outputs[path]) != 1:
            raise ValueError("Every instance must contain exactly one trajectory row")
        row = outputs[path][info["output_line"] - 1]
        TrainingSegment.model_validate(row)
        indices = info["selected_original_indices"]
        if len(row["messages"]) != len(indices) or indices != sorted(set(indices)):
            raise ValueError("Incorrect message mapping")
        for new, old_index in zip(row["messages"], indices, strict=True):
            old = copy.deepcopy(original["messages"][old_index])
            old["index"] = new["index"]
            for a, b in zip(image_blocks({"messages": [old]}), image_blocks({"messages": [new]}), strict=True):
                image_source = source.parent / a["image_url"]["url"]
                image_output = path.parent / b["image_url"]["url"]
                if image_source.read_bytes() != image_output.read_bytes():
                    raise ValueError("Image bytes or order changed")
                if image_output not in images:
                    with Image.open(image_output) as image:
                        image.verify()
                    with Image.open(image_output) as image:
                        image.load()
                    images.add(image_output)
                a["image_url"]["url"] = b["image_url"]["url"]
                counts["image_references"] += 1
            if old != new:
                raise ValueError("Message changed")
        steps = [step for step in original["metadata"]["steps"] if step["id"] in info["source_step_ids"]]
        targets = [indices[index] for index in row["target_indices"]]
        if targets != sorted(step["target_index"] for step in steps):
            raise ValueError("Segment target list differs from original targets")
        if indices != list(range(max(step["target_index"] for step in steps) + 1)):
            raise ValueError("Instance history must be a complete prefix, without repeated headers")
        for step in steps:
            if [i for i in indices if i < step["target_index"]] != [i for i in step["context_indices"] if i in indices]:
                raise ValueError("Target causal history changed")
            coverage[(*key, step["id"])] += 1
            counts["targets"] += 1
        counts["preserved_truncated_replies"] += sum(truncated_reply(m) for m in row["messages"])
        counts["records"] += 1
    for key, ids in expected_targets.items():
        if any(coverage[(*key, step)] != 1 for step in ids):
            raise ValueError(f"Missing or duplicate training targets: {key}")
    if counts["records"] != sum(len(rows) for rows in outputs.values()):
        raise ValueError("Unaccounted output rows")
    return {"status": "passed", **counts, "unique_images": len(images), "source_files": len(originals)}


def build_dataset(runs_root: Path, output_root: Path, settings=SETTINGS) -> dict:
    runs_root, output_root = runs_root.resolve(), output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Output already exists: {output_root}")
    if output_root.is_relative_to(runs_root) or runs_root.is_relative_to(output_root):
        raise ValueError("Input and output trees must not overlap")
    paths = []
    for setting in settings:
        selected = sorted((runs_root / setting / "gpt-6-astra").glob("*/post_train_trajectory/trajectory.jsonl"))
        if not selected:
            raise ValueError(f"No trajectories for {setting}")
        paths.extend(selected)
    report = {"settings": {}, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "format": "one_trajectory_per_instance", "fields": ["messages", "target_indices"]}
    temp = Path.cwd() / "temp"
    temp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="instance-trajectories-", dir=temp) as work:
        stage = Path(work) / "dataset"
        stage.mkdir()
        with (stage / "processing_manifest.jsonl").open("w") as manifest:
            for source in paths:
                relative = source.relative_to(runs_root)
                output = stage / relative
                output.parent.mkdir(parents=True)
                copier = ImageCopier(source.parent, output.parent)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                stats = report["settings"].setdefault(relative.parts[0], Counter())
                stats["source_files"] += 1
                lines = source.read_text().splitlines()
                if len(lines) != 1:
                    raise ValueError(f"Expected one original session per instance: {source}")
                row = load_json(lines[0])
                if (row["metadata"]["scene"], row["metadata"]["instance"]) != (relative.parts[0], relative.parts[2]):
                    raise ValueError(f"Source metadata differs from path: {source}")
                compact, info = build_instance_record(row)
                for block in image_blocks(compact):
                    block["image_url"]["url"] = copier.copy(block["image_url"]["url"])
                TrainingSegment.model_validate(compact)
                output.write_text(json.dumps(compact, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats["input_targets"] += len(row["metadata"]["steps"])
                stats["output_targets"] += len(compact["target_indices"])
                stats["output_records"] += 1
                stats["preserved_truncated_replies"] += info["preserved_truncated_replies"]
                info.update(source_file=str(source), source_sha256=digest, source_line=1,
                            source_session_id=row["metadata"]["session_id"],
                            output_file=relative.as_posix(), output_line=1)
                manifest.write(json.dumps(info, ensure_ascii=False) + "\n")
                stats["copied_images"] += len(copier.digests)
                print(f"[instance] {relative.parts[0]}/{relative.parts[2]}: {len(compact['target_indices'])} targets", flush=True)
        verification = verify_dataset(stage)
        write_json(stage / "verification_report.json", verification)
        write_json(stage / "processing_report.json", report)
        (stage / "README.md").write_text(
            "# trajectory_cleaned_v3\n\n"
            "ActiveVisual 与 Full3DInteraction 各 100 个 instance，每个场景下每个 instance 的 "
            "trajectory.jsonl 只有一行。每行只包含 messages 与 target_indices。\n\n"
            "从原始 post_train_trajectory 保留到最后一个训练目标的完整消息前缀，按原顺序保留 "
            "真实工具回复、图片引用和截断输出标记；不按这些标记切分，不重新拼接公共头部。"
            "最后目标之后的结果不进入样本。图片位于相邻 imgs/，顺序和重复引用保持不变。\n\n"
            "target_indices 是完整监督名单；其余标签和补齐位置为 -100。"
            "每行直接作为一个多目标训练样本，在这里即完整 instance 轨迹。"
            "accepted_statuses 与 include_final_reply 仅筛选原始轨迹格式，不改写精简格式中的目标名单。\n\n"
            "processing_manifest.jsonl 单独记录来源和消息索引，verification_report.json 记录消息、目标与图片比对。"
            "场景、对象归属从目录识别；同一对象跨场景保持相同数据划分。\n\n"
            "复现（输出目录须不存在）：\n\n```bash\n"
            "pixi run python -m scripts.build_sft_trajectories.build_instance_trajectories\n```\n\n"
            "独立复验：\n\n```bash\n"
            "pixi run python -m scripts.build_sft_trajectories.build_instance_trajectories --verify-only\n```\n",
            encoding="utf-8")
        output_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(stage, output_root)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("3DHarnessBench/runs"))
    parser.add_argument("--output-root", type=Path, default=Path("data/trajectory_cleaned_v3"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = verify_dataset(args.output_root) if args.verify_only else build_dataset(args.runs_root, args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
