"""Remove plugin recommendations and retain the first complete MCP tool listing.

Operate on an existing cleaned instance and its cleaning manifest. Earlier
targets remain available without adding future tool results to their inputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from harness_training.data.contract import Trajectory
from scripts.build_sft_trajectories.clean_astra_trajectories import ImageCopier, image_blocks


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content or [] if block["type"] == "text")


def discovery_rounds(messages: list[dict]) -> list[dict]:
    candidates = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        code = "\n".join((call.get("custom") or call.get("function", {})).get(
            "input", (call.get("function") or {}).get("arguments", "")
        ) for call in calls)
        if not ("ALL_TOOLS.filter" in code or re.search(r"load\([^)]+\)\.filter", code)):
            continue
        ids = {call["id"] for call in calls}
        replies = [i for i, item in enumerate(messages) if item.get("tool_call_id") in ids]
        truncated = any("truncated" in message_text(messages[i]).lower() for i in replies)
        names = []
        for i in replies:
            for block in messages[i].get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "text":
                    continue
                text = block["text"].strip()
                for match in re.finditer(r"(?m)^[\[{]", text):
                    try:
                        listing, _ = json.JSONDecoder().raw_decode(text[match.start():])
                    except json.JSONDecodeError:
                        continue
                    items = listing if isinstance(listing, list) else [listing]
                    names.extend(item["name"] for item in items if isinstance(item, dict)
                                 and str(item.get("name", "")).startswith("mcp__")
                                 and any(isinstance(value, str) and (key in ("description", "desc") or "declare const tools:" in value)
                                         for key, value in item.items() if key != "name"))
        candidates.append({"call_index": index, "reply_indices": replies,
                           "truncated": truncated, "mcp_tool_count": len(set(names)),
                           "complete": bool(replies and names and not truncated)})
    return candidates


def process_instance(cleaned_root: Path, output_root: Path, scene: str, instance: str,
                     entries: dict | None = None, missing_discovery: str = "error") -> dict:
    source_file = cleaned_root / scene / instance / "trajectory.jsonl"
    destination = output_root / scene / instance / "trajectory.jsonl"
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    if entries is None:
        all_entries = [json.loads(line) for line in (cleaned_root / "cleaning_manifest.jsonl").read_text().splitlines()]
        entries = {entry["output_line"]: entry for entry in all_entries
                   if entry.get("output_file") == f"{scene}/{instance}/trajectory.jsonl"}
    source_payload = source_file.read_bytes()
    source_digest = hashlib.sha256(source_payload).hexdigest()
    rows = [json.loads(line) for line in source_payload.decode().splitlines()]
    originals = {entry["source_file"]: [json.loads(line) for line in Path(entry["source_file"]).read_text().splitlines()]
                 for entry in {item["source_file"]: item for item in entries.values()}.values()}
    results, manifest = [], []
    copier = ImageCopier(source_file.parent, destination.parent)
    for line, row in enumerate(rows, 1):
        entry = entries[line]
        original = originals[entry["source_file"]][entry["source_line"] - 1]
        candidates = discovery_rounds(original["messages"])
        chosen = next((candidate for candidate in candidates if candidate["complete"]), None)
        if chosen is None and missing_discovery == "error":
            raise ValueError(f"No complete tool discovery: {scene}/{instance}")
        pinned = [chosen["call_index"], *chosen["reply_indices"]] if chosen else []
        rejected = {i for candidate in candidates if chosen is None or candidate["call_index"] < chosen["call_index"]
                    for i in [candidate["call_index"], *candidate["reply_indices"]]}
        target = entry["original_target_index"]
        messages = {i: copy.deepcopy(message) for i, message in
                    zip(entry["selected_original_indices"], row["messages"], strict=True)}
        removed_plugins = [i for i, message in messages.items() if "<recommended_plugins>" in message_text(message)]
        for i in removed_plugins:
            del messages[i]
        for i in rejected:
            if i != target:
                messages.pop(i, None)
        visible = set(original["metadata"]["steps"][next(
            i for i, step in enumerate(original["metadata"]["steps"]) if step["id"] == entry["source_step_id"]
        )]["context_indices"])
        has_discovery = bool(pinned) and all(i in visible and i < target for i in pinned)
        if has_discovery:
            for i in pinned:
                messages[i] = copy.deepcopy(original["messages"][i])
        selected = sorted(messages)
        assert selected[-1] == target and all(i <= target for i in selected)
        updated = copy.deepcopy(row)
        updated["messages"] = [messages[i] for i in selected]
        for i, message in enumerate(updated["messages"]):
            message["index"] = i
        step = updated["metadata"]["steps"][0]
        step["context_indices"] = list(range(len(selected) - 1))
        step["target_index"] = len(selected) - 1
        for item in [*updated["metadata"]["sources"], step["source"]]:
            item["path"] = os.path.relpath((source_file.parent / item["path"]).resolve(), destination.parent)
        updated["metadata"]["sources"].append({
            "path": os.path.relpath(source_file.resolve(), destination.parent),
            "sha256": source_digest, "locator": f"line:{line}",
        })
        original_copier = ImageCopier(Path(entry["source_file"]).parent, destination.parent)
        for original_index, message in zip(selected, updated["messages"], strict=True):
            image_copier = original_copier if has_discovery and original_index in pinned else copier
            for block in image_blocks({"messages": [message]}):
                block["image_url"]["url"] = image_copier.copy(block["image_url"]["url"])
        Trajectory.model_validate(updated)
        assert not any("<recommended_plugins>" in message_text(m) for m in updated["messages"])
        # The target's payload is unchanged, and fixed discovery is unique.
        assert {k: v for k, v in updated["messages"][-1].items() if k != "index"} == {
            k: v for k, v in row["messages"][-1].items() if k != "index"}
        if has_discovery:
            assert all(selected.count(i) == 1 for i in pinned)
        results.append(json.dumps(updated, ensure_ascii=False, separators=(",", ":")))
        manifest.append({"input_line": line, "source_step_id": entry["source_step_id"],
                         "original_target_index": target, "selected_original_indices": selected,
                         "removed_plugin_indices": removed_plugins,
                         "discovery_candidates": candidates, "pinned_original_indices": pinned if has_discovery else [],
                         "early_target_without_complete_discovery": bool(chosen) and not has_discovery,
                         "missing_complete_discovery": chosen is None,
                         "output_file": f"{scene}/{instance}/trajectory.jsonl", "output_line": line,
                         "source_file": entry["source_file"], "source_line": entry["source_line"],
                         "input_file": str(source_file), "input_sha256": source_digest})
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(results) + "\n")
    report = {"scene": scene, "instance": instance, "input_records": len(rows), "output_records": len(results),
              "records_with_pinned_discovery": sum(bool(entry["pinned_original_indices"]) for entry in manifest),
              "early_targets_preserved": [entry["source_step_id"] for entry in manifest
                                          if entry["early_target_without_complete_discovery"]],
              "removed_plugin_messages": sum(len(entry["removed_plugin_indices"]) for entry in manifest),
              "discovery_candidates": manifest[0]["discovery_candidates"],
              "missing_complete_discovery": manifest[0]["missing_complete_discovery"],
              "checks": {"v3_schema_valid": True, "targets_unchanged": True,
                         "no_future_messages": True, "pinned_discovery_has_no_duplicates": True,
                         "no_recommended_plugins": True},
              "input_sha256": source_digest}
    (destination.parent / "processing_manifest.jsonl").write_text("\n".join(json.dumps(entry) for entry in manifest) + "\n")
    (destination.parent / "processing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def process_dataset(cleaned_root: Path, output_root: Path, missing_discovery: str) -> dict:
    if output_root.exists():
        raise FileExistsError(f"Select a new output directory: {output_root}")
    entries = defaultdict(dict)
    for line in (cleaned_root / "cleaning_manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if "output_file" in entry:
            entries[entry["output_file"]][entry["output_line"]] = entry
    report = {"input_root": str(cleaned_root.resolve()), "missing_discovery_policy": missing_discovery,
              "settings": {}, "instances": [], "missing_complete_discovery": []}
    # A sibling at equal depth keeps relative provenance paths valid on rename.
    temp_root = Path("temp")
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trajectory-cleaned-v2-", dir=temp_root) as work:
        stage = Path(work)
        assert len(stage.resolve().parts) == len(output_root.resolve().parts)
        for scene in ("Single-view", "Multi-view"):
            shutil.copytree(cleaned_root / scene, stage / scene)
            files = list((stage / scene).glob("*/trajectory.jsonl"))
            report["settings"][scene] = {"files": len(files), "output_records": sum(
                len(path.read_text().splitlines()) for path in files), "copied_unchanged": True}
        with (stage / "processing_manifest.jsonl").open("w") as manifest:
            for scene in ("ActiveVisual", "Full3DInteraction"):
                totals = Counter()
                for source in sorted((cleaned_root / scene).glob("*/trajectory.jsonl")):
                    relative = source.relative_to(cleaned_root)
                    item = process_instance(cleaned_root, stage, scene, source.parent.name,
                                            entries[relative.as_posix()], missing_discovery)
                    report["instances"].append(item)
                    if item["missing_complete_discovery"]:
                        report["missing_complete_discovery"].append(f"{scene}/{source.parent.name}")
                    for key in ("input_records", "output_records", "records_with_pinned_discovery", "removed_plugin_messages"):
                        totals[key] += item[key]
                    totals["early_targets_preserved"] += len(item["early_targets_preserved"])
                    totals["files"] += 1
                    manifest.write((stage / relative.parent / "processing_manifest.jsonl").read_text())
                report["settings"][scene] = dict(totals)
                print(f"[processed] {scene}: {dict(totals)}", flush=True)
        (stage / "processing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        output_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(stage, output_root)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned-root", type=Path, default=Path("data/trajectory_cleaned"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene", choices=("ActiveVisual", "Full3DInteraction"))
    parser.add_argument("--instance")
    parser.add_argument("--missing-discovery", choices=("error", "keep"), default="error")
    args = parser.parse_args()
    if args.scene and args.instance:
        report = process_instance(args.cleaned_root, args.output_root, args.scene, args.instance,
                                  missing_discovery=args.missing_discovery)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.scene or args.instance:
        parser.error("--scene and --instance must be provided together")
    else:
        report = process_dataset(args.cleaned_root, args.output_root, args.missing_discovery)
        print(json.dumps(report["settings"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
