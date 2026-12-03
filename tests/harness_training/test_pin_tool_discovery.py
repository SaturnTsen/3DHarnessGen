"""Tool discovery selection across the archived output formats."""

import json

from scripts.build_sft_trajectories.pin_tool_discovery import discovery_rounds


def round_messages(index, code, output):
    return [
        {"index": index, "role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{index}", "custom": {"name": "exec", "input": code}},
        ]},
        {"index": index + 1, "role": "tool", "tool_call_id": f"call_{index}",
         "content": [{"type": "text", "text": output}]},
    ]


def test_skips_truncated_listing_and_accepts_json_lines_with_signature_alias():
    tool = {"name": "mcp__blender__execute", "api": "declare const tools: {}"}
    messages = round_messages(0, "text(ALL_TOOLS.filter(x=>true))", "Warning: truncated output\n" + json.dumps([tool]))
    messages += round_messages(2, "for(const t of ALL_TOOLS.filter(x=>true))text(t)",
                               "Script completed\nOutput:\n" + json.dumps(tool) + "\n" + json.dumps(
                                   {"name": "mcp__blender__view", "description": "View schema"}))
    rounds = discovery_rounds(messages)
    assert not rounds[0]["complete"]
    assert rounds[1]["complete"] and rounds[1]["mcp_tool_count"] == 2
    assert rounds[1]["reply_indices"] == [3]


def test_accepts_later_listing_from_stored_tool_inventory():
    messages = round_messages(0, 'text(load("bt").filter(t=>true))', json.dumps([
        {"name": "mcp__blender__execute", "description": "Execute schema"},
    ]))
    assert discovery_rounds(messages)[0]["complete"]


def test_name_only_inventory_is_not_a_tool_schema():
    messages = round_messages(0, "text(ALL_TOOLS.filter(x=>true).map(x=>x.name))",
                              json.dumps(["mcp__blender__execute"]))
    assert not discovery_rounds(messages)[0]["complete"]
