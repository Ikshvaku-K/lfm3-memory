from lfm3mem.tools import MEMORY_TOOLS, TOOL_NAMES, parse_calls

LFM3_XML = (
    "<think></think><tool_call>\n<function=memory_write>\n<parameter=category>\npreference\n</parameter>\n"
    "<parameter=key>\ncoffee_order\n</parameter>\n<parameter=value>\nflat white\n</parameter>\n</function>\n"
    "</tool_call>"
)


def test_schema_names():
    assert TOOL_NAMES == ("memory_write", "memory_update", "memory_delete", "memory_search")
    for t in MEMORY_TOOLS:
        assert t["type"] == "function" and t["function"]["parameters"]["required"]


def test_parse_lfm3_xml():
    assert parse_calls(LFM3_XML) == [
        {"name": "memory_write", "arguments": {"category": "preference", "key": "coffee_order",
                                               "value": "flat white"}}
    ]


def test_parse_multiple_and_json_values():
    text = ("<tool_call>\n<function=memory_delete>\n<parameter=memory_id>\nm12\n</parameter>\n</function>\n"
            "</tool_call><tool_call>\n<function=memory_search>\n<parameter=query>\n\"pet\"\n</parameter>\n"
            "</function>\n</tool_call>")
    assert parse_calls(text) == [
        {"name": "memory_delete", "arguments": {"memory_id": "m12"}},
        {"name": "memory_search", "arguments": {"query": "pet"}},
    ]


def test_parse_json_fallback_and_none():
    assert parse_calls('<tool_call>{"name": "memory_delete", "arguments": "{\\"memory_id\\": \\"m3\\"}"}'
                       "</tool_call>") == [{"name": "memory_delete", "arguments": {"memory_id": "m3"}}]
    assert parse_calls("Sure, raising the temperature.") == []
