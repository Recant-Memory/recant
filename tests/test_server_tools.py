"""1.0.0a5: server tools (a tool the provider runs itself, such as web search), their blocks and citations, and the
searches' cost."""
from types import SimpleNamespace

import pytest

from recant.clients.anthropic import AnthropicClient, AnthropicProvider, build_params
from recant.provider import ContentBlock, Message, ModelRequest, Prices, ServerTool, Usage, text
from recant.provider.base import _usage_dict

from test_provider import PRICES, StubClient, _sdk_message, records, req

SEARCH = ServerTool("web_search_20250305", "web_search",
                    {"max_uses": 1, "allowed_callers": ["direct"]})


class Dumps(SimpleNamespace):
    """A vendor model that dumps itself, as the SDK's do."""

    def model_dump(self, mode="json", exclude_none=False):
        return {k: v for k, v in vars(self).items() if not (exclude_none and v is None)}


def _answer():
    cit = Dumps(type="web_search_result_location", url="https://example.com/a", title="A", cited_text="A says so.",
                encrypted_index="ei1")
    return _sdk_message(
        content=[Dumps(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "q"}, caller=None),
                 Dumps(type="web_search_tool_result", tool_use_id="srvtoolu_1",
                       content=[{"type": "web_search_result", "url": "https://example.com/a", "title": "A",
                                 "page_age": "2 days ago", "encrypted_content": "ec1"}]),
                 SimpleNamespace(type="text", text="A says so.", citations=[cit])],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=50, cache_read_input_tokens=0,
                              cache_creation_input_tokens=0, server_tool_use=SimpleNamespace(web_search_requests=1)))


def test_a_server_tool_is_sent_as_the_vendor_names_it():
    r = ModelRequest(job="t", model="m", max_tokens=64, tools=(SEARCH,), messages=(Message("user", (text("q"),)),))
    p = build_params("m", r, supports_effort=False)
    assert p["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1,
                           "allowed_callers": ["direct"]}]
    assert "web_search_20250305" in str(r.to_dict()["tools"])      # hashed like any tool


def test_server_blocks_and_citations_come_back_and_go_back_unchanged():
    got = AnthropicClient(StubClient(message=_answer())).complete(req("q", model="model-medium"))
    assert [b.kind for b in got.content] == ["server", "server", "text"]
    assert got.content[0].raw == {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                                  "input": {"query": "q"}}
    assert got.content[1].raw["content"][0]["page_age"] == "2 days ago"
    assert got.content[2].citations == ({"type": "web_search_result_location", "url": "https://example.com/a",
                                         "title": "A", "cited_text": "A says so.", "encrypted_index": "ei1"},)
    assert got.usage.web_search_requests == 1
    back = ModelRequest(job="t", model="m", max_tokens=8, messages=(Message("user", (text("q"),)),
                                                                    Message("assistant", got.content),
                                                                    Message("user", (text("go on"),))))
    sent = build_params("m", back, supports_effort=False)["messages"][1]["content"]
    assert sent[0] == got.content[0].raw and sent[1] == got.content[1].raw
    assert sent[2]["citations"][0]["cited_text"] == "A says so."


def test_a_request_without_the_new_fields_hashes_as_before():
    d = ModelRequest(job="t", model="m", max_tokens=1, messages=(Message("user", (text("q"),)),)).to_dict()
    assert "raw" not in d["messages"][0]["content"][0] and "citations" not in d["messages"][0]["content"][0]


def test_searches_are_priced_per_search_and_logged(machinery, log):
    row = Prices(input=2.0, output=10.0, web_search=0.01)
    u = Usage(input=1000, output=50, web_search_requests=2)
    assert row.cost_usd(u) == pytest.approx((1000 * 2.0 + 50 * 10.0) / 1e6 + 0.02)
    assert row.cost_usd(u, batch=True) == pytest.approx((1000 * 2.0 + 50 * 10.0) / 1e6 * row.batch_factor + 0.02)
    assert Prices(input=2.0, output=10.0).cost_usd(u) == pytest.approx((1000 * 2.0 + 50 * 10.0) / 1e6)
    tiered = Prices.from_row({"input": 1.0, "output": 1.0, "web_search": 0.01, "above": 10,
                              "over": {"input": 2.0, "output": 2.0}})
    assert tiered.cost_usd(Usage(input=100, web_search_requests=1)) == pytest.approx(100 * 2.0 / 1e6 + 0.01)
    with pytest.raises(ValueError, match="per search"):
        Prices.from_row({"input": 1.0, "output": 1.0, "web_search": -1})
    assert _usage_dict(Usage()) == {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "reasoning": 0,
                                    "cache_write_long": 0}
    prices = {**PRICES, "model-medium": Prices(input=2.0, output=10.0, web_search=0.01)}
    out = AnthropicProvider(machinery, log, client=StubClient(message=_answer()), prices=prices).call(
        req("q", model="model-medium"))
    assert out.cost_usd == pytest.approx((1000 * 2.0 + 50 * 10.0) / 1e6 + 0.01)
    calls = records(log, "model_call")
    assert calls[-1]["usage"]["web_search_requests"] == 1


def test_server_block_kind_takes_a_cache_mark_like_text():
    b = ContentBlock("server", raw={"type": "web_search_tool_result", "tool_use_id": "s", "content": []}, cache=True)
    r = ModelRequest(job="t", model="m", max_tokens=1, messages=(Message("user", (text("q"),)), Message("assistant", (b,)),
                                                                 Message("user", (text("q"),))))
    sent = build_params("m", r, supports_effort=False)["messages"][1]["content"][0]
    assert sent["cache_control"] == {"type": "ephemeral"} and sent["type"] == "web_search_tool_result"
