"""Vết của trợ lý và giới hạn công cụ: mỗi lượt hỏi truy được, mỗi giới hạn chặn đúng và để lại dấu."""

import json
from types import SimpleNamespace

import pytest

from stroke_advisor import agent, cli, tracing
from stroke_advisor.agent import StrokeAdvisor, ToolEvent, ToolPolicy
from stroke_advisor.schema import SAMPLE_PROFILES
from test_agent import FakeClient, _message, _text, _tool_use


@pytest.fixture()
def profile():
    return dict(next(iter(SAMPLE_PROFILES.values())))


def _advisor(engine, profile, client, tmp_path, **options):
    return StrokeAdvisor(engine, profile, client=client, tracer=tracing.Tracer(tmp_path, **options.pop("trace", {})),
                         **options)


def _events(tmp_path):
    return list(tracing.read_events(tmp_path, days=1))


def test_a_turn_with_a_tool_call_leaves_a_complete_trace(engine, profile, tmp_path):
    client = FakeClient(
        _message(_text("Để tôi mô phỏng."), _tool_use({"bmi": 24}), stop_reason="tool_use"),
        _message(_text("Kết quả như sau.")),
    )
    advisor = _advisor(engine, profile, client, tmp_path)
    list(advisor.ask("Nếu giảm cân thì sao?"))

    events = _events(tmp_path)
    assert [event["event"] for event in events] == ["turn_start", "llm_call", "tool_call", "llm_call", "turn_end"]
    assert {event["trace_id"] for event in events} == {advisor.last_trace_id}
    assert events[0]["session_id"] == advisor.session_id and events[0]["kind"] == "chat"
    assert events[1]["stop_reason"] == "tool_use" and events[1]["tool_uses"] == 1
    assert events[2]["tool"] == "simulate_risk" and events[2]["changed"] == ["bmi"] and not events[2]["is_error"]
    assert events[-1]["outcome"] == "answered" and events[-1]["committed"] is True and events[-1]["requests"] == 2


def test_traces_hold_no_health_data_unless_content_is_switched_on(engine, profile, tmp_path):
    question = "Tôi bị tăng huyết áp, nếu BMI còn 24 thì sao?"
    responses = lambda: (_message(_text("a"), _tool_use({"bmi": 24}), stop_reason="tool_use"), _message(_text("b")))  # noqa: E731
    list(_advisor(engine, profile, FakeClient(*responses()), tmp_path / "off").ask(question))
    raw = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "off").glob("*.jsonl"))
    assert question not in raw and "risk_before" not in raw and '"arguments"' not in raw
    assert f'"question_chars": {len(question)}' in raw

    list(_advisor(engine, profile, FakeClient(*responses()), tmp_path / "on", trace={"content": True}).ask(question))
    raw = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "on").glob("*.jsonl"))
    assert question in raw and "risk_before" in raw


def test_the_per_turn_tool_limit_refuses_extra_calls_and_is_traced(engine, profile, tmp_path):
    calls = [_tool_use({"bmi": 20 + index}, block_id=f"toolu_{index}") for index in range(3)]
    client = FakeClient(_message(_text("Thử ba kịch bản."), *calls, stop_reason="tool_use"), _message(_text("Xong.")))
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_calls_per_turn=2))
    tools = [item for item in advisor.ask("So sánh ba mức BMI") if isinstance(item, ToolEvent)]

    assert [tool.is_error for tool in tools] == [False, False, True] and tools[2].error_kind == "limit"
    # Lời gọi bị từ chối vẫn có tool_result, nên lịch sử gửi lại cho API hợp lệ.
    assert len(client.calls[1]["messages"][-1]["content"]) == 3
    limits = [event for event in _events(tmp_path) if event["event"] == "limit"]
    assert [event["limit"] for event in limits] == ["max_calls_per_turn"]


def test_a_scenario_with_too_many_changes_is_refused(engine, profile, tmp_path):
    client = FakeClient(_message(_text("x"), _tool_use({"bmi": 24, "age": 50}), stop_reason="tool_use"),
                        _message(_text("y")))
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_changes_per_call=1))
    tools = [item for item in advisor.ask("?") if isinstance(item, ToolEvent)]
    assert tools[0].is_error and tools[0].error_kind == "limit"
    assert [e["limit"] for e in _events(tmp_path) if e["event"] == "limit"] == ["max_changes_per_call"]


def test_a_tool_that_is_not_allowed_is_neither_offered_nor_run(engine, profile, tmp_path):
    client = FakeClient(_message(_text("x"), _tool_use({"bmi": 24}), stop_reason="tool_use"), _message(_text("y")))
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(allowed_tools=()))
    tools = [item for item in advisor.ask("?") if isinstance(item, ToolEvent)]
    assert client.calls[0]["tools"] == [] and tools[0].is_error and tools[0].error_kind == "not_allowed"


def test_the_session_token_budget_stops_before_calling_the_api(engine, profile, tmp_path):
    usage = SimpleNamespace(input_tokens=900, output_tokens=200)
    first = _message(_text("Trả lời."))
    first.usage = usage
    client = FakeClient(first)
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_session_tokens=1000))
    list(advisor.ask("Câu một"))
    items = list(advisor.ask("Câu hai"))

    assert len(client.calls) == 1 and isinstance(items[0], agent.Notice) and items[0].dropped
    ends = [event for event in _events(tmp_path) if event["event"] == "turn_end"]
    assert [event["outcome"] for event in ends] == ["answered", "budget_exceeded"]
    assert ends[0]["input_tokens"] == 900 and ends[1]["requests"] == 0


def test_errors_and_abandoned_turns_are_closed_in_the_trace(engine, profile, tmp_path):
    advisor = _advisor(engine, profile, FakeClient(RuntimeError("mạng hỏng")), tmp_path)
    with pytest.raises(RuntimeError):
        list(advisor.ask("?"))
    stream = _advisor(engine, profile, FakeClient(_message(_text("a"), _text("b"))), tmp_path).ask("?")
    next(stream)
    stream.close()

    ends = [event for event in _events(tmp_path) if event["event"] == "turn_end"]
    assert [event["outcome"] for event in ends] == ["error", "abandoned"] and ends[0]["error"] == "RuntimeError"


def test_a_tracer_that_cannot_write_never_breaks_an_answer(engine, profile, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("không phải thư mục")
    advisor = _advisor(engine, profile, FakeClient(_message(_text("Vẫn trả lời."))), blocked)
    assert "".join(item for item in advisor.ask("?") if isinstance(item, str)) == "Vẫn trả lời."


def test_old_trace_files_are_deleted_and_summary_counts_what_happened(engine, profile, tmp_path, capsys):
    old = tmp_path / "agent-2020-01-01.jsonl"
    old.write_text(json.dumps({"ts": "2020-01-01T00:00:00", "event": "turn_start", "trace_id": "tr_old"}) + "\n")
    client = FakeClient(_message(_text("x"), _tool_use({"khong_co": 1}), stop_reason="tool_use"), _message(_text("y")),
                        _message(_text("z"), stop_reason="refusal"))
    advisor = _advisor(engine, profile, client, tmp_path, trace={"keep_days": 30})
    list(advisor.ask("một"))
    list(advisor.ask("hai"))

    assert not old.exists()
    summary = tracing.summarize(_events(tmp_path))
    assert summary["traces"] == 2 and summary["outcomes"] == {"answered": 1, "refused": 1}
    assert summary["tool_calls"] == 1 and summary["tool_errors"] == 1 and summary["answered_share"] == 0.5

    assert cli.main(["trace", "summary", "--dir", str(tmp_path)]) == 0
    assert "Số lượt hỏi: 2" in capsys.readouterr().out
    assert cli.main(["trace", "list", "--errors", "--dir", str(tmp_path)]) == 0
    assert "refused" in capsys.readouterr().out
    assert cli.main(["trace", "show", advisor.last_trace_id, "--dir", str(tmp_path)]) == 0
    assert "turn_end" in capsys.readouterr().out
