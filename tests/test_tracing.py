"""Vết của trợ lý và giới hạn công cụ: mỗi lượt hỏi truy được, mỗi giới hạn chặn đúng và để lại dấu."""

import json
import logging
import re
from datetime import date
from types import SimpleNamespace

import pytest

from stroke_advisor import agent, cli, config, tracing
from stroke_advisor.agent import Notice, StrokeAdvisor, ToolEvent, ToolPolicy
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


def _ends(tmp_path):
    return [event for event in _events(tmp_path) if event["event"] == "turn_end"]


def _with_usage(message, **usage):
    """Gắn số token như API báo: input_tokens là phần vào không đệm, hai trường cache_* cộng thêm."""
    message.usage = SimpleNamespace(**usage)
    return message


def _tool_rounds(count, **usage):
    """``count`` lượt trả lời, lượt nào cũng xin chạy thêm một kịch bản."""
    return [_with_usage(_message(_text("Thử."), _tool_use({"bmi": 20 + index}, block_id=f"toolu_{index}"),
                                 stop_reason="tool_use"), **usage) for index in range(count)]


def _trace_file(directory, *traces):
    """Tệp vết của hôm nay dựng tay: mỗi vết là (mã, kết cục), gồm turn_start và turn_end."""
    lines = []
    for index, (trace_id, outcome) in enumerate(traces):
        ts = f"2026-12-14T08:00:{index:02d}.000+00:00"
        lines += [{"ts": ts, "event": "turn_start", "trace_id": trace_id, "kind": "chat"},
                  {"ts": ts, "event": "turn_end", "trace_id": trace_id, "outcome": outcome,
                   "committed": outcome == "answered", "ms": 10}]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"agent-{date.today().isoformat()}.jsonl"
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    return path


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


def test_a_refused_tool_call_does_not_copy_model_text_into_the_trace(engine, profile, tmp_path):
    # Mô hình có cả hồ sơ trong ngữ cảnh: một lời gọi sai dạng có thể mang theo chữ về sức khỏe của người dùng.
    calls = lambda: (_message(_text("a"),  # noqa: E731
                              _tool_use({"age": "67 tuổi, tăng huyết áp, đang dùng amlodipine"}, block_id="toolu_1"),
                              _tool_use({"bmi": 24, "ghi chú: bệnh nhân tiểu đường": 1}, block_id="toolu_2"),
                              stop_reason="tool_use"), _message(_text("b")))
    tools = [item for item in _advisor(engine, profile, FakeClient(*calls()), tmp_path / "off").ask("?")
             if isinstance(item, ToolEvent)]
    assert [tool.error_kind for tool in tools] == ["invalid_profile", "invalid_profile"]
    assert "amlodipine" in tools[0].result["error"]          # mô hình vẫn nhận lời từ chối đầy đủ để tự sửa

    raw = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "off").glob("*.jsonl"))
    assert "amlodipine" not in raw and "tiểu đường" not in raw and "tăng huyết áp" not in raw
    first, second = [event for event in _events(tmp_path / "off") if event["event"] == "tool_call"]
    assert first["error_kind"] == "invalid_profile" and first["changed"] == ["age"] and "error" not in first
    assert second["changed"] == ["bmi"] and second["unknown_changes"] == 1

    list(_advisor(engine, profile, FakeClient(*calls()), tmp_path / "on", trace={"content": True}).ask("?"))
    raw = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "on").glob("*.jsonl"))
    assert "amlodipine" in raw and "tiểu đường" in raw


def test_an_unknown_tool_name_is_not_copied_into_the_trace(engine, profile, tmp_path):
    block = SimpleNamespace(type="tool_use", id="toolu_x", name="ghi lại: người này bị tiểu đường", input={})
    advisor = _advisor(engine, profile, FakeClient(_message(_text("a"), block, stop_reason="tool_use"), _message(_text("b"))),
                       tmp_path)
    tools = [item for item in advisor.ask("?") if isinstance(item, ToolEvent)]
    assert tools[0].error_kind == "unknown_tool"
    raw = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.jsonl"))
    assert "tiểu đường" not in raw and '"error_kind": "unknown_tool"' in raw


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


def test_the_session_budget_counts_input_read_from_and_written_to_the_cache(engine, profile, tmp_path):
    # Mọi yêu cầu đều gửi kèm cache_control, nên phần lớn token vào nằm ở hai trường cache_*, không ở input_tokens.
    # Trước 14/12/2026 trần chỉ cộng input_tokens + output_tokens (230 token một lần gọi thay vì 9.830).
    usage = dict(input_tokens=30, output_tokens=200, cache_read_input_tokens=9000, cache_creation_input_tokens=600)
    client = FakeClient(*[_with_usage(_message(_text("Trả lời.")), **usage) for _ in range(2)])
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_session_tokens=5000))
    list(advisor.ask("Câu một"))
    items = list(advisor.ask("Câu hai"))

    assert len(client.calls) == 1 and items == [Notice(agent._BUDGET)] and items[0].dropped
    (limit,) = [event for event in _events(tmp_path) if event["event"] == "limit"]
    assert limit["limit"] == "max_session_tokens" and limit["spent"] == 9830 and limit["cap"] == 5000
    assert [event["outcome"] for event in _ends(tmp_path)] == ["answered", "budget_exceeded"]


def test_the_session_budget_is_checked_before_every_api_call_of_a_question(engine, profile, tmp_path):
    # Trước 14/12/2026 trần chỉ được kiểm ở đầu câu hỏi: một câu hỏi nhiều lượt mô phỏng gọi API tới 7 lần.
    client = FakeClient(*_tool_rounds(6, input_tokens=400, output_tokens=200))
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_session_tokens=1000))
    items = list(advisor.ask("So sánh nhiều mức BMI"))

    assert len(client.calls) == 2                       # 600 rồi 1.200 token: lần gọi thứ ba bị chặn
    assert isinstance(items[-1], Notice) and items[-1].dropped and advisor.messages == []
    (limit,) = [event for event in _events(tmp_path) if event["event"] == "limit"]
    assert limit["limit"] == "max_session_tokens" and limit["round"] == 2 and limit["spent"] == 1200
    (end,) = _ends(tmp_path)
    assert end["outcome"] == "budget_exceeded" and end["committed"] is False and end["requests"] == 2


@pytest.mark.parametrize("value", ["50k", "1e5", "-1", "mười nghìn"])
def test_a_session_budget_that_cannot_be_read_blocks_the_api_instead_of_lifting_the_cap(
        engine, profile, tmp_path, monkeypatch, caplog, value):
    # Trước 14/12/2026 giá trị đặt sai lặng lẽ thành 0, tức là không có trần.
    monkeypatch.setenv("STROKE_ADVISOR_SESSION_TOKENS", value)
    with caplog.at_level(logging.WARNING):
        policy = ToolPolicy.from_settings()
    assert policy.max_session_tokens == agent.SESSION_TOKENS_INVALID
    assert "STROKE_ADVISOR_SESSION_TOKENS" in caplog.text

    client = FakeClient(_message(_text("Không được gọi tới.")))
    advisor = StrokeAdvisor(engine, profile, client=client, tracer=tracing.Tracer(tmp_path))   # policy theo .env
    items = list(advisor.ask("Vì sao?"))
    assert client.calls == [] and len(items) == 1 and items[0].dropped
    assert "STROKE_ADVISOR_SESSION_TOKENS" in items[0] and "không hợp lệ" in items[0]
    (limit,) = [event for event in _events(tmp_path) if event["event"] == "limit"]
    assert limit["limit"] == "max_session_tokens" and limit["invalid_setting"] is True
    assert _ends(tmp_path)[0]["outcome"] == "budget_exceeded" and _ends(tmp_path)[0]["requests"] == 0


def test_limit_settings_that_cannot_be_read_fall_back_to_a_limit_and_warn(monkeypatch, caplog):
    monkeypatch.setenv("STROKE_ADVISOR_MAX_TOOL_CALLS", "ba")
    monkeypatch.setenv("STROKE_ADVISOR_MAX_CHANGES", "0")
    monkeypatch.setenv("STROKE_ADVISOR_SESSION_TOKENS", " 20000 ")
    with caplog.at_level(logging.WARNING):
        policy = ToolPolicy.from_settings()
    assert (policy.max_calls_per_turn, policy.max_changes_per_call, policy.max_session_tokens) == (12, 1, 20000)
    assert "STROKE_ADVISOR_MAX_TOOL_CALLS" in caplog.text and "STROKE_ADVISOR_MAX_CHANGES=0" in caplog.text
    assert "STROKE_ADVISOR_SESSION_TOKENS" not in caplog.text
    monkeypatch.delenv("STROKE_ADVISOR_SESSION_TOKENS")
    assert ToolPolicy.from_settings().max_session_tokens == 0           # không đặt: không có trần, đúng mặc định


@pytest.mark.parametrize("value", ["0", "-3"])
def test_a_tool_limit_below_one_becomes_one_and_warns(monkeypatch, caplog, value):
    # Trước 14/12/2026 số 0 hay số âm lặng lẽ thành 1, không có cảnh báo nào dù docs/07 nói luôn có.
    monkeypatch.setenv("STROKE_ADVISOR_MAX_TOOL_CALLS", value)
    monkeypatch.setenv("STROKE_ADVISOR_MAX_CHANGES", value)
    monkeypatch.delenv("STROKE_ADVISOR_SESSION_TOKENS", raising=False)
    with caplog.at_level(logging.WARNING, logger="stroke_advisor.agent"):
        policy = ToolPolicy.from_settings()
    assert (policy.max_calls_per_turn, policy.max_changes_per_call) == (1, 1)
    assert f"STROKE_ADVISOR_MAX_TOOL_CALLS={value} nhỏ hơn 1" in caplog.text
    assert f"STROKE_ADVISOR_MAX_CHANGES={value} nhỏ hơn 1" in caplog.text

    caplog.clear()
    monkeypatch.setenv("STROKE_ADVISOR_MAX_TOOL_CALLS", "1")
    monkeypatch.setenv("STROKE_ADVISOR_MAX_CHANGES", "3")
    with caplog.at_level(logging.WARNING, logger="stroke_advisor.agent"):
        policy = ToolPolicy.from_settings()
    assert (policy.max_calls_per_turn, policy.max_changes_per_call) == (1, 3) and caplog.text == ""


@pytest.mark.parametrize(("last_round", "outcome"), [("answer", "answered"), ("empty", "no_answer"),
                                                     ("tool", "round_limit")])
def test_the_round_limit_is_traced_whenever_the_last_round_runs_without_tools(engine, profile, tmp_path,
                                                                             last_round, outcome):
    # Trước 14/12/2026 sự kiện limit của max_rounds chỉ được ghi khi lượt cuối (tool_choice "none") vẫn xin gọi công
    # cụ - điều API gần như không làm - nên giới hạn này không bao giờ hiện trong vết, kể cả khi lượt cuối trống trơn.
    last = {"answer": _message(_text("Tóm lại các kịch bản.")), "empty": _message(),
            "tool": _message(_tool_use({"bmi": 30}, block_id="toolu_x"), stop_reason="tool_use")}[last_round]
    client = FakeClient(*_tool_rounds(2), last)
    list(_advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_rounds=2)).ask("Thử nhiều kịch bản"))

    events = _events(tmp_path)
    (limit,) = [event for event in events if event["event"] == "limit"]
    assert limit["limit"] == "max_rounds" and limit["rounds"] == 2
    calls = [event for event in events if event["event"] == "llm_call"]
    assert [call["tools_offered"] for call in calls] == [True, True, False]
    assert events.index(limit) == events.index(calls[-1]) - 1          # ngay trước lần gọi không kèm công cụ
    assert _ends(tmp_path)[0]["outcome"] == outcome


def test_a_question_answered_within_the_rounds_leaves_no_round_limit(engine, profile, tmp_path):
    client = FakeClient(*_tool_rounds(1), _message(_text("Xong.")))
    list(_advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_rounds=2)).ask("?"))
    assert [event for event in _events(tmp_path) if event["event"] == "limit"] == []
    assert _ends(tmp_path)[0]["outcome"] == "answered"


def test_the_round_limit_notice_names_the_rounds_of_the_policy(engine, profile, tmp_path):
    # Trước 14/12/2026 lời báo luôn nêu hằng số MAX_TOOL_ROUNDS (6) dù policy đặt số khác.
    client = FakeClient(*_tool_rounds(3))
    advisor = _advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_rounds=2))
    items = list(advisor.ask("Thử thật nhiều kịch bản"))

    assert len(client.calls) == 3 and client.calls[-1]["tool_choice"] == {"type": "none"}
    notice = items[-1]
    assert isinstance(notice, Notice) and "giới hạn 2 lượt mô phỏng" in notice
    assert f"giới hạn {agent.MAX_TOOL_ROUNDS} lượt" not in notice
    (limit,) = [event for event in _events(tmp_path) if event["event"] == "limit"]
    assert limit["limit"] == "max_rounds" and limit["rounds"] == 2
    assert _ends(tmp_path)[0]["outcome"] == "round_limit"


def test_errors_and_abandoned_turns_are_closed_in_the_trace(engine, profile, tmp_path):
    advisor = _advisor(engine, profile, FakeClient(RuntimeError("mạng hỏng")), tmp_path)
    with pytest.raises(RuntimeError):
        list(advisor.ask("?"))
    stream = _advisor(engine, profile, FakeClient(_message(_text("a"), _text("b"))), tmp_path).ask("?")
    next(stream)
    stream.close()

    ends = [event for event in _events(tmp_path) if event["event"] == "turn_end"]
    assert [event["outcome"] for event in ends] == ["error", "abandoned"] and ends[0]["error"] == "RuntimeError"


def _stop_at_the_notice(stream):
    """Người gọi coi lời báo là hết câu trả lời và đóng generator ngay tại đó."""
    for item in stream:
        if isinstance(item, Notice):
            stream.close()
            return item
    raise AssertionError("lượt hỏi không kết thúc bằng lời báo")


def test_stopping_at_the_final_notice_keeps_the_outcome_already_decided(engine, profile, tmp_path):
    # Trước 14/12/2026 kết cục chỉ được trả về sau lời báo cuối, nên đóng generator ở đó ghi "abandoned".
    truncated = _advisor(engine, profile, FakeClient(_message(_text("Rất dài..."), stop_reason="max_tokens")), tmp_path)
    _stop_at_the_notice(truncated.ask("Giải thích kỹ giúp tôi"))
    _stop_at_the_notice(_advisor(engine, profile, FakeClient(_message(_text("x"), stop_reason="refusal")),
                                 tmp_path).ask("?"))
    budget = _advisor(engine, profile, FakeClient(_with_usage(_message(_text("Trả lời.")), input_tokens=900,
                                                              output_tokens=200)),
                      tmp_path, policy=ToolPolicy(max_session_tokens=1000))
    list(budget.ask("Câu một"))
    _stop_at_the_notice(budget.ask("Câu hai"))

    assert [(end["outcome"], end["committed"]) for end in _ends(tmp_path)] == [
        ("answered_truncated", True), ("refused", False), ("answered", True), ("budget_exceeded", False)]
    assert len(truncated.messages) == 2                 # câu trả lời bị cắt vẫn được ghi vào lịch sử, đúng như vết nói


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


def test_the_summary_counts_cached_input_tokens_like_the_chat_footer(engine, profile, tmp_path, capsys):
    # Trước 14/12/2026 `trace summary` chỉ cộng input_tokens: thấp hơn dòng "token vào" của lệnh chat.
    message = _with_usage(_message(_text("Trả lời.")), input_tokens=200, output_tokens=100,
                          cache_read_input_tokens=80, cache_creation_input_tokens=1500)
    advisor = _advisor(engine, profile, FakeClient(message), tmp_path)
    list(advisor.ask("?"))

    summary = tracing.summarize(_events(tmp_path))
    assert (summary["input_tokens"], summary["cache_read_input_tokens"], summary["cache_creation_input_tokens"],
            summary["output_tokens"]) == (200, 80, 1500, 100)
    assert summary["input_tokens_total"] == 1780 and "1.780 token vào" in cli._usage_line(advisor)
    assert cli.main(["trace", "summary", "--dir", str(tmp_path)]) == 0
    assert ("Token: vào 1.780 (trong đó 80 đọc lại từ bộ nhớ đệm, 1.500 ghi vào bộ nhớ đệm), ra 100"
            in capsys.readouterr().out)
    assert cli.main(["trace", "summary", "--as-json", "--dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["input_tokens_total"] == 1780


def test_trace_list_as_json_applies_the_same_filters_as_the_table(tmp_path, capsys):
    # Trước 14/12/2026 --as-json trả mọi vết, bỏ qua --errors và --limit.
    _trace_file(tmp_path, ("tr_a1", "answered"), ("tr_a2", "answered"), ("tr_r1", "refused"),
                ("tr_a3", "answered"), ("tr_e1", "error"))

    def listed(*options):
        assert cli.main(["trace", "list", "--dir", str(tmp_path), "--as-json", *options]) == 0
        return [row["trace_id"] for row in json.loads(capsys.readouterr().out)]

    assert listed() == ["tr_a1", "tr_a2", "tr_r1", "tr_a3", "tr_e1"]
    assert listed("--errors") == ["tr_r1", "tr_e1"]
    assert listed("--limit", "2") == ["tr_a3", "tr_e1"]
    assert listed("--errors", "--limit", "1") == ["tr_e1"]
    assert cli.main(["trace", "list", "--errors", "--dir", str(tmp_path)]) == 0
    table = capsys.readouterr().out
    assert "tr_r1" in table and "tr_e1" in table and "tr_a1" not in table
    assert cli.main(["trace", "list", "--as-json", "--dir", str(tmp_path / "trong")]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_trace_show_refuses_a_prefix_that_matches_several_traces(tmp_path, capsys):
    # Trước 14/12/2026 một phần đầu khớp nhiều vết in lẫn sự kiện của các vết vào nhau như một lượt.
    _trace_file(tmp_path, ("tr_3b488132694e", "answered"), ("tr_3af4e318f6e1", "refused"))
    assert cli.main(["trace", "show", "tr_3", "--dir", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert "khớp với 2 vết" in error and "tr_3b488132694e" in error and "tr_3af4e318f6e1" in error

    assert cli.main(["trace", "show", "tr_3b", "--dir", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert shown.count("turn_start") == 1 and "outcome=answered" in shown and "refused" not in shown
    assert cli.main(["trace", "show", "tr_3af4e318f6e1", "--as-json", "--dir", str(tmp_path)]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 2 and {line["trace_id"] for line in lines} == {"tr_3af4e318f6e1"}
    assert cli.main(["trace", "show", "tr_khong_co", "--dir", str(tmp_path)]) == 2


@pytest.mark.parametrize("options", [
    ["list", "--limit", "0"], ["list", "--limit", "-1"], ["summary", "--days", "0"], ["summary", "--days", "-5"],
    ["summary", "--days", "800000"], ["show", "tr_a1", "--days", "3651"],
])
def test_trace_rejects_numbers_outside_their_range(tmp_path, capsys, options):
    # Trước 14/12/2026: --limit 0 in mọi dòng, --days 0 hay âm vẫn chạy với tiêu đề sai, --days rất lớn ra traceback.
    _trace_file(tmp_path, ("tr_a1", "answered"))
    assert cli.main(["trace", *options, "--dir", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("Lỗi: --") and "Traceback" not in error
    assert cli.main(["trace", "summary", "--days", "3650", "--dir", str(tmp_path)]) == 0
    assert "Số lượt hỏi: 1" in capsys.readouterr().out
    assert [event["trace_id"] for event in tracing.read_events(tmp_path, days=10 ** 10)] == ["tr_a1", "tr_a1"]


def test_damaged_lines_in_a_trace_file_are_skipped_not_fatal(tmp_path, capsys):
    # Trước 14/12/2026 một dòng bị cắt giữa chữ "ạ" (UnicodeDecodeError) hay thiếu "event" (KeyError) làm hỏng mọi
    # lệnh trace của cả ngày đó.
    path = _trace_file(tmp_path, ("tr_tot", "answered"))
    with path.open("ab") as file:
        file.write(b'{"trace_id": "tr_thieu"}\n')                                  # sửa tay, thiếu event và ts
        file.write(b'{"event": "turn_end", "trace_id": "tr_thieu_ts"}\n[1, 2]\n\n')
        file.write('{"ts": "2026-12-14T08:01:00", "event": "turn_start", "trace_id": "tr_cat", "q": "h'.encode()
                   + "ạ".encode()[:2])                                          # ghi bị cắt giữa một ký tự
    assert {event["trace_id"] for event in tracing.read_events(tmp_path, days=1)} == {"tr_tot"}
    for action in (["summary"], ["list"], ["list", "--as-json"], ["show", "tr_tot"]):
        assert cli.main(["trace", *action, "--dir", str(tmp_path)]) == 0, action
    assert "tr_tot" in capsys.readouterr().out


def test_trace_lines_with_fields_of_the_wrong_type_do_not_break_the_commands(tmp_path, capsys):
    # Trước 14/12/2026 trace_id, kind hay outcome là null (tệp sửa tay) làm `trace list` lỗi TypeError, và outcome là
    # một đối tượng làm `trace summary` lỗi "unhashable type", dù docs/07 nói dòng hỏng không làm hỏng lệnh.
    path = _trace_file(tmp_path, ("tr_tot", "answered"))
    ts = "2026-12-14T09:00:00.000+00:00"
    damaged = [
        {"ts": ts, "event": "turn_end", "trace_id": None, "outcome": "answered"},
        {"ts": ts, "event": "turn_end", "trace_id": 123, "outcome": "answered"},
        {"ts": ts, "event": "turn_end", "trace_id": "", "outcome": "answered"},
        {"ts": ts, "event": "turn_start", "trace_id": "tr_kind", "kind": None},
        {"ts": ts, "event": "turn_end", "trace_id": "tr_null", "outcome": None, "ms": {"a": 1}},
        {"ts": ts, "event": "turn_end", "trace_id": "tr_dict", "outcome": {"a": 1}, "ms": "abc",
         "input_tokens": float("inf"), "output_tokens": [1]},             # json.dumps ghi Infinity
        {"ts": ts, "event": "limit", "trace_id": "tr_dict", "limit": ["x"]},
    ]
    with path.open("a", encoding="utf-8") as file:
        file.write("".join(json.dumps(line) + "\n" for line in damaged))

    rows = {row["trace_id"]: row for row in map(tracing.overview, tracing.group_traces(
        tracing.read_events(tmp_path, days=1)).values())}
    assert set(rows) == {"tr_tot", "tr_kind", "tr_null", "tr_dict"}
    assert (rows["tr_kind"]["kind"], rows["tr_kind"]["outcome"]) == ("?", "open")
    assert (rows["tr_null"]["outcome"], rows["tr_null"]["ms"]) == ("?", None)
    assert (rows["tr_dict"]["outcome"], rows["tr_dict"]["ms"], rows["tr_dict"]["input_tokens"],
            rows["tr_dict"]["output_tokens"]) == ("?", None, 0, 0)
    for action in (["summary"], ["summary", "--as-json"], ["list"], ["list", "--errors"], ["list", "--as-json"],
                   ["show", "tr_dict"], ["show", "tr_kind"]):
        assert cli.main(["trace", *action, "--dir", str(tmp_path)]) == 0, action
    out = capsys.readouterr().out
    assert "Kết cục không rõ trong tệp vết (?): 2" in out and "Chưa kết thúc (tiến trình bị tắt giữa chừng): 1" in out


@pytest.mark.parametrize(("value", "content"), [
    ("1", True), ("true", True), ("Có", True), ("bật", True),
    (" 0 ", False), ("off", False), ("", False), ("n", False), ("none", False), ("disabled", False), ("0#x", False),
])
def test_content_recording_is_on_only_for_an_explicit_yes(monkeypatch, tmp_path, value, content):
    # Trước 14/12/2026 mọi giá trị không nằm trong danh sách "tắt" (n, none, disabled...) đều bật ghi dữ liệu sức khoẻ.
    monkeypatch.setenv("STROKE_ADVISOR_TRACE", "1")
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_CONTENT", value)
    tracer = tracing.default_tracer()
    assert tracer.enabled and tracer.content is content


def test_an_unknown_switch_value_keeps_the_default_and_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(tracing, "_warned_settings", set())
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("STROKE_ADVISOR_TRACE", "tắt")
    assert not tracing.default_tracer().enabled
    monkeypatch.setenv("STROKE_ADVISOR_TRACE", "disabled")
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_CONTENT", "nope")
    with caplog.at_level(logging.WARNING):
        tracer = tracing.default_tracer()
    assert tracer.enabled and not tracer.content                       # vết vẫn ghi, nội dung vẫn không
    assert "STROKE_ADVISOR_TRACE='disabled'" in caplog.text and "STROKE_ADVISOR_TRACE_CONTENT='nope'" in caplog.text


def test_a_relative_trace_dir_is_taken_from_the_project_not_the_working_directory(monkeypatch, tmp_path):
    # Trước 14/12/2026 dòng mẫu "instance/traces" của .env.example ghi vết vào thư mục đang đứng khi chạy lệnh.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("STROKE_ADVISOR_TRACE_DIR", raising=False)
    default = tracing.default_directory()
    assert default == config.PROJECT_ROOT / "instance" / "traces" and default.is_absolute()
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_DIR", "instance/traces")
    assert tracing.default_directory() == default
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_DIR", str(tmp_path / "vet"))
    assert tracing.default_directory() == tmp_path / "vet"


def test_env_example_shows_the_real_defaults_of_the_assistant_settings(monkeypatch):
    text = (config.PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    shown = dict(re.findall(r"^# (STROKE_ADVISOR_\w+)=(\S+)", text, flags=re.MULTILINE))
    policy = ToolPolicy()
    assert shown["STROKE_ADVISOR_MAX_TOOL_CALLS"] == str(policy.max_calls_per_turn)
    assert shown["STROKE_ADVISOR_MAX_CHANGES"] == str(policy.max_changes_per_call)
    assert shown["STROKE_ADVISOR_SESSION_TOKENS"] == str(policy.max_session_tokens)
    assert (shown["STROKE_ADVISOR_TRACE"], shown["STROKE_ADVISOR_TRACE_CONTENT"]) == ("1", "0")
    assert shown["STROKE_ADVISOR_TRACE_DAYS"] == "30"
    monkeypatch.setenv("STROKE_ADVISOR_TRACE_DIR", shown["STROKE_ADVISOR_TRACE_DIR"])   # bỏ dấu # thì vẫn như mặc định
    assert tracing.default_directory() == config.PROJECT_ROOT / "instance" / "traces"


def test_the_limits_table_names_exactly_the_settings_the_code_reads():
    # docs/07 từng nói mọi giới hạn đổi được bằng .env và đều để lại sự kiện limit, kể cả giới hạn số ảnh.
    doc = (config.PROJECT_ROOT / "docs" / "07_quan_ly_tro_ly_ai.md").read_text(encoding="utf-8")
    section = doc.split("## 2.", 1)[1].split("## 3.", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    assert {name for row in rows for name in re.findall(r"STROKE_ADVISOR_\w+", row)} == {
        "STROKE_ADVISOR_MAX_TOOL_CALLS", "STROKE_ADVISOR_MAX_CHANGES", "STROKE_ADVISOR_SESSION_TOKENS"}
    assert [row.split("`")[1] for row in rows[:5]] == ["allowed_tools", "max_rounds", "max_calls_per_turn",
                                                       "max_changes_per_call", "max_session_tokens"]
    assert all(hasattr(ToolPolicy, row.split("`")[1]) for row in rows[:5])
    image_row = next(row for row in section.splitlines() if "MAX_IMAGES" in row)
    assert "không có vết" in image_row


def documented_event_fields() -> dict[str, set[str]]:
    """Bảng sự kiện ở docs/07 mục 3: tên sự kiện -> các trường được nêu (trong dấu `). Dùng cả ở test_record_reader."""
    doc = (config.PROJECT_ROOT / "docs" / "07_quan_ly_tro_ly_ai.md").read_text(encoding="utf-8")
    section = doc.split("## 3.", 1)[1].split("## 4.", 1)[0]
    rows = [line.split("|") for line in section.splitlines() if line.startswith("| `")]
    return {cells[1].strip().strip("`"): set(re.findall(r"`(\w+)`", cells[3])) for cells in rows}


def undocumented_fields(events) -> dict[str, set[str]]:
    """Trường mà vết thật ghi nhưng bảng ở docs/07 không nêu. Bốn trường token được mục 3 giải thích riêng."""
    documented = documented_event_fields()
    missing: dict[str, set[str]] = {}
    for event in events:
        if event["event"] == "limit":                  # "limit, và ngữ cảnh": ngữ cảnh đổi theo từng giới hạn
            continue
        extra = set(event) - {"ts", "event", "trace_id", *tracing.TOKEN_FIELDS} - documented[event["event"]]
        if extra:
            missing.setdefault(event["event"], set()).update(extra)
    return missing


def test_the_event_table_names_every_field_a_chat_trace_writes(engine, profile, tmp_path):
    # docs/07 từng thiếu `unknown_changes` của tool_call (thêm khi sửa lỗi chép chữ của mô hình vào vết).
    client = FakeClient(
        _message(_text("a"), _tool_use({"bmi": 24, "khong_co": 1}, block_id="toolu_1"),
                 _tool_use({"bmi": 24}, block_id="toolu_2", name="simulate_risk"), stop_reason="tool_use"),
        _message(_text("b")))
    list(_advisor(engine, profile, client, tmp_path, policy=ToolPolicy(max_calls_per_turn=1)).ask("?"))
    with pytest.raises(RuntimeError):
        list(_advisor(engine, profile, FakeClient(RuntimeError("mạng hỏng")), tmp_path).ask("?"))

    events = _events(tmp_path)
    assert {"turn_start", "llm_call", "tool_call", "limit", "turn_end"} <= {event["event"] for event in events}
    assert any("unknown_changes" in event and "error" in event for event in events if event["event"] == "tool_call")
    assert undocumented_fields(events) == {}
