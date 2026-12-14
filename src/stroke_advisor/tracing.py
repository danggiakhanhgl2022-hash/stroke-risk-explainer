"""Vết (trace) của trợ lý LLM: mỗi lần suy luận để lại bản ghi truy được, gỡ lỗi được, giám sát được.

Mỗi câu hỏi gửi tới trợ lý là một **vết** có mã riêng (``trace_id``), gồm các sự kiện theo thứ tự:

    turn_start -> (llm_call -> tool_call* )* -> [limit] -> turn_end

* ``llm_call``: một lần gọi API - mô hình thực sự trả lời, lý do dừng, số token, thời gian, mã yêu cầu của API.
* ``tool_call``: một lần mô hình gọi công cụ - tên, yếu tố bị đổi, có lỗi không, vì sao, mất bao lâu.
* ``limit``: một giới hạn (xem ``agent.ToolPolicy``) đã chặn điều gì.
* ``turn_end``: kết cục của cả lượt (``OUTCOMES``), có được ghi vào cuộc trò chuyện không, tổng token và thời gian.

Vết được ghi thành tệp JSONL theo ngày trong ``instance/traces`` (mỗi dòng một sự kiện), tự xoá sau
``STROKE_ADVISOR_TRACE_DAYS`` ngày. **Mặc định vết không chứa dữ liệu sức khoẻ**: câu hỏi, câu trả lời và giá trị
của hồ sơ chỉ được ghi dưới dạng độ dài và tên yếu tố. Đặt ``STROKE_ADVISOR_TRACE_CONTENT=1`` khi cần gỡ lỗi trên
máy của mình để ghi thêm nguyên văn câu hỏi, giá trị gửi cho công cụ và kết quả công cụ.

Thiết lập (biến môi trường hoặc tệp ``.env``):

    STROKE_ADVISOR_TRACE=0            tắt ghi vết
    STROKE_ADVISOR_TRACE_DIR=...      thư mục ghi (mặc định instance/traces)
    STROKE_ADVISOR_TRACE_DAYS=30      số ngày giữ tệp
    STROKE_ADVISOR_TRACE_CONTENT=1    ghi cả nội dung (chỉ dùng khi gỡ lỗi)

Ghi vết không bao giờ được làm hỏng một câu trả lời: mọi lỗi ghi tệp đều bị nuốt và chỉ báo một lần qua logging.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from . import config

logger = logging.getLogger(__name__)

# Kết cục của một lượt hỏi-đáp. "answered" và "answered_truncated" là lượt người dùng nhận được câu trả lời.
OUTCOMES = {
    "answered": "Trả lời trọn vẹn",
    "answered_truncated": "Trả lời nhưng bị cắt vì quá dài",
    "refused": "Mô hình từ chối",
    "cut_off": "Bị cắt trước khi có câu trả lời",
    "no_answer": "Kết thúc mà không có chữ nào",
    "round_limit": "Hết lượt gọi công cụ mà chưa trả lời",
    "budget_exceeded": "Phiên đã hết hạn mức token",
    "error": "Lỗi khi gọi API",
    "abandoned": "Người dùng bỏ dở giữa chừng",
}
GOOD_OUTCOMES = ("answered", "answered_truncated")
_OFF_WORDS = {"0", "false", "no", "off", "khong", "không", "tat", "tắt"}
_FILE_PREFIX = "agent-"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Tracer:
    """Ghi sự kiện thành JSONL theo ngày. An toàn với nhiều luồng; ``directory=None`` là tắt."""

    def __init__(self, directory: Path | str | None, *, content: bool = False, keep_days: int = 30) -> None:
        self.directory = Path(directory) if directory else None
        self.content = content          # có ghi nguyên văn câu hỏi, giá trị, kết quả công cụ hay không
        self.keep_days = keep_days
        self._lock = threading.Lock()
        self._warned = False
        self._pruned_on: date | None = None

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def emit(self, event: str, trace_id: str, **fields: Any) -> None:
        if self.directory is None:
            return
        record = {"ts": _now(), "event": event, "trace_id": trace_id, **fields}
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                today = date.today()
                if self._pruned_on != today:
                    self._prune(today)
                with (self.directory / f"{_FILE_PREFIX}{today.isoformat()}.jsonl").open("a", encoding="utf-8") as file:
                    file.write(line + "\n")
        except Exception as error:  # noqa: BLE001 - ghi vết hỏng không được làm hỏng câu trả lời
            if not self._warned:
                self._warned = True
                logger.warning("Không ghi được vết của trợ lý vào %s: %s", self.directory, error)

    def _prune(self, today: date) -> None:
        self._pruned_on = today
        oldest = today - timedelta(days=self.keep_days)
        for path in self.directory.glob(f"{_FILE_PREFIX}*.jsonl"):
            try:
                if date.fromisoformat(path.stem[len(_FILE_PREFIX):]) < oldest:
                    path.unlink()
            except (ValueError, OSError):
                continue


def default_directory() -> Path:
    return Path(config.setting("STROKE_ADVISOR_TRACE_DIR", str(config.PROJECT_ROOT / "instance" / "traces")))


def default_tracer() -> Tracer:
    """Bộ ghi vết theo thiết lập hiện tại (đọc lúc gọi, để kiểm thử và ``.env`` đổi được)."""
    if config.setting("STROKE_ADVISOR_TRACE", "1").strip().lower() in _OFF_WORDS:
        return Tracer(None)
    try:
        days = max(1, int(config.setting("STROKE_ADVISOR_TRACE_DAYS", "30")))
    except ValueError:
        days = 30
    content = config.setting("STROKE_ADVISOR_TRACE_CONTENT", "0").strip().lower() not in _OFF_WORDS
    return Tracer(default_directory(), content=content, keep_days=days)


class Stopwatch:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    def ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)


# --- Đọc lại vết ---------------------------------------------------------------
def read_events(directory: Path | str | None = None, days: int = 7) -> Iterator[dict[str, Any]]:
    """Mọi sự kiện của ``days`` ngày gần nhất, cũ trước mới sau. Dòng hỏng bị bỏ qua."""
    directory = Path(directory) if directory else default_directory()
    oldest = date.today() - timedelta(days=max(1, days) - 1)
    for path in sorted(directory.glob(f"{_FILE_PREFIX}*.jsonl")):
        try:
            if date.fromisoformat(path.stem[len(_FILE_PREFIX):]) < oldest:
                continue
        except ValueError:
            continue
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and "trace_id" in record:
                    yield record


def group_traces(events: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    traces: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        traces.setdefault(str(event["trace_id"]), []).append(dict(event))
    return traces


def overview(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Một dòng tóm tắt của một vết. Vết chưa có ``turn_end`` (tiến trình bị tắt giữa chừng) mang kết cục "open"."""
    start = next((e for e in trace if e["event"] == "turn_start"), {})
    end = next((e for e in trace if e["event"] == "turn_end"), {})
    tools = [e for e in trace if e["event"] == "tool_call"]
    return {
        "trace_id": trace[0]["trace_id"], "ts": trace[0]["ts"], "kind": start.get("kind", "?"),
        "session_id": start.get("session_id"), "outcome": end.get("outcome", "open"),
        "ms": end.get("ms"), "llm_calls": sum(e["event"] == "llm_call" for e in trace),
        "tool_calls": len(tools), "tool_errors": sum(bool(e.get("is_error")) for e in tools),
        "limits": [e.get("limit") for e in trace if e["event"] == "limit"],
        "input_tokens": end.get("input_tokens", 0), "output_tokens": end.get("output_tokens", 0),
        "error": end.get("error"),
    }


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))])


def summarize(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Số liệu giám sát của một giai đoạn: tỉ lệ trả lời được, lỗi, giới hạn bị chạm, độ trễ, token."""
    rows = [overview(trace) for trace in group_traces(events).values()]
    outcomes: dict[str, int] = {}
    limits: dict[str, int] = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        for name in row["limits"]:
            limits[str(name)] = limits.get(str(name), 0) + 1
    latency = [row["ms"] for row in rows if isinstance(row["ms"], (int, float))]
    tool_calls = sum(row["tool_calls"] for row in rows)
    tool_errors = sum(row["tool_errors"] for row in rows)
    good = sum(outcomes.get(name, 0) for name in GOOD_OUTCOMES)
    return {
        "traces": len(rows),
        "answered_share": good / len(rows) if rows else None,
        "outcomes": dict(sorted(outcomes.items(), key=lambda item: -item[1])),
        "limits_hit": limits,
        "llm_calls": sum(row["llm_calls"] for row in rows),
        "tool_calls": tool_calls, "tool_errors": tool_errors,
        "tool_error_share": tool_errors / tool_calls if tool_calls else None,
        "latency_ms_p50": _quantile(latency, 0.5), "latency_ms_p95": _quantile(latency, 0.95),
        "input_tokens": sum(int(row["input_tokens"] or 0) for row in rows),
        "output_tokens": sum(int(row["output_tokens"] or 0) for row in rows),
    }
