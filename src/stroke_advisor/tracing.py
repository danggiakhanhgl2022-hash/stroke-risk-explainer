"""Vết (trace) của trợ lý LLM: mỗi lần suy luận để lại bản ghi truy được, gỡ lỗi được, giám sát được.

Mỗi câu hỏi gửi tới trợ lý là một **vết** có mã riêng (``trace_id``), gồm các sự kiện theo thứ tự:

    turn_start -> (llm_call -> tool_call* )* -> turn_end

* ``llm_call``: một lần gọi API - mô hình thực sự trả lời, lý do dừng, số token, thời gian, mã yêu cầu của API.
* ``tool_call``: một lần mô hình gọi công cụ - tên, yếu tố bị đổi, có lỗi không, vì sao, mất bao lâu.
* ``limit``: một giới hạn (xem ``agent.ToolPolicy``) đã chặn điều gì; nằm xen đúng chỗ giới hạn chặn (trước lần gọi
  API bị chặn hay bị gọi không kèm công cụ, hoặc cạnh lần gọi công cụ bị từ chối).
* ``turn_end``: kết cục của cả lượt (``OUTCOMES``), có được ghi vào cuộc trò chuyện không, tổng token và thời gian.

Số token theo đúng cách API báo: ``input_tokens`` là phần vào *không* lấy từ bộ nhớ đệm; ``cache_read_input_tokens``
và ``cache_creation_input_tokens`` là hai phần vào còn lại, cộng thêm chứ không nằm trong ``input_tokens``.

Vết được ghi thành tệp JSONL theo ngày trong ``instance/traces`` (mỗi dòng một sự kiện), tự xoá sau
``STROKE_ADVISOR_TRACE_DAYS`` ngày. **Mặc định vết không chứa dữ liệu sức khoẻ**: câu hỏi, câu trả lời và giá trị
của hồ sơ chỉ được ghi dưới dạng độ dài và tên yếu tố. Khi mô hình gọi công cụ sai, vết chỉ giữ những tên có trong
danh sách của ứng dụng (tên công cụ, tên yếu tố) và lời từ chối không lặp lại giá trị; tên lạ chỉ được đếm. Đặt ``STROKE_ADVISOR_TRACE_CONTENT=1`` khi cần gỡ lỗi trên
máy của mình để ghi thêm nguyên văn câu hỏi, giá trị gửi cho công cụ và kết quả công cụ.

Thiết lập (biến môi trường hoặc tệp ``.env``):

    STROKE_ADVISOR_TRACE=0            tắt ghi vết
    STROKE_ADVISOR_TRACE_DIR=...      thư mục ghi (mặc định instance/traces; đường dẫn tương đối tính từ thư mục dự án)
    STROKE_ADVISOR_TRACE_DAYS=30      số ngày giữ tệp
    STROKE_ADVISOR_TRACE_CONTENT=1    ghi cả nội dung (chỉ dùng khi gỡ lỗi)

Hai công tắc bật/tắt chỉ nhận ``1/true/yes/on/có/bật`` và ``0/false/no/off/không/tắt``. Giá trị khác bị bỏ qua kèm một
cảnh báo qua logging, và công tắc giữ mặc định: vết vẫn ghi, nội dung vẫn **không** ghi (không bao giờ vô tình bật).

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
    # Riêng bước đọc ảnh bệnh án: API trả lời nhưng không ra được kết quả dùng được.
    "bad_format": "Câu trả lời không đúng định dạng",
    "unusable": "Ảnh không phải bệnh án hoặc không đọc được",
}
GOOD_OUTCOMES = ("answered", "answered_truncated")
TOKEN_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
_INPUT_FIELDS = TOKEN_FIELDS[:3]
_ON_WORDS = {"1", "true", "yes", "on", "co", "có", "bat", "bật"}
_OFF_WORDS = {"0", "false", "no", "off", "khong", "không", "tat", "tắt"}
_FILE_PREFIX = "agent-"
_warned_settings: set[tuple[str, str]] = set()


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
    """Thư mục vết. Đường dẫn tương đối trong ``STROKE_ADVISOR_TRACE_DIR`` tính từ thư mục dự án, không từ thư mục
    đang đứng, để lệnh chạy ở đâu cũng ghi và đọc cùng một chỗ."""
    raw = config.setting("STROKE_ADVISOR_TRACE_DIR", "").strip()
    if not raw:
        return config.PROJECT_ROOT / "instance" / "traces"
    path = Path(raw).expanduser()
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def _switch(name: str, default: bool) -> bool:
    """Một công tắc bật/tắt. Giá trị lạ giữ mặc định và được cảnh báo (một lần cho mỗi giá trị)."""
    value = config.setting(name, "").strip().lower()
    if not value:
        return default
    if value in _ON_WORDS:
        return True
    if value in _OFF_WORDS:
        return False
    if (name, value) not in _warned_settings:
        _warned_settings.add((name, value))
        logger.warning("Không hiểu %s=%r (chỉ nhận 1 hoặc 0); giữ mặc định: %s.", name, value,
                       "bật" if default else "tắt")
    return default


def default_tracer() -> Tracer:
    """Bộ ghi vết theo thiết lập hiện tại (đọc lúc gọi, để kiểm thử và ``.env`` đổi được).

    Ghi nội dung chỉ bật khi ``STROKE_ADVISOR_TRACE_CONTENT`` là một giá trị bật rõ ràng: viết sai thì vẫn tắt.
    """
    if not _switch("STROKE_ADVISOR_TRACE", True):
        return Tracer(None)
    try:
        days = max(1, int(config.setting("STROKE_ADVISOR_TRACE_DAYS", "30")))
    except ValueError:
        days = 30
    return Tracer(default_directory(), content=_switch("STROKE_ADVISOR_TRACE_CONTENT", False), keep_days=days)


class Stopwatch:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    def ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)


# --- Đọc lại vết ---------------------------------------------------------------
def read_events(directory: Path | str | None = None, days: int = 7) -> Iterator[dict[str, Any]]:
    """Mọi sự kiện của ``days`` ngày gần nhất, cũ trước mới sau.

    Dòng hỏng bị bỏ qua: dòng bị cắt giữa một ký tự nhiều byte (đĩa đầy, tiến trình bị tắt khi đang ghi), dòng không
    phải JSON, và dòng mà ``trace_id``, ``event`` hay ``ts`` thiếu hoặc không phải chuỗi. Một dòng hỏng không làm hỏng
    cả ngày vết. Các trường khác có thể sai kiểu (tệp sửa tay); ``overview`` tự xử lý chúng.
    """
    directory = Path(directory) if directory else default_directory()
    try:
        oldest = date.today() - timedelta(days=max(1, days) - 1)
    except OverflowError:               # số ngày lớn hơn lịch: đọc hết
        oldest = date.min
    for path in sorted(directory.glob(f"{_FILE_PREFIX}*.jsonl")):
        try:
            if date.fromisoformat(path.stem[len(_FILE_PREFIX):]) < oldest:
                continue
        except ValueError:
            continue
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and all(isinstance(record.get(key), str) and record[key]
                                                    for key in ("trace_id", "event", "ts")):
                    yield record


def group_traces(events: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    traces: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        traces.setdefault(str(event["trace_id"]), []).append(dict(event))
    return traces


def _text(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value else default


def overview(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Một dòng tóm tắt của một vết. Vết chưa có ``turn_end`` (tiến trình bị tắt giữa chừng) mang kết cục "open".

    Trường sai kiểu (tệp vết sửa tay) thành ``"?"`` hoặc ``None`` thay vì làm hỏng bảng và bản tổng quan.
    """
    start = next((e for e in trace if e["event"] == "turn_start"), {})
    ended = any(e["event"] == "turn_end" for e in trace)
    end = next((e for e in trace if e["event"] == "turn_end"), {})
    tools = [e for e in trace if e["event"] == "tool_call"]
    ms = end.get("ms")
    return {
        "trace_id": trace[0]["trace_id"], "ts": trace[0]["ts"], "kind": _text(start.get("kind"), "?"),
        "session_id": start.get("session_id"), "outcome": _text(end.get("outcome"), "?") if ended else "open",
        "ms": ms if isinstance(ms, (int, float)) and not isinstance(ms, bool) else None,
        "llm_calls": sum(e["event"] == "llm_call" for e in trace),
        "tool_calls": len(tools), "tool_errors": sum(bool(e.get("is_error")) for e in tools),
        "limits": [e.get("limit") for e in trace if e["event"] == "limit"],
        **{name: _tokens(end.get(name)) for name in TOKEN_FIELDS},
        "error": end.get("error"),
    }


def _tokens(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):   # OverflowError: "Infinity" trong tệp sửa tay
        return 0


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))])


def summarize(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Số liệu giám sát của một giai đoạn: tỉ lệ trả lời được, lỗi, giới hạn bị chạm, độ trễ, token.

    ``input_tokens_total`` là tổng token vào (không đệm + đọc lại từ bộ nhớ đệm + ghi vào bộ nhớ đệm), cùng cách tính
    với dòng "token vào" mà lệnh ``chat`` in ra.
    """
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
    tokens = {name: sum(row[name] for row in rows) for name in TOKEN_FIELDS}
    return {
        "traces": len(rows),
        "answered_share": good / len(rows) if rows else None,
        "outcomes": dict(sorted(outcomes.items(), key=lambda item: -item[1])),
        "limits_hit": limits,
        "llm_calls": sum(row["llm_calls"] for row in rows),
        "tool_calls": tool_calls, "tool_errors": tool_errors,
        "tool_error_share": tool_errors / tool_calls if tool_calls else None,
        "latency_ms_p50": _quantile(latency, 0.5), "latency_ms_p95": _quantile(latency, 0.95),
        **tokens,
        "input_tokens_total": sum(tokens[name] for name in _INPUT_FIELDS),
    }
