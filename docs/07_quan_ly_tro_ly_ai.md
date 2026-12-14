# Quản lý trợ lý AI: quy trình, giới hạn công cụ, truy vết, giám sát và nhật ký

Tài liệu này mô tả cách phần LLM của sản phẩm được chia việc, bị giới hạn, và để lại dấu vết để truy, gỡ lỗi và
giám sát. Mã: `src/stroke_advisor/agent.py` (trợ lý trò chuyện, `ToolPolicy`), `record_reader.py` (đọc ảnh bệnh
án), `tracing.py` (vết), lệnh `stroke-advisor trace`. Kiểm thử: `tests/test_tracing.py`.

## 1. Chia nghiệp vụ: việc nào của ai

Nguyên tắc: **LLM không bao giờ tự tính con số và không bao giờ quyết định ai được mời khám.** Mọi con số đến từ
mô hình dự đoán chạy cục bộ; LLM chỉ diễn giải và đọc chữ.

| Quy trình | Ai làm | LLM được làm gì | Công cụ của LLM | Dấu vết để lại |
|---|---|---|---|---|
| 1. Nhập hồ sơ, chấm điểm, xếp nhóm | Mô hình dự đoán (không LLM) | Không tham gia | Không | Bảng `audit` của web (ai tải tệp gì, lúc nào) |
| 2. Giải thích vì sao (đóng góp từng yếu tố) | TreeSHAP + khuyến cáo y khoa (không LLM) | Không tham gia | Không | Không cần: tính lại được từ hồ sơ |
| 3. Hỏi đáp về một hồ sơ | Trợ lý trò chuyện (`StrokeAdvisor`) | Diễn giải con số đã có, gọi mô phỏng "nếu... thì" | `simulate_risk` (chỉ đọc, chạy mô hình cục bộ) | Vết `kind=chat` |
| 4. Đọc ảnh bệnh án | `record_reader` | Chép lại giá trị kèm câu trích; người dùng phải xác nhận | Không có công cụ | Vết `kind=record_reader` |
| 5. Quyết định mời khám, ghi kết quả khám | Người (bác sĩ, nhân sự) | Không tham gia | Không | Bảng `audit` |

Trợ lý chỉ có một công cụ và công cụ đó chỉ đọc: nó không ghi cơ sở dữ liệu, không gửi gì ra ngoài, không đổi hồ
sơ. Đây là lựa chọn có chủ ý: thêm một công cụ ghi được là thêm một thứ phải duyệt.

## 2. Giới hạn công cụ (`agent.ToolPolicy`)

Mọi giới hạn nằm ở một lớp, đổi bằng `.env`, và mỗi lần bị chạm đều ghi sự kiện `limit` vào vết.

| Giới hạn | Mặc định | Đổi bằng | Khi chạm thì |
|---|---|---|---|
| `allowed_tools`: công cụ được trao cho mô hình | `simulate_risk` | mã (tham số `policy`) | Công cụ không được trao; nếu mô hình vẫn gọi thì bị từ chối (`tool_not_allowed`) |
| `max_rounds`: số lượt gọi API có công cụ trong một câu hỏi | 6 | mã | Lượt cuối buộc trả lời bằng lời; vẫn chưa trả lời thì báo người dùng (`max_rounds`) |
| `max_calls_per_turn`: tổng số lần chạy công cụ trong một câu hỏi | 12 | `STROKE_ADVISOR_MAX_TOOL_CALLS` | Lần gọi thừa không chạy, mô hình nhận lỗi và phải trả lời bằng kết quả đã có |
| `max_changes_per_call`: số yếu tố đổi trong một kịch bản | 8 | `STROKE_ADVISOR_MAX_CHANGES` | Kịch bản bị từ chối, mô hình được nhắc tách nhỏ |
| `max_session_tokens`: trần token của cả phiên | 0 (không đặt) | `STROKE_ADVISOR_SESSION_TOKENS` | Không gọi API nữa; người dùng được nhắc mở cuộc trò chuyện mới |
| Số ảnh mỗi lần đọc bệnh án | `record_reader.MAX_IMAGES` | mã | Báo lỗi trước khi gọi API |

Đầu vào của công cụ do mô hình sinh ra luôn được kiểm trước khi chạy: sai tên công cụ, sai khuôn, giá trị ngoài
lược đồ đều trả về lỗi có phân loại (`error_kind`: `unknown_tool`, `not_allowed`, `bad_input`, `limit`,
`invalid_profile`) chứ không chạy.

**Thêm một công cụ mới** phải qua đủ bốn bước: (1) khai trong `agent.TOOLS`; (2) thêm nhánh kiểm đầu vào và chạy
trong `StrokeAdvisor._check_and_run`; (3) bật trong `ToolPolicy.allowed_tools`; (4) thêm kiểm thử cho đầu vào sai
và cho giới hạn. Công cụ có ghi dữ liệu hoặc gọi mạng cần thêm bước xác nhận của người dùng trước khi chạy.

## 3. Quan sát được mỗi lần suy luận: vết

Mỗi câu hỏi là một vết có mã `tr_...`; mọi vết của một cuộc trò chuyện chung mã phiên `ses_...`. Các sự kiện:

| Sự kiện | Khi nào | Trường chính |
|---|---|---|
| `turn_start` | Nhận câu hỏi | `kind`, `session_id`, `turn`, `model`, `effort`, `history_messages`, `question_chars` |
| `llm_call` | Mỗi lần gọi API xong | `round`, `ms`, `model` (mô hình thực trả lời), `stop_reason`, `request_id`, `tool_uses`, `fallback_used`, số token |
| `tool_call` | Mỗi lần mô hình gọi công cụ | `tool`, `call`, `ms`, `changed` (tên yếu tố), `is_error`, `error_kind`, `error`, `caution_kinds` |
| `limit` | Một giới hạn chặn điều gì đó | `limit`, và ngữ cảnh |
| `turn_end` | Lượt kết thúc, kể cả khi lỗi hoặc bị bỏ dở | `outcome`, `committed`, `ms`, tổng token, `requests`, `error`, `status`, `request_id` |

Kết cục (`outcome`): `answered`, `answered_truncated`, `refused`, `cut_off`, `no_answer`, `round_limit`,
`budget_exceeded`, `error`, `abandoned`. Vết không có `turn_end` nghĩa là tiến trình bị tắt giữa chừng.

## 4. Truy vết và gỡ lỗi

    stroke-advisor trace list --errors      # các lượt hỏng, có công cụ bị từ chối, hoặc chạm giới hạn
    stroke-advisor trace show tr_ab12       # toàn bộ sự kiện của một lượt, theo thứ tự thời gian

Khi lệnh `chat` báo lỗi, dòng lỗi kèm `[mã vết tr_...]`. Từ mã đó đọc được: lỗi xảy ra ở lượt gọi thứ mấy, mô hình
nào trả lời, lý do dừng, công cụ nào bị từ chối và vì sao, mất bao lâu. `request_id` là mã để hỏi Anthropic khi lỗi
ở phía API.

Cần xem nguyên văn (câu hỏi, giá trị gửi cho công cụ, kết quả công cụ): đặt `STROKE_ADVISOR_TRACE_CONTENT=1`, tái
hiện lỗi, rồi tắt đi. Chỉ làm trên máy của mình với hồ sơ mẫu.

## 5. Giám sát

    stroke-advisor trace summary --days 7
    stroke-advisor trace summary --as-json  # cho chương trình giám sát đọc

| Chỉ số | Ý nghĩa | Nên xem lại khi |
|---|---|---|
| Tỉ lệ trả lời được | `answered` + `answered_truncated` trên tổng số lượt | Dưới 95% |
| `refused` | Mô hình từ chối | Tăng sau khi đổi lời dặn hệ thống hoặc đổi mô hình |
| `error` | Lỗi API (mạng, hạn mức, khoá) | Có cụm lỗi cùng `status` |
| Tỉ lệ công cụ bị từ chối | Mô hình gọi sai khuôn hoặc sai giá trị | Trên 10%: mô tả công cụ đang gây hiểu nhầm |
| Giới hạn bị chạm | Giới hạn nào đang chặn người dùng thật | `max_rounds` hay `max_calls_per_turn` xuất hiện thường xuyên |
| Thời gian p50, p95 | Độ trễ một lượt | p95 tăng gấp đôi |
| Token vào, ra | Chi phí | Tăng không tương ứng số lượt |

Các ngưỡng trên là điểm khởi đầu do người viết đề xuất, chưa được hiệu chỉnh trên lưu lượng thật.

## 6. Quản lý nhật ký

Sản phẩm có hai loại nhật ký, tách nhau:

| | Nhật ký thao tác (`audit`) | Vết của trợ lý (`traces`) |
|---|---|---|
| Trả lời câu hỏi | Ai đã làm gì trong ứng dụng | Trợ lý đã suy luận thế nào |
| Nơi lưu | Bảng `audit` trong SQLite của web | `instance/traces/agent-NGÀY.jsonl` |
| Xem bằng | Trang nhật ký của quản trị | `stroke-advisor trace` |
| Thời gian giữ | Theo cơ sở dữ liệu | 30 ngày (`STROKE_ADVISOR_TRACE_DAYS`), tự xoá |
| Dữ liệu sức khoẻ | Không | Không, trừ khi bật `STROKE_ADVISOR_TRACE_CONTENT=1` |

Quy tắc của vết:

- Mặc định chỉ ghi độ dài câu hỏi, tên yếu tố bị đổi, loại lưu ý, số liệu kỹ thuật. Không ghi câu hỏi, câu trả
  lời, hồ sơ, con số nguy cơ, ảnh.
- Ghi vết hỏng (đĩa đầy, không có quyền) không bao giờ làm hỏng câu trả lời; chỉ cảnh báo một lần qua `logging`.
- Tắt hẳn: `STROKE_ADVISOR_TRACE=0`. Đổi nơi lưu: `STROKE_ADVISOR_TRACE_DIR`.
- `instance/` nằm trong `.gitignore`: vết không bao giờ lên GitHub.

## 7. Chưa làm

- Trang xem vết trong web cho quản trị (hiện chỉ có dòng lệnh).
- Trợ lý chưa được gắn vào web, nên vết `kind=chat` hiện chỉ sinh từ lệnh `chat`; bước đọc ảnh của web thì có vết.
- Cảnh báo tự động khi chỉ số vượt ngưỡng: `trace summary --as-json` là đầu vào sẵn cho việc đó.
- Đánh giá chất lượng câu trả lời (đúng số, đủ lưu ý) trên vết có nội dung: cần bộ câu hỏi chuẩn và khoá API.
