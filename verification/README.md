# Kiểm chứng bằng Lean 4

Lean không đọc được code Python. Vì vậy `lean/` chứa **mô hình** viết tay của các
thuật toán lõi và của thiết kế filter → search, các chứng minh trên mô hình, và `differential.py` chạy hàm Python thật
cùng mô hình trên đầu vào ngẫu nhiên để phát hiện hai bên lệch nhau.

```bash
cd verification/lean && lake build && lake env lean YtVerif/Axioms.lean && cd ../..
uv run --locked python verification/differential.py 3000 1   # số ca, seed
```

Chỉ dùng thư viện lõi của Lean (phiên bản trong `lean/lean-toolchain`), không Mathlib.

## Đã chứng minh

| Mô hình | Hàm Python | Tính chất |
| --- | --- | --- |
| `SplitAudio` | `whisper.split_audio` | Nối các chunk được đúng audio gốc; chunk không vượt giới hạn; chunk trước chunk cuối dài ít nhất `limit - search` |
| `Windows` | `documents.windows_for_video` | Mọi segment (`start >= 0`) nằm trong ít nhất một cửa sổ; anchor cách nhau ít nhất một stride; không cửa sổ rỗng |
| `Filter` | `whisper.filter_hallucinations` | Chỉ bỏ, không thêm hay đảo; hai bộ đếm khớp số segment bị bỏ; không còn marker |
| `Moments` | vòng chọn đoạn trong `SearchEngine._search` | Không quá `top` video và `moments_per_video` đoạn; đoạn cùng video không chồng lấn; đoạn đầu là ứng viên hạng cao nhất; ứng viên bị loại luôn có lý do; `break` sớm không đổi kết quả |
| `Counts` | `pipeline._index_videos` | `cached + indexed + unavailable + errors + deferred = listed`; `deferred` chỉ khác 0 khi bị chặn |

## Thiết kế filter → search

| Mô hình | Phần Python | Tính chất |
| --- | --- | --- |
| `Selection` | vòng chọn transcript trong `VideoFilter._select` | Tối đa một transcript mỗi video, đúng mức ưu tiên cao nhất có nội dung; không sót video có bản dùng được |
| `Bisect` | `bisect_left` cắt segment trong `_focus_spans` | Với segment đã xếp thứ tự, lát cắt đúng bằng các segment bắt đầu trong cửa sổ |
| `Search` | toàn đường video → cửa sổ → chọn đoạn → kết quả | Đổi `metadata`/`url_template` không đổi video, đoạn hay thứ tự; mỗi kết quả mang metadata của đúng video sinh ra các đoạn; không mất nhóm nào; không quá `top` video, không trùng |
| `Search.filter_meets_contract` | filter → hợp đồng | Với `ORDER BY start` và `start >= 0` của SQLite, đầu ra filter đạt mọi điều kiện search cần |

Xếp hạng được mô hình hóa là hàm bất kỳ chỉ thấy id và segment, chỉ được sắp xếp
lại hoặc loại ứng viên. Vì vậy tính độc lập với `metadata` là thuộc tính của mô hình;
phía Python được kiểm bằng ca `search` với metadata ngẫu nhiên. Hàm xếp hạng thật
đưa cả `title`/`description` vào điểm, mô hình không tách riêng hai trường này.
Ranh giới import giữa các package do `tests/test_applications.py` và
`tests/test_search_boundary.py` kiểm, không phải Lean.

## Phản ví dụ tìm được

- Hợp đồng đầu vào của search có ba điều kiện **ngầm**, code không kiểm tra
  (`video_filter` hiện đáp ứng cả ba):
  - `video_id` trùng làm đoạn của video này hiện dưới metadata video khác
    (`Search.duplicate_ids_mix_videos`);
  - `start` âm làm segment biến mất im lặng (`Search.negative_start_is_dropped`);
  - segment không xếp theo `start` làm segment ngoài cửa sổ lọt vào bước tính
    `focus` (`Bisect.slice_unsorted_leaks`).

- `filter_hallucinations` **không** đảm bảo "không còn 3 đoạn lặp liên tiếp": marker
  nằm giữa hai cặp lặp bị xóa làm chúng dính lại (`a a M a a` → `a a a a`), nên lọc
  lần hai còn bỏ thêm (`Filter.repeats_survive_around_marker`, `not_idempotent`).
  `Filter.fixed_no_long_run` chứng minh cách sửa: xóa marker trước, gộp lặp sau.
  Code sản phẩm chưa đổi.
- Ngoài mô hình số nguyên: với `window`/`stride` cực nhỏ (ví dụ `1e-15`),
  `anchor + window == anchor` trong float, nhóm rỗng và `max()` ném `ValueError`.

## Giới hạn

- Chứng minh áp dụng cho mô hình; liên hệ với Python chỉ được kiểm bằng thử ngẫu
  nhiên, không phải chứng minh.
- Thời gian là số nguyên. Điểm xếp hạng, embedding, RRF, rerank, sắp xếp lại video ở
  hybrid, VAD/Whisper, yt-dlp, SQLite, transaction, cache và đồng thời không nằm
  trong phạm vi.
