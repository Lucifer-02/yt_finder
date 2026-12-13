# Kiểm chứng bằng Lean 4

Lean không đọc được code Python. Vì vậy `lean/` chứa **mô hình** viết tay của năm
thuật toán, các chứng minh trên mô hình, và `differential.py` chạy hàm Python thật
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

## Phản ví dụ tìm được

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
