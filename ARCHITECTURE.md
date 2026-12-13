# Kiến trúc và hợp đồng

## Project và ranh giới

Một project `yt-finder` tại root đóng gói hai thư viện `transcript_collector`,
`video_search` và các package ứng dụng `yt_cli`, `yt_web`, `yt_workflows` trong
`src/`. Một `pyproject.toml` tại root quản lý build, dependency, extra và các lệnh
CLI/web; không còn project con hoặc uv workspace member. Project cài editable vào
**một `.venv` tại root**; chỉ `uv.lock` ở root là nguồn khóa dependency.
Các nhóm mặc định `dev`, `whisper`, `gpu` giữ bộ công cụ phát triển và dependency
Whisper/GPU khi chạy `uv run --locked`. `uv sync --all-extras` cài đầy đủ.

| Thành phần | Trách nhiệm |
| --- | --- |
| `src/transcript_collector` | yt-dlp, engine, pipeline collect và SQLite transcript |
| `src/video_filter` | đọc SQLite của collector (chỉ đọc), lọc video, xuất dữ liệu theo hợp đồng của search |
| `src/video_search` | hợp đồng đầu vào, chia cửa sổ, mô hình/xếp hạng và search cache |
| `src/yt_cli` | parser, terminal, interactive, launcher và adapter điều phối |
| `src/yt_web` | HTTP/UI local, queue/state, gateway và worker adapter |
| `src/yt_workflows` | đánh giá đồng bộ và helper ứng dụng |

Ba package thư viện không import ứng dụng. Collector không import hai package kia;
search không import filter hay collector; filter chỉ import hợp đồng
`video_search.documents`. Không package nào có `service.py`, CLI, worker
transport, `print/input/SystemExit`, hoặc tự thay `os.environ`. Collector không gọi
embedding; search không gọi yt-dlp/Whisper, dù mọi dependency được cài cùng nơi.
Workflows không import UI, không argparse/print/exit hoặc đổi môi trường tiến trình.

CLI launcher dùng Python `.venv` root và argv rõ ràng, không dùng shell hoặc phân
tích output terminal. Các lệnh `yt collect/search` và alias
`yt-collect`, `yt-search` thuộc CLI; `yt-web` thuộc web. Subprocess
vẫn được giữ để quản lý vòng đời model, tín hiệu và protocol, cùng dùng Python root.

```mermaid
flowchart TD
    CLI[CLI adapter] --> C[Collector pipeline]
    CLI --> F[VideoFilter]
    WEB[Web parent] -->|JSON-lines| W[Worker adapter]
    W --> C
    W --> F
    C --> DB[(Transcript SQLite v2)]
    DB -->|chỉ đọc| F
    F -->|video + transcript đã chọn| S[SearchEngine]
    S --> CACHE[(Search cache)]
    WEB --> STATE[(Queue/events riêng)]
```

Điều phối và tài nguyên thuộc `yt_cli.collector_runtime.collect`,
`yt_cli.search_session.SearchSession` và các bản adapter riêng trong
`yt_web.workers`. Web không import CLI; parent web chỉ giao tiếp qua gateway,
không import core. Giữ factory `yt_web.create_app(collector=..., search=...)`,
`WebApplication`, `CollectorGateway` và `SearchGateway` để inject.

## Collector

Ứng dụng validate `config.CollectionRequest`, tạo `youtube.YouTube`, engine nếu
cần và `store.TranscriptStore`, rồi gọi `pipeline.index_video/index_channel/index_playlist`.
Ứng dụng đóng store trong mọi đường thoát; `CollectionResult` thuộc adapter.
Pipeline giữ cache, inventory, transaction và xử lý tuần tự theo từng video.

- Nhận URL video/playlist, `@handle`, URL kênh hoặc UC ID; không tìm ứng viên bằng
  tên kênh. URL video watch/youtu.be/shorts/live/embed được chuẩn hóa bỏ playlist và
  timestamp, lấy kênh sở hữu từ metadata, không liệt kê kênh.
- Kênh chỉ liệt kê tab `videos`, không `shorts/streams`. Playlist chỉ được định
  tuyến từ URL `/playlist`; yt-dlp xác thực/diễn giải URL và liệt kê native với
  `extract_flat=True`, `noplaylist=False`. Không tự phân trang/phân tích playlist ID.
  Video playlist giữ kênh sở hữu thật, không lưu bảng playlist.
- Inventory từng video commit sau khi có metadata và trước tải phụ đề/audio.
  Channel/playlist dùng cùng vòng lặp và gọi `index_video`. Metadata có sẵn được
  dùng lại; video đang/sắp livestream bị bỏ qua để tránh tải vô hạn. Metadata từ
  liệt kê phẳng (`Video.complete=False`: mô tả có thể bị cắt, tiêu đề có thể là
  fallback) chỉ điền title/description còn thiếu, không ghi đè bản đã có; metadata
  đầy đủ (`complete=True`, mặc định) mới cập nhật, nhưng tiêu đề fallback (ID) hoặc
  mô tả rỗng không thay nội dung đã lưu.
- Chỉ dùng yt-dlp cho danh sách/phụ đề/audio; EJS/Deno là dependency liên quan.
  Xử lý tuần tự, Whisper/SQLite trên luồng gọi; không thread pool/`--workers` hoặc
  cờ giới hạn video. yt-dlp tối đa 2 fragment đồng thời, nghỉ 2 giây giữa yêu cầu
  trích xuất, tối đa 2 retry tải/trích xuất, timeout 20 giây; không bỏ fragment lỗi.
- Lỗi một video tiếp tục mục sau; HTTP 429/xác nhận bot dừng lượt chạy. Ctrl+C giữ
  transcript đã commit. Cookie chỉ áp dụng cho yt-dlp, không bảo đảm gỡ chặn.
  `retained` chỉ đếm khi còn transcript đúng khóa thất bại (direct: họ ngôn ngữ yêu
  cầu, source=youtube; generate: source=generate, mode=engine); lỗi SQLite khi kiểm
  tra này không dừng lượt chạy (tính 0). `audio_errors` gồm cả lỗi OSError tạo/dọn
  thư mục tạm. Ngôn ngữ engine/track không hợp lệ làm video lỗi có kiểm soát.

### Mode, ngôn ngữ và engine

`direct` bắt buộc **một** `--language` (vi/en/en-US), không tải audio. Chọn manual
đúng ngôn ngữ → auto-generated gốc cùng ngôn ngữ → dịch tự động sang ngôn ngữ yêu
cầu; không có thì unavailable, không trả ngôn ngữ khác hoặc chuyển generate.
`en` chấp nhận `en-US`; `en-US` không lấy `en/en-GB`. Khóa track yt-dlp dạng `en.<id>`/`en-orig` được so theo phần mã ngôn ngữ và lưu mã chuẩn. Bật writeautomaticsub khi
trích xuất metadata để có cả bản dịch từ manual. Track dịch nhận ngôn ngữ đích
`tlang` từ URL, không dùng tên tổng hợp như `vi-en`; source=youtube,
source_mode=translated, language là ngôn ngữ đích.

`generate` không nhận `--language`: tải audio vào thư mục tạm rồi engine tự nhận
dạng. Engine hiện có Whisper, mặc định model `large-v3-turbo`; không thêm engine thực tế
khi chưa được yêu cầu. Không lưu audio/metadata audio/cache audio vào DB, không có
`--audio-dir`; dọn file sau thành công, lỗi và Ctrl+C. Cache được kiểm tra trước tải.

Whisper giải mã với VAD, `condition_on_previous_text=False`, `word_timestamps`,
`hallucination_silence_threshold=2.0` và nhận dạng ngôn ngữ trên 4 đoạn audio (vẫn tự
động). Hậu lọc bỏ đoạn chứa câu ảo giác đã biết (`ghiền mì gõ`, `la la school`,
`amara org`) trước, rồi gộp chuỗi ≥3 đoạn liên tiếp trùng văn bản chuẩn hóa còn đoạn đầu;
log chỉ ghi số lượng. `config` của engine là `<model>;decode=<phiên bản>`; đổi tham số
giải mã/hậu lọc phải tăng phiên bản để cache generate coi bản cũ là không khớp.

`faster-whisper` tính spectrogram cho toàn bộ đầu vào một lần (đo được khoảng 3,3
GB/giờ), nên audio giải mã được đưa vào model lần lượt từng đoạn tối đa 30 phút. Điểm
cắt là giữa khoảng lặng dài nhất (VAD) trong 60 giây cuối đoạn, hoặc đúng giới hạn nếu
không có khoảng lặng; timestamp được cộng offset. Ngôn ngữ nhận dạng ở đoạn đầu tiên có
tiếng nói được dùng cho các đoạn sau. Audio đã giải mã vẫn nằm trọn trong RAM. Việc chia
đoạn không tăng phiên bản `decode`: audio ≤30 phút vẫn là một đoạn và transcript dài
đã cache vẫn dùng được.

Trên CUDA model chạy `int8_float32` (CPU: `int8`). Đo trên GTX 1650 với một clip 10
phút, kiểu này nhanh hơn `int8_float16` khoảng 1,6 lần, dùng thêm khoảng 0,4 GB VRAM
và văn bản trùng 99,3%; thay đổi này cũng không tăng phiên bản `decode`.

`TranscriptionEngine` có `name`, `config`, `transcript_language`, `transcript(audio)`;
factory ở `engines/__init__.py`, Whisper ở `engines/whisper.py`. `VideoSource` cung
cấp transcript/audio và `transcript_mode`; `ChannelSource` thêm danh sách video,
`PlaylistSource` thêm danh sách playlist/metadata video. Thêm engine không sửa
pipeline/storage. Hạ tầng ghi stdlib logging; sự kiện `CollectionEvent` qua callback
đồng bộ. Callback lỗi phát `EventDeliveryError`, không bị tính là lỗi nguồn.

## SQLite transcript: schema v2

`--db` mặc định `data/index.sqlite3`, `PRAGMA user_version=2`, FK, index và WAL.

```text
channels(id, title, url)
videos(id, channel_id, title, description)
transcripts(video_id, language, source, source_mode, config, updated_at)
transcript_parts(video_id, language, source, source_mode, position, start, duration, text)
```

- Khóa transcript `(video_id,language,source,source_mode)`; parts thêm `position`
  và FK tới đúng transcript. `language` là ngôn ngữ thật. `source` chỉ
  `youtube|generate`; mode YouTube `manual|auto_generated|translated|unknown`,
  mode generate là tên engine như `whisper`.
- `config` chỉ ở transcripts và dùng cho engine; direct mới ghi chuỗi rỗng.
  `updated_at` là UTC, thời gian segment tính bằng giây. Mỗi khóa giữ bản hiện hành,
  không có lịch sử, manifest hoặc audio_assets; không có `video.status` để search đọc.
- Ghi transcript+parts cùng transaction; refresh lỗi rollback giữ bản cũ và các
  ngôn ngữ/engine khác. Cache YouTube dựa vào video/source/ngôn ngữ khớp track,
  bỏ qua config cũ `vi,en`; cache generate dựa nguồn/engine/config phù hợp.
- Direct lưu thành công thay thế track cũ: trong cùng transaction, xóa (cả transcripts
  và parts) các dòng `source=youtube` khác của video thuộc họ ngôn ngữ được yêu cầu
  (`en` khớp `en`/`en-*`, `en-US` chặt, cùng quy tắc cache) có `(language,source_mode)`
  khác bản mới, để refresh không để lại bản manual/biến thể cũ cho search ưu tiên.
  Dòng generate và ngôn ngữ khác không bị đụng; lỗi/rollback giữ nguyên các dòng cũ.
- Collector chỉ mở schema v2; không migrate. DB v1 hoặc schema không nhận diện bị
  từ chối nguyên trạng (không ghi/xóa), người dùng chọn `--db` mới và collect lại.
- Search mở input SQLite `mode=ro`, kiểm tra version và đủ cột; không migrate,
  tạo schema, ghi cache hoặc kết quả vào input. Fixture search tạo schema độc lập
  với triển khai collector. Input/cache/state/log/report phải khác nhau theo các
  cặp được bảo vệ, gồm symlink/hardlink và sidecars `-wal/-shm/-journal`.

## Lọc video và search

`VideoFilter.select(VideoFilters(...))` đọc snapshot SQLite, chọn một transcript có
nội dung cho mỗi video, trả `list[video_search.documents.VideoTranscript]`.
Video/segment là bất biến. Bộ lọc không tải model, chia cửa sổ hoặc ghi search cache.

**Hợp đồng đầu vào của search** do `video_search.documents` định nghĩa:
`VideoTranscript(video_id, title, segments, description="", metadata=(), url_template="")` với
`TranscriptSegment(text, start, duration)`. Search không biết dữ liệu đến từ đâu.
`metadata` là các cặp (tên, giá trị) được chép nguyên vào cửa sổ và kết quả, không
tham gia xếp hạng. `video_filter.contracts.TranscriptMetadata` liệt kê các field
collector mà filter gửi qua (`channel_id`, `channel_title`, `transcript_source`,
`source_mode`, `language`, `transcript_config`), nên JSON kết quả vẫn phẳng như cũ.
`url_template` là link video do filter cấp; search chỉ thay `{seconds}` bằng mốc
`focus` (số nguyên), không biết nguồn video là gì. Không có mẫu thì `url` rỗng;
kết quả chỉ chứa link đã điền, không chứa mẫu.
Cấu hình chung của filter và search nằm ở `yt_workflows.search_config.SearchConfig`.
Search cache chỉ mở file mới, rỗng hoặc đã là cache (có bảng `embedding_vectors`).
`SearchEngine.prepare` gọi `documents.validate_videos` và ném `ValueError` khi: cùng
`video_id` mà bản ghi khác nhau (bản lặp y hệt được chấp nhận), segment không xếp
theo `start`, hoặc `start` âm/không hữu hạn. Chứng minh và phản ví dụ:
[verification/README.md](verification/README.md).

- Bộ lọc: kênh (ID/tên chính xác/URL canonical), ID video, ngôn ngữ, nguồn, mode.
  `video_ids=None` chọn tất cả; tuple/list rỗng chọn không video nào. Các ID OR với
  nhau rồi AND điều kiện khác; ID không phù hợp không mở rộng phạm vi.
- Mặc định vi/auto: YouTube manual → auto_generated → translated → unknown →
  generate/whisper. Chỉ tự dùng Whisper khi không chỉ định engine khác.
  Ngôn ngữ khớp chính xác hoặc biến thể vùng; ưu tiên loại nguồn/mode trước rồi mã
  ngôn ngữ chính xác. Không ghép transcript khác ngôn ngữ/mode. Đọc parts theo đủ
  khóa, thứ tự start/position, bỏ text rỗng. Không dựa video.status.

`SearchEngine(cache,...).search(query,videos,...)` chỉ tìm trên dữ liệu được truyền
vào, không giữ Corpus/kết nối transcript hoặc điều kiện lọc. Có thể đóng Corpus rồi
tìm trên snapshot; danh sách rỗng trả rỗng. `Corpus.windows` còn là adapter snapshot
cho workflows cũ, gọi bộ lọc và hàm chia cửa sổ thuần trong `video_search.documents`.

```python
from contextlib import closing
from video_search.cache import EmbeddingStore
from video_filter.corpus import Corpus
from video_filter.filtering import VideoFilter, VideoFilters
from video_search.search import SearchEngine

with closing(Corpus("data/index.sqlite3")) as corpus:
    videos = VideoFilter(corpus).select(VideoFilters(video_ids=("VIDEO_ID",)))
with closing(EmbeddingStore("data/search.sqlite3")) as cache:
    results = SearchEngine(cache).search("vai trò insulin", videos, moments_per_video=3)
```

Ứng dụng phải dùng cache khác input. `SearchSession` của mỗi ứng dụng kiểm tra
đường dẫn trước mở tài nguyên, giữ model/ma trận và đóng bằng context/`close()`.
Bộ lọc phát hiện commit collector qua `PRAGMA data_version`; cùng snapshot được
engine dùng lại. Tạo/gọi/đóng một session tuần tự trên cùng luồng sở hữu SQLite.

### Lọc bằng biểu thức WHERE trong core

`VideoFilter.select_where(where: str, params: tuple = ())` trả cùng kiểu
`list[VideoTranscript]`, gồm metadata và toàn bộ segment của transcript đã chọn.
Biểu thức áp dụng lên các ứng viên **trước** khi chọn một transcript có nội dung
cho mỗi video; không cắt segment hoặc ghép nhiều transcript.

```python
with closing(Corpus("data/index.sqlite3")) as corpus:
    videos = VideoFilter(corpus).select_where(
        "channel IN (?, ?) AND language IN ('vi', 'en') AND source = 'youtube'",
        ("Kênh sức khỏe", "Kênh khoa học"),
    )
```

`select_where` xét các ngôn ngữ và engine generate hợp lệ trong schema v2, không tự
thêm `language='vi'` hoặc chỉ giới hạn Whisper.
Trong tập ứng viên thỏa điều kiện, ưu tiên YouTube manual → auto_generated →
translated → unknown → generate; khi cùng mức ưu tiên, mã ngôn ngữ được sắp theo
thứ tự từ điển. `select(VideoFilters())` vẫn giữ chính sách vi/auto ở trên.

| Trường logic | Ý nghĩa |
| --- | --- |
| `video_id`, `title`, `description` | ID, tiêu đề và mô tả video |
| `channel`, `channel_title` | Tên hiển thị của kênh; hai tên trường tương đương |
| `channel_id`, `channel_url` | ID và URL canonical của kênh |
| `language` | Mã ngôn ngữ transcript; `IN ('vi', 'en')` chỉ khớp đúng hai mã này |
| `source`, `source_mode` | Nguồn `youtube\|generate` và loại phụ đề/tên engine |
| `updated_at` | Thời gian cập nhật transcript UTC, không phải ngày đăng video |

| Thành phần biểu thức | Cú pháp hỗ trợ |
| --- | --- |
| Kết hợp điều kiện | `AND`, `OR`, `NOT`, dấu ngoặc `(...)` |
| So sánh | `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=` |
| Tập hợp, mẫu, khoảng | `IN`, `NOT IN`, `LIKE`/`NOT LIKE` (có thể thêm `ESCAPE`), `BETWEEN`, `NOT BETWEEN` |
| Giá trị rỗng | `IS NULL`, `IS NOT NULL` |
| Giá trị | Chuỗi trong nháy đơn, số, `NULL` hoặc placeholder `?` nhận giá trị từ `params` |

Chỉ truyền phần biểu thức, không thêm từ khóa `WHERE`. Dùng `?` cho giá trị động;
giá trị được bind khi truy vấn. Trường không xác định hoặc biểu thức sai gây
`ValueError`. API không nhận tên bảng/cột segment, hàm SQL, subquery, `SELECT`,
nhiều câu lệnh hoặc comment SQL.

CLI nhận `--where "..."`; web API nhận trường `where` trong POST `/api/search`.
Biểu thức thay toàn bộ bộ lọc video và
transcript; không kết hợp với ngôn ngữ/nguồn mặc định. CLI/API từ chối khi gửi
cùng kênh, ngôn ngữ, nguồn, mode transcript hoặc ID video riêng, kể cả giá trị
`vi`/`auto` mặc định được ghi rõ. Model, chế độ xếp hạng, top và số đoạn vẫn áp dụng
bình thường. CLI/web API nhận literal trong biểu thức; placeholder `?` và `params`
chỉ dành cho API Python.

Giao diện web là bộ dựng điều kiện no-code: chọn thuộc tính, phép so sánh và giá
trị; ghép nhóm tất cả/bất kỳ, loại trừ hoặc lồng nhóm. UI không yêu cầu nhập SQL;
nội bộ chuyển điều kiện sang `where`, không gửi kèm các filter riêng. Điều kiện
mặc định “Ngôn ngữ thuộc vi, gồm biến thể” hiển thị và xóa được; xóa hết điều kiện
chọn mọi ngôn ngữ/nguồn. Kênh được hiển thị bằng tên nhưng lọc theo ID. Phép “chứa”,
“bắt đầu bằng”, “kết thúc bằng” tự xử lý ký tự `%`, `_` như dữ liệu thường; ngày
cập nhật tính theo UTC và khoảng ngày bao gồm cả ngày đầu/cuối. Nhóm lồng rỗng hoặc
điều kiện thiếu giá trị chặn gửi yêu cầu.

### Xếp hạng và nhiều đoạn

Cửa sổ mặc định khoảng 60 giây, bước nhảy khoảng 30 giây (có thể cấu hình bằng
`window_seconds`/`stride_seconds`, yêu cầu hữu hạn và `0 < stride_seconds <= window_seconds`),
bám thời gian segment; `end` có thể dài hơn nếu segment kéo dài. Nội dung dài chia
theo tokenizer (chồng tối đa 24 token): MiniLM 128, model khác tối đa 512; lấy
cosine cao nhất của các đoạn nhỏ, không cắt mất phần cuối. Prefix query/document
theo model. Batch mặc định 16.

| Chế độ | Nội dung và điểm |
| --- | --- |
| `hybrid` (mặc định) | Kết hợp BM25 FTS5 `lexical-v6`, cosine trên tiêu đề+transcript (MiniLM L12 mặc định) và semantic description prior cấp video (trọng số nhẹ, thưởng theo hạng giữa các video có mô tả; video không mô tả nhận mức trung bình) qua RRF; mặc định sắp xếp lại top ứng viên (`rerank_top=40`) bằng Cross-Encoder bge-reranker-v2-m3 (`mmarco`/`vi` là lựa chọn khác, `--no-rerank` để tắt), hỗ trợ lọc `min_rerank_score` |
| `semantic` | Cosine trên tiêu đề+transcript (MiniLM L12 mặc định); model khác: e5-small/qwen3/jina-v5/embeddinggemma |
| `keyword` | BM25 FTS5 `lexical-v6` trên tiêu đề/transcript (câu có dấu khớp đúng dấu, câu không dấu khớp lỏng), yêu cầu đủ từ; `"cụm từ"` giữ thứ tự từ; không tải model/vector |
| `exact` | Khớp nguyên văn chuỗi con trên transcript+tiêu đề (giữ dấu tiếng Việt và dấu câu, không phân biệt hoa/thường); không tải model |

BM25 (keyword và nhánh lexical của hybrid) bỏ chữ hoa/dấu câu (`NAD+` và `NAD` cùng
token) và phân biệt dấu theo câu hỏi: câu có bất kỳ dấu tiếng Việt hoặc `đ` khớp đúng
dấu (`gan` không khớp `gần`), câu không dấu khớp lỏng mọi biến thể. Vị trí dấu thanh
của vần cuối oa/oe/uy được chuẩn hóa (`hòa` ≡ `hoà`). Câu gõ thiếu dấu một phần vẫn
tính là có dấu. Hybrid thêm cụm hai âm tiết liền kề (OR) để ưu tiên đúng cụm từ.
Không là khớp chuỗi nguyên văn (khi cần khớp nguyên văn dùng `exact`). `similarity=null` ở
`keyword` và `exact`. `score` là RRF ở hybrid, cosine ở semantic, BM25 ở keyword,
điểm khớp ở exact (có thêm `rerank_score` khi bật rerank); không so điểm giữa
chế độ/model và không coi là xác suất đúng. `--min-similarity` dùng cho `hybrid` và
`semantic`, `--min-rerank-score` dùng cho `hybrid` khi bật rerank; cả hai đều cần
hiệu chỉnh riêng từng model và chưa có ngưỡng mặc định, nên câu ngoài kho vẫn có thể
nhận ứng viên. Search không tổng hợp câu trả lời.

Mặc định tối đa 3 đoạn/video, đổi bằng `--moments-per-video`; `--top` luôn giới hạn
video. Giữ cửa sổ điểm cao nhất trước, loại cửa sổ chồng lấn start/end thực với
đoạn đã giữ; khoảng chỉ chạm đầu/cuối được giữ riêng. Không gộp thành đoạn dài.
Ở chế độ `hybrid` khi `moments_per_video > 1`, xếp hạng video dùng thêm tín hiệu
củng cố nhẹ từ các đoạn phụ không chồng lấn. Video và `moments` xếp theo độ liên quan. Mỗi moment có start/end/text/focus/url/
score/similarity; metadata transcript nằm ở video. Các trường top-level cũ (kể cả
`focus`) vẫn trỏ đoạn tốt nhất.

`focus` là thời điểm trong cửa sổ để link `&t=` mở gần đúng câu; `start/end` giữ
nguyên biên cửa sổ cho loại chồng lấn và đánh giá. Chỉ tính cho các moment trả về:
mỗi segment trong cửa sổ mở một span khoảng 15 giây; exact lấy span đầu chứa chuỗi,
keyword chấm số từ khớp + 0,5 × cụm hai từ (cùng quy tắc dấu với BM25), semantic dùng
cosine span–query, hybrid dùng cosine + 0,5 × tỷ lệ từ khớp; hòa điểm lấy span sớm
nhất. Vector span lưu trong `embedding_vectors` cùng khóa model/cấu hình. Không tìm
được hoặc đường `search_windows` (đánh giá, không có segment) thì `focus = start`.
Focus là heuristic: link có thể mở trước câu cần tìm tối đa khoảng 15 giây.

## Cache và đánh giá

`data/search.sqlite3` là dữ liệu dẫn xuất: `embedding_vectors` lưu float32 nhị phân
khóa theo model/revision/cấu hình mã hóa/SHA-256 text (dùng chung cho cửa sổ, span
focus và description prior); `token_splits` lưu cách chia.
`lexical_windows_v6(accented, folded)/lexical_rows_v6/search_state` (khóa `lexical-v6`)
giữ FTS5 tăng dần theo phạm vi corpus: thêm/thay/xóa/reposition cửa sổ khi cần. Mô tả
video không được lập chỉ mục BM25 theo cửa sổ. Bảng lexical cũ (v3/v4/v5) và bảng JSON
`embeddings` cũ được giữ nguyên, không dùng. Đổi chuẩn hóa/mã hóa phải tăng phiên bản
cache liên quan; không tự xóa cache/model để chữa lỗi.

Đánh giá giữ nguyên snapshot metadata v2 cho mọi model qua `prepare_windows`/
`search_windows` với cùng đường xếp hạng production: mặc định 3 đoạn/video
(`EvaluationRequest.moments_per_video`), củng cố cấp video, description prior nếu
snapshot có mô tả; `focus` chưa đo (report v2 ghi `ranking_path`). Rerank chia theo
ngân sách token cặp query/document; Cross-Encoder trả logit thô (`rerank_score` không
là xác suất). Đánh giá chọn reranker qua registry `RERANKERS` (mặc định bge-m3). Nhãn
chưa đầy đủ và chưa được người dùng duyệt; tập con không chứng minh chất
lượng toàn kho. Xem [evaluation/README.md](evaluation/README.md) cho metric và cách chạy.

## Web, tiến trình và nhật ký

Web FastAPI/Uvicorn local, một server/process; giao diện có collect/search,
thư viện, tham số nâng cao và JSON. Gateway gọi worker JSON-lines bằng
Python root; model và SQLite ở worker. Queue/events ở `data/web.sqlite3`, không ghi
vào transcript/cache. Một chủ sở hữu state DB; queued tiếp tục sau restart,
running chuyển interrupted. Generate và phân tích dùng khóa model chung, đóng
search worker để nhường GPU; direct có thể chạy cùng search.

SIGINT/shutdown có thể xử lý phải dừng nhóm tiến trình và dọn audio tạm. Lỗi còn
biết từ E2E: SIGKILL server có thể để worker/audio tồn tại; restart không quản lý
worker cũ. Không khẳng định đã khắc phục nếu chưa có kiểm chứng mới.

Core chỉ phát stdlib log/callback; ứng dụng sở hữu handler/rotation/context. CLI
log `data/logs/cli.jsonl`; web `data/logs/web.jsonl` hoặc cạnh state DB đã đổi.
File DEBUG, console INFO mặc định, 5 MiB + 3 backups. Workflows cung cấp handler
khóa liên tiến trình cho ghi/rotation. Protocol log tách progress; không ghi log
vào DB nghiệp vụ, không log toàn query/transcript/vector/cookie/token; thông báo
credential/URL được che. Đường dẫn log và các bản xoay/khóa cũng được bảo vệ alias.

Chi tiết UI/API: [docs/WEB.md](docs/WEB.md).
