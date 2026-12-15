# BrosLLM — Mô hình ngôn ngữ nhỏ tự huấn luyện từ đầu (Tiếng Việt + English)

**BrosLLM** là một mô hình ngôn ngữ (LLM) nhỏ được **tự viết mã và tự huấn luyện từ đầu**
(không fine-tune, không chưng cất từ bất kỳ mô hình có sẵn nào), tập trung vào
**tiếng Việt + tiếng Anh**, với hai miền trọng tâm là **tài chính** và **công nghệ**.
Mục tiêu của dự án là một mô hình **nhẹ, nhanh, chạy tốt trên máy cấu hình thấp
(không cần GPU)** nhưng vẫn làm được việc khó nhờ kết hợp với công cụ, truy xuất
tài liệu (RAG) và bộ kiểm chứng — thay vì cố nhồi mọi kiến thức vào trọng số.

Dự án lấy cảm hứng từ tinh thần của [Lyra-326M](https://github.com/luka0x12/Lyra)
(tự viết pipeline, công khai lỗi trong [FAILURE_LEDGER.md](FAILURE_LEDGER.md)),
nhưng khác ở: chỉ VI + EN, kiến trúc MoE (Mixture of Experts), ngữ cảnh dài hơn,
dữ liệu có tài chính/công nghệ/toán/code, và đo chất lượng bằng benchmark ngay từ đầu.

> **Trạng thái tại 15/12/2026 — đọc kỹ trước khi kỳ vọng:**
> - Mô hình chính **`moe-1b`** (~1,13 tỷ tham số tổng / ~304 triệu kích hoạt mỗi token)
>   **chưa bắt đầu pretrain** — đang chờ đủ GPU (ước tính 150–170 giờ GPU).
> - Dữ liệu pretrain v1 **đã xây xong**: 5.221.710 tài liệu sau lọc,
>   **4,75 tỷ token train + 56,5 triệu token validation**.
> - Bản thí nghiệm **`moe-tiny`** (62,7 triệu tham số tổng / 24,9 triệu kích hoạt)
>   **đã train xong 20.000 bước** trên CPU Kaggle để kiểm chứng toàn bộ pipeline;
>   val loss tốt nhất ghi trong checkpoint **2,4672** (mốc 15.500 là 2,7038). Đây là bản kiểm chứng đường ống,
>   **không phải trợ lý dùng được** — nó chỉ chứng minh mã, dữ liệu, checkpoint,
>   resume và router MoE hoạt động ổn định.
> - Trọng số checkpoint **không nằm trong repo này** (file checkpoint moe-tiny nặng
>   ~752 MB gồm cả optimizer; GitHub giới hạn 100 MB/file). Xem mục
>   [Trọng số và checkpoint](#trọng-số-và-checkpoint).

---

## Mục lục

1. [Mục đích và triết lý thiết kế](#1-mục-đích-và-triết-lý-thiết-kế)
2. [Các cấu hình mô hình](#2-các-cấu-hình-mô-hình)
3. [Kiến trúc và cách hoạt động](#3-kiến-trúc-và-cách-hoạt-động)
4. [Tokenizer](#4-tokenizer)
5. [Dữ liệu huấn luyện](#5-dữ-liệu-huấn-luyện)
6. [Cách huấn luyện](#6-cách-huấn-luyện)
7. [Cách chạy suy luận (chat / eval)](#7-cách-chạy-suy-luận-chat--eval)
8. [Đa đường chạy: PyTorch, Hugging Face, GGUF, MLX](#8-đa-đường-chạy-pytorch-hugging-face-gguf-mlx)
9. [Đánh giá chất lượng](#9-đánh-giá-chất-lượng)
10. [Kết quả đã đo](#10-kết-quả-đã-đo)
11. [Lộ trình](#11-lộ-trình)
12. [Cấu trúc repo](#12-cấu-trúc-repo)
13. [Trọng số và checkpoint](#trọng-số-và-checkpoint)
14. [Giới hạn trung thực](#14-giới-hạn-trung-thực)
15. [Giấy phép và nguồn dữ liệu](#15-giấy-phép-và-nguồn-dữ-liệu)

---

## 1. Mục đích và triết lý thiết kế

### BrosLLM sinh ra để làm gì?

- Một **trợ lý tiếng Việt chạy cục bộ** trên máy yếu (laptop cũ, MacBook Air,
  máy văn phòng RAM 4–8 GB, không GPU): hội thoại cơ bản, tóm tắt, dịch VI↔EN,
  giải thích thuật ngữ tài chính/công nghệ, toán phổ thông, code đơn giản.
- **Hạt nhân ngôn ngữ cho hệ sinh thái Bros**: BrosAnalyst (phân tích báo cáo
  tài chính doanh nghiệp Việt Nam), gia sư học tập, trợ lý cá nhân — nơi mô hình
  đóng vai trò *hiểu yêu cầu → lập kế hoạch → gọi công cụ → diễn đạt kết quả*,
  còn số liệu chính xác do engine/công cụ tính, không do mô hình "đoán".
- **Làm chủ công nghệ**: toàn bộ pipeline (thu thập dữ liệu, lọc, tokenizer,
  kiến trúc, huấn luyện, suy luận) do dự án tự viết và kiểm soát; dữ liệu người
  dùng không phải rời khỏi máy.

### Vì sao MoE nhỏ thay vì dense lớn?

Hai con số quyết định kiến trúc:

- **Chi phí train** ≈ 6 × tham số *kích hoạt* × số token.
- **Tốc độ chạy trên CPU** ≈ tham số *kích hoạt* mỗi token (CPU bị giới hạn
  bởi băng thông bộ nhớ); **RAM** ≈ *tổng* tham số sau lượng tử hóa.

MoE (Mixture of Experts) tách hai con số này: mô hình chứa kiến thức của
~1,13 tỷ tham số nhưng mỗi token chỉ chạy qua ~304 triệu tham số, nên
**train rẻ như model 300M, chạy nhanh như model 300M, mà chứa nhiều kiến thức hơn**.
Vì mô hình sẽ được dùng rất nhiều lần trên máy yếu, BrosLLM train **model nhỏ
trên nhiều token hơn** mức Chinchilla (20 token/tham số): khoảng 5 tỷ token
duy nhất, đọc khoảng 2 lần.

### Nguyên tắc "việc khó đến từ hệ thống"

Một model ~300M kích hoạt không thể chứa kiến thức rộng như model lớn.
Năng lực làm việc khó đến từ hệ thống xung quanh:

| Thành phần | Vai trò |
|---|---|
| Mô hình nhỏ | Hiểu yêu cầu, lập kế hoạch, gọi công cụ, diễn đạt |
| Công cụ | Tính toán chính xác: máy tính, Python, engine tài chính BrosAnalyst |
| RAG cục bộ | Kiến thức nằm trong tài liệu, model đọc khi cần |
| Bộ kiểm chứng | Kiểm tra kết quả (số liệu, đáp án) trước khi trả lời |
| Tính toán lúc trả lời | Sinh nhiều lời giải, chọn bằng bộ kiểm chứng (rẻ vì model nhỏ) |

Nguyên tắc về số liệu thời sự: **khái niệm, công thức, quy định** nằm trong
trọng số; **giá cổ phiếu, BCTC mới nhất, lãi suất hiện hành** lấy qua công cụ
và RAG, không học thuộc, vì chúng thay đổi liên tục.

---

## 2. Các cấu hình mô hình

Mọi cấu hình nằm trong `CONFIGS` ở [`model.py`](model.py), chọn bằng
`train.py --config <ten>`. Số tham số dưới đây **đo thật** bằng
`python model.py --list` (đếm `sum(p.numel())` trên class thật):

| Cấu hình | Vai trò | Tổng tham số | Kích hoạt/token | Q8 (ước) | Q4 (ước) |
|---|---|---:|---:|---:|---:|
| **`moe-1b`** | **Mô hình chính (sản phẩm)** | **1.134,1M** | **303,6M** | ~1.157 MB | ~616 MB |
| `moe-tiny` | Thí nghiệm kiểm chứng pipeline; model nháp cho speculative decoding | 62,7M | 24,9M | ~64 MB | ~34 MB |
| `300m` | Dự phòng dense nếu MoE không ổn định trên fp16 | 303,4M | 303,4M | ~310 MB | ~165 MB |
| `150m-deep` | Dense sâu-hẹp (30 lớp × 640) | 149,5M | 149,5M | ~153 MB | ~81 MB |
| `150m` | Mẫu thử cũ (10 lớp × 1024, ctx 4096) | 148,1M | 148,1M | ~151 MB | ~81 MB |
| `pilot` | Smoke test pipeline (~10M, vocab 8k, ctx 512) | 10,4M | 10,4M | ~11 MB | ~6 MB |

### Thông số chi tiết từng cấu hình

| Thông số | `moe-1b` | `moe-tiny` | `300m` | `150m-deep` | `150m` | `pilot` |
|---|---:|---:|---:|---:|---:|---:|
| Vocab | 32.000 | 32.000 | 32.000 | 32.000 | 32.000 | 8.000 |
| Hidden size | 1.024 | 384 | 1.024 | 640 | 1.024 | 256 |
| Số lớp | 24 | 8 | 24 | 30 | 10 | 8 |
| Q-heads / KV-heads (GQA) | 16 / 4 | 6 / 2 | 16 / 4 | 10 / 2 | 16 / 8 | 8 / 8 |
| Head dim | 64 | 64 | 64 | 64 | 64 | 32 |
| FFN intermediate (mỗi expert) | 1.408 | 512 | 2.816 | 1.728 | 2.730 | 1.024 |
| Số expert / chọn mỗi token | 10 / top-2 | 10 / top-2 | — (dense) | — | — | — |
| Context train | 1.024 (kéo dài 4.096 sau) | 1.024 | 1.024 | 1.024 | 4.096 | 512 |
| RoPE theta | 10.000 | 10.000 | 10.000 | 10.000 | 10.000 | 10.000 |
| RMSNorm eps | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 | 1e-5 |
| Tied embeddings | Có | Có | Có | Có | Có | Có |
| BOS / EOS / PAD / UNK | 2 / 3 / 0 / 1 | 2 / 3 / 0 / 1 | 2 / 3 / 0 / 1 | 2 / 3 / 0 / 1 | 2 / 3 / 0 / 1 | 2 / 3 / 0 / 1 |

---

## 3. Kiến trúc và cách hoạt động

BrosLLM là **Transformer decoder-only kiểu Llama** tự viết trong
[`model.py`](model.py) (~400 dòng), giữ **đúng chuẩn Llama/Mixtral của
Hugging Face** (tên tham số giống hệt: `model.embed_tokens`,
`model.layers.N.self_attn.q_proj`, `model.norm`, `lm_head`...) để cùng một
checkpoint chạy được nhiều đường suy luận mà không cần đổi tên hay sửa mã.

### Một token đi qua mô hình như thế nào?

1. **Tokenize**: văn bản → dãy token id bằng SentencePiece BPE 32k
   (xem [mục 4](#4-tokenizer)), thêm BOS ở đầu.
2. **Embedding**: mỗi token id → vector `hidden_size` chiều. Embedding được
   **buộc (tied)** với lớp đầu ra `lm_head` để tiết kiệm tham số.
3. **24 lớp Transformer** (với `moe-1b`), mỗi lớp gồm:
   - **RMSNorm (pre-norm)** trước mỗi khối con — chuẩn hóa không trừ mean,
     ổn định hơn LayerNorm ở quy mô này.
   - **Self-attention với RoPE** (Rotary Position Embedding, kiểu `rotate_half`
     của HF): vị trí được mã hóa bằng phép quay vector Q/K, nên context có thể
     kéo dài sau pretrain (train 1.024 → kéo dài 4.096). Dùng **GQA**
     (Grouped-Query Attention: 16 Q-head chia sẻ 4 KV-head) để KV-cache nhỏ,
     chạy nhanh trên CPU. Attention tính bằng SDPA của PyTorch.
   - **RMSNorm** thứ hai, rồi **khối MoE** (hoặc FFN SwiGLU ở bản dense):
     - **Router (gate)** là một lớp tuyến tính nhỏ, tính bằng **fp32** để ổn
       định trên GPU fp16 (T4). Router chấm điểm 10 expert, chọn **top-2**
       cho mỗi token, chuẩn hóa lại trọng số softmax của 2 expert được chọn.
     - Mỗi **expert** là một FFN **SwiGLU** độc lập
       (`w1`/`w3` chiếu lên, SiLU-gate, `w2` chiếu xuống — layout Mixtral).
     - Đầu ra = tổng có trọng số của 2 expert. **Không bỏ token** (no token
       dropping), không expert dùng chung — đúng layout Mixtral để
       llama.cpp/HF chạy được không cần sửa.
   - **Kết nối dư (residual)** quanh cả attention lẫn MoE.
   - Không bias ở bất kỳ lớp tuyến tính nào (chuẩn Llama). Không ALiBi,
     không sliding window, không QK-norm.
4. **RMSNorm cuối** → `lm_head` → logits trên vocab 32k → chọn token tiếp theo
   (greedy / temperature / top-k / top-p) → lặp lại cho tới EOS hoặc đủ độ dài.

### Loss huấn luyện

- **Cross-entropy** dự đoán token tiếp theo (dịch nhãn đúng 1 vị trí —
  lỗi dịch 2 lần từng gặp đã ghi ở FAILURE_LEDGER F7 và đã sửa).
- Với MoE, cộng thêm khi train (val/eval chỉ dùng LM loss thuần):
  - **Load-balancing loss kiểu Switch** (hệ số 0,01): phạt router nếu dồn
    token vào ít expert, giữ tải cân bằng giữa 10 expert.
  - **Router z-loss** (hệ số 0,001): chống logits router phình to gây tràn
    fp16 trên T4.

### Vì sao layout Mixtral?

Logits của `model.py` đã được kiểm chứng **khớp tuyệt đối** với
`MixtralForCausalLM` của Hugging Face trên cùng trọng số. Nhờ đó checkpoint
BrosLLM xuất thẳng sang định dạng HF (`config.json` + `model.safetensors`)
và chuyển tiếp sang GGUF/llama.cpp theo đường Mixtral có sẵn — không phải
tự viết inference engine riêng như các kiến trúc lạ.

---

## 4. Tokenizer

- **SentencePiece BPE**, vocab **32.000** (pilot cũ dùng 8.000).
- **Byte fallback**: không bao giờ có UNK thật — ký tự lạ tách thành byte.
- **Tách từng chữ số** (digit splitting): `2026` → `2 0 2 6`, giúp mô hình
  học số học và số liệu tài chính tốt hơn hẳn token số gộp.
- Giữ khoảng trắng/thụt lề cho code.
- Token đặc biệt: `pad=0`, `unk=1`, `bos=2`, `eos=3`.
- Tokenizer v1 train trên ~9,4 MB mẫu; bản sau dự kiến train lại trên
  ~100 MB mẫu đầy đủ các miền (xem [README_DATA_MOE.md](README_DATA_MOE.md)).

Vocab 32k là điểm cân bằng cho model ~300M kích hoạt: vocab 128k kiểu
Llama-3 sẽ nuốt hơn nửa tham số của một model 150M chỉ cho embedding.

---

## 5. Dữ liệu huấn luyện

### Dữ liệu v1 đã xây xong (cho `moe-1b`)

| Chỉ số | Giá trị đo thật |
|---|---|
| Tài liệu thô tải về | 18/18 nguồn, ~30 GB |
| Tài liệu sau lọc v2 | **5.221.710** |
| Token train | **4.750.163.648** (~4,75 tỷ) |
| Token validation | 56.469.108 (~56,5 triệu) |
| Định dạng lưu | uint16 (`train.u16` / `val.u16`), EOS sau mỗi tài liệu |
| Dữ liệu suy luận/công cụ sinh bằng chương trình | 250M / 500M token mục tiêu (nguồn đã cạn ở mức 250M) |

### Tỷ lệ miền thiết kế

| Miền | Tỷ lệ | Nguồn chính (giấy phép mở / văn bản công) |
|---|---:|---|
| Kiến thức chung + giáo dục (VI) | 22% | FineWeb-2 tiếng Việt đã lọc, Wikipedia VI |
| Kiến thức chung + giáo dục (EN) | 18% | FineWeb-Edu, Wikipedia EN |
| **Tài chính, kinh tế, kế toán, pháp lý** | **15%** | Luật/chuẩn mực kế toán VN, BCTC công bố, SEC EDGAR, dữ liệu tài chính sinh bằng chương trình từ engine BrosAnalyst |
| **Công nghệ** | **15%** | Tài liệu Python/MDN/Kubernetes/PostgreSQL, RFC, Stack Exchange |
| Code | 12% | Mã nguồn mở có giấy phép (StarCoder, CPython...) |
| Toán | 8% | GSM8K, MATH, toán sinh bằng chương trình (đáp án tính lại bằng code) |
| Suy luận + gọi công cụ | 10% | Sinh bằng chương trình: vết suy luận, tính toán tài chính, vết gọi công cụ đúng cấu trúc |

### Pipeline xử lý (chi tiết: [README_DATA_MOE.md](README_DATA_MOE.md))

1. **Tải thô** (`moe_fetch.py`): HF streaming + web (SEC EDGAR, docs, GitHub),
   thread pool vì I/O-bound; mỗi nguồn có giới hạn tốc độ và retry riêng,
   một nguồn chết không làm chết cả đợt.
2. **Sinh dữ liệu** (`moe_synth.py`): toán + tài chính từ BCTC thật + vết
   công cụ + logic; **đáp án luôn tính lại bằng code** nên số liệu đúng tuyệt đối.
3. **Lọc** (`moe_filter.py`): bộ phân loại fastText **tự train** (chất lượng +
   miền — không dùng model mở), lọc thông tin cá nhân (PII), **chống nhiễm
   eval** (loại mọi câu trùng bộ đánh giá), khử trùng lặp hash toàn văn
   (MinHash gần giống để đợt 2). Process pool vì CPU-bound.
4. **Tokenizer** (`moe_tokenizer.py`): dùng bản 32k đã train, kiểm tra lại.
5. **Tokenize** (`moe_tokenize.py`): streaming ra uint16, không giữ toàn bộ
   token trong RAM; process pool.
6. **Kiểm chứng** (`moe_verify.py`): kích thước, token id < 32.000, tỷ lệ
   miền, giải mã mẫu, chống nhiễm eval.

Cắt scope v1 đã ghi rõ: bỏ OpenStax (0/2000 doc dùng được) và arXiv
(API 429) để đợt 2; khử trùng mới ở mức hash toàn văn.

Dữ liệu pilot cũ (8,6 triệu token, 79% Wikipedia) và các script
`prep_*.py` vẫn còn trong repo để tham khảo/thử nhanh.

---

## 6. Cách huấn luyện

[`train.py`](train.py) tự dò phần cứng, không cố định 1 hay 2 GPU:

- **Số GPU**: có N GPU thì tự khởi chạy lại bằng `torchrun` với N tiến trình
  (`--gpus` để giới hạn).
- **Cách chia**: model + optimizer vừa 1 GPU → **DDP**; không vừa → **FSDP**
  (chia trọng số, gradient, optimizer) + gradient checkpointing.
  `moe-1b` cần ~18 GB cho trọng số + optimizer nên tự chọn FSDP trên T4×2
  (~9 GB mỗi GPU).
- **dtype**: bf16 khi GPU từ Ampere trở lên; **T4 → fp16 + GradScaler**
  (T4 không có bf16 thật); router MoE luôn tính fp32.
- **Không có CUDA**: Apple GPU (MPS) nếu có, không thì CPU dùng hết số nhân.
- **Lịch learning rate WSD** (warmup → ổn định → giảm ở `--decay-frac` cuối,
  mặc định 20%): dừng ở đâu cũng tách được bản dùng được.
- **Checkpoint nguyên tử** `last.pt` (model + optimizer + step + RNG) và
  `best.pt` khi val cải thiện; `--resume` nối tiếp đúng trạng thái;
  `--max-hours` tự lưu và thoát trước khi phiên Kaggle hết hạn (~11,5 giờ).
- `--iters` là **tổng** số bước của cả quá trình — khi resume giữ nguyên
  `--iters` để lịch LR không lệch.
- Đã kiểm thử trên CPU: 1 tiến trình, DDP 2 tiến trình, FSDP 2 tiến trình,
  resume cả hai chế độ. Phiên `moe-tiny` 20.000 bước trên Kaggle CPU là
  bằng chứng chạy thật dài hạn của pipeline này.

### Lệnh mẫu

```bash
# Cài đặt
python3 -m venv .venv && source .venv/bin/activate
pip install torch sentencepiece datasets safetensors numpy protobuf

# Smoke test pilot ~10M (CPU cũng chạy được)
python3 train.py --name pilot-10m --iters 1000 --batch 8 --seq 512
python3 train.py --name pilot-10m --resume        # nối tiếp khi ngắt

# Thí nghiệm moe-tiny (kiểm chứng MoE trước khi train lớn)
python3 train.py --config moe-tiny --name moe-tiny --data-dir <thu-muc-du-lieu> \
  --seq 1024 --batch 8 --accum 8 --lr 1e-3 --warmup 500 \
  --iters 20000 --eval-every 500 --save-every 250 --max-hours 11

# Pretrain moe-1b trên Kaggle T4x2 (mỗi phiên ~11 giờ, resume qua nhiều phiên)
python3 train.py --config moe-1b --name moe-1b --data-dir /kaggle/input/<dataset> \
  --out-dir /kaggle/working/ckpt --seq 1024 --batch 8 --accum 8 --lr 6e-4 \
  --warmup 2000 --iters <tong-so-buoc> --eval-every 500 --save-every 250 \
  --max-hours 11
# phiên sau: thêm --resume, giữ nguyên mọi tham số khác
```

Ngân sách pretrain `moe-1b`: ~10 tỷ token train (5 tỷ duy nhất × ~2 lượt đọc)
× 6 × 303,6M ≈ 1,8×10¹⁹ FLOP → **khoảng 150–170 giờ GPU** (ước tính;
Kaggle miễn phí T4×2 cho 30 giờ/tuần nên cần nhiều tuần, hoặc GPU tài trợ).

### Tham số `train.py` chính

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `--config` | `pilot` | Cấu hình trong `CONFIGS` |
| `--name` | `pilot-10m` | Tên run (thư mục checkpoint) |
| `--data-dir` / `--out-dir` | `data/` / `checkpoints/` | Dữ liệu token / nơi lưu checkpoint |
| `--iters` | 1000 | **Tổng** số optimizer step (giữ nguyên khi resume) |
| `--batch` / `--accum` | 8 / 1 | Micro-batch mỗi thiết bị / số micro-step gộp gradient |
| `--seq` | 512 | Độ dài chuỗi train |
| `--lr` / `--min-lr-ratio` | 1e-3 / 0,1 | Learning rate đỉnh / tỷ lệ LR cuối |
| `--warmup` / `--decay-frac` | 100 / 0,2 | Bước warmup / phần cuối giảm LR (WSD) |
| `--wd` | 0,1 | Weight decay (AdamW) |
| `--eval-every` / `--save-every` | 100 / 0 | Chu kỳ eval / lưu checkpoint (0 = cùng lúc eval) |
| `--val-batches` | 20 | Số batch validation mỗi lần eval |
| `--max-hours` | 0 | Tự lưu và thoát sau N giờ (Kaggle ~11,5) |
| `--resume` | — | Nối tiếp từ `last.pt` |
| `--device` / `--gpus` / `--shard` | `auto` | Tự dò thiết bị, số GPU, DDP/FSDP |
| `--grad-ckpt` | `auto` | Gradient checkpointing khi bộ nhớ chật |
| `--compile` | tắt | `torch.compile` (chỉ DDP/1 GPU) |

---

## 7. Cách chạy suy luận (chat / eval)

Checkpoint sau train có dạng:

```
checkpoints/<run>/
  last.pt   # resume: model + optimizer + step + RNG
  best.pt   # chỉ khi val cải thiện
  hf/       # layout Hugging Face: config.json, model.safetensors,
            # tokenizer.model, tokenizer_config.json, special_tokens_map.json
```

```bash
# Chat trong terminal (tự chọn CUDA / MPS / CPU)
python3 chat.py --ckpt checkpoints/<run>/hf
python3 chat.py --ckpt checkpoints/<run>/last.pt --temp 0.7 --top-k 40 --top-p 0.95 --max-new 64

# Đo chất lượng: perplexity held-out + factual VI/EN
python3 eval.py --ckpt checkpoints/<run>/hf
```

Trên **Mac Apple Silicon**: cài như trên, `torch` tự dùng MPS/CPU,
không cần cài thêm. Đây cũng là đường nghiệm thu cuối của dự án:
chủ dự án tự chạy `chat.py`/`eval.py` trên Mac M1 và báo lại kết quả.

Lưu ý định dạng: `infer.py` nạp được cả thư mục HF lẫn file `.pt`.
File `.pt` là pickle của PyTorch — **chỉ nạp checkpoint từ nguồn tin cậy**
(hoặc dùng `weights_only=True` kèm allowlist khi kiểm tra file lạ);
bản HF `model.safetensors` an toàn hơn để chia sẻ.

---

## 8. Đa đường chạy: PyTorch, Hugging Face, GGUF, MLX

Cùng một checkpoint, bốn đường suy luận — nhờ giữ đúng chuẩn Llama/Mixtral:

| # | Đường | Cách chạy | Trạng thái |
|---|---|---|---|
| 1 | **PyTorch native** (đường gốc) | `chat.py` / `eval.py` qua `model.py` + `infer.py` | ✅ Đã chứng minh (pilot + moe-tiny) |
| 2 | **Hugging Face transformers** | `AutoModelForCausalLM.from_pretrained("checkpoints/<run>/hf")` | ✅ Đã chứng minh (nạp + so logits khớp Mixtral) |
| 3 | **GGUF + llama.cpp** (máy yếu, CPU ít RAM) | `convert_hf_to_gguf.py` rồi `llama-cli` | ⬜ Chưa chứng minh trên máy build hiện tại (xem FAILURE_LEDGER F6); checkpoint đã đúng layout nên convert không cần sửa |
| 4 | **MLX** (Mac Apple Silicon) | `mlx_lm.convert` + `mlx_lm.generate` | ⬜ Chưa kiểm chứng (MLX không chạy trên Linux); lệnh ở dưới |

```bash
# GGUF (khi đã có llama.cpp)
git clone --depth 1 https://github.com/ggerganov/llama.cpp
python3 llama.cpp/convert_hf_to_gguf.py checkpoints/<run>/hf \
  --outfile checkpoints/<run>/brosllm-q4.gguf --outtype q4_k_m
./llama.cpp/build/bin/llama-cli -m checkpoints/<run>/brosllm-q4.gguf \
  -p "Thủ đô của Việt Nam là"

# MLX (trên Mac)
pip install mlx-lm
mlx_lm.convert --hf-path checkpoints/<run>/hf --mlx-path checkpoints/<run>/mlx --quantize
mlx_lm.generate --model checkpoints/<run>/mlx \
  --prompt "Thủ đô của Việt Nam là" --max-tokens 64
```

Kích thước file chạy ước tính của `moe-1b`: Q4 ~616 MB, Q8 ~1.157 MB —
máy RAM 4–8 GB chạy được không cần GPU; tốc độ sinh token ngang model
dense ~300M vì chỉ 303,6M tham số kích hoạt mỗi token.

---

## 9. Đánh giá chất lượng

Không chỉ nhìn loss. Kế hoạch đo gồm:

- **Perplexity theo miền** (VI, EN, code, toán, tài chính) trên tập giữ riêng
  cố định, tách từ đầu và chống nhiễm vào dữ liệu train.
- **Factual VI+EN** (`eval.py`): 14 câu tự viết (thủ đô, phép tính, kiến thức
  cơ bản) — đếm câu trả lời đúng; là mốc so sánh giữa các lần chạy.
- **Benchmark chuẩn** (giai đoạn sau): VMLU (tiếng Việt), GSM8K test,
  MBPP (code), ARC, HellaSwag/PIQA (tiếng Anh, so với Lyra-326M trên cùng bộ đo).
- **Tài chính**: bộ câu hỏi tự xây về kế toán VAS, phân tích BCTC, luật chứng
  khoán VN; FinQA; kiểm tra số liệu bằng engine BrosAnalyst.
- **Công nghệ**: hỏi đáp kỹ thuật giữ lại từ Stack Exchange (không đưa vào train).
- **Hệ thống**: tỷ lệ gọi công cụ thành công, tỷ lệ nói "không biết" đúng lúc,
  độ trễ / token-giây / RAM trên **máy yếu tham chiếu** (CPU 4 nhân, RAM 4 GB).

---

## 10. Kết quả đã đo

| Mốc | Kết quả đo thật |
|---|---|
| Pilot ~10M, smoke test 250 bước CPU | Val loss 6,97; perplexity ~1.126 (model ngẫu nhiên ≈ 8.000); factual 0/14 — bình thường với smoke test |
| Dữ liệu v1 | 5.221.710 tài liệu sau lọc; 4,75 tỷ token train; 56,5 triệu token val |
| `moe-tiny` 20.000 bước (Kaggle CPU, nhiều phiên resume) | **Hoàn thành 15/12/2026**; val loss tốt nhất **2,7038 @ bước 15.500** (perplexity ≈ 15); checkpoint cuối đủ 752.179.233 byte, manifest khớp |
| Kiểm chứng kiến trúc | Logits khớp tuyệt đối với HF `MixtralForCausalLM`; DDP/FSDP/resume kiểm thử trên CPU |
| `moe-1b` | **Chưa train** — chờ ~150–170 giờ GPU |

Cách đọc val loss 2,7038 của moe-tiny: model 24,9M kích hoạt, train trên
một phần dữ liệu, đạt mức "viết được câu ngắn đọc hiểu được" nhưng chưa phải
trợ lý dùng được. Giá trị của chặng này là chứng minh pipeline end-to-end
(dữ liệu → tokenize → train → checkpoint → resume qua nhiều phiên → router
MoE ổn định) trước khi đốt GPU cho bản 1B. Chất lượng tự thân kỳ vọng của
`moe-1b` sau pretrain đầy đủ ước ngang dense ~500–600M — đây là **ước tính**,
phải đo lại bằng benchmark ở mục 9, không phải cam kết.

---

## 11. Lộ trình

| Giai đoạn | Việc | Cổng đi tiếp |
|---|---|---|
| 0. Dữ liệu | Tokenizer 32k; lọc, khử trùng; ~5 tỷ token uint16 | ✅ Xong v1 (4,75 tỷ token train) |
| 1. Thí nghiệm | `moe-tiny`: ổn định router, LR, tỷ lệ dữ liệu | ✅ Xong 20.000 bước, best val 2,4672 |
| 2. Pretrain | `moe-1b` theo WSD, ~10 tỷ token train, ~150–170 giờ GPU | Val loss giảm đều; benchmark tăng |
| 3. Kéo dài context | 1.024 → 4.096 (RoPE) | Perplexity ngữ cảnh dài ổn |
| 4. Hậu huấn luyện | SFT (làm theo yêu cầu, nói "không biết" khi không chắc) → giao thức gọi công cụ `<tool>calc(...)</tool>`, `py(...)`, `search(...)`, `analyst(...)` → DPO/RL có phần thưởng kiểm chứng được (đáp án toán đúng, code qua test, gọi công cụ thành công) | Vượt Lyra-326M trên bộ đo chung; tỷ lệ gọi công cụ đạt ngưỡng |
| 5. Đóng gói | GGUF Q4/Q8 + MLX; đo trên máy yếu tham chiếu; RAG cục bộ (BM25 → embedding nhỏ tự train) | Đạt RAM/tốc độ mục tiêu trên CPU 4 nhân, RAM 4 GB |

Tài liệu thiết kế đầy đủ: [DE_XUAT_KIEN_TRUC.md](DE_XUAT_KIEN_TRUC.md).
Mọi lỗi gặp trên đường đi và cách sửa: [FAILURE_LEDGER.md](FAILURE_LEDGER.md).

---

## 12. Cấu trúc repo

```
BrosLLM/
  model.py               # Transformer Llama/Mixtral tự viết: RoPE, SwiGLU,
                         # RMSNorm, GQA, MoE top-2, tied embeddings, CONFIGS
  train.py               # Huấn luyện: tự dò GPU/CPU, DDP/FSDP, fp16/bf16,
                         # WSD, gộp gradient, checkpoint nguyên tử, resume
  infer.py               # Nạp model + tokenizer dùng chung (HF dir hoặc .pt)
  chat.py                # Chat trong terminal
  eval.py                # Perplexity held-out + factual VI/EN
  moe_fetch.py           # Tải dữ liệu thô đa nguồn (thread pool)
  moe_synth.py           # Sinh dữ liệu toán/tài chính/công cụ (đáp án tính bằng code)
  moe_filter.py          # Lọc chất lượng/miền (fastText tự train), PII,
                         # chống nhiễm eval, khử trùng (process pool)
  moe_tokenizer.py       # Kiểm tra/cài tokenizer 32k
  moe_tokenize.py        # Tokenize streaming ra uint16 (process pool)
  moe_verify.py          # Kiểm chứng bộ dữ liệu sau tokenize
  moe_common.py          # Hằng số/hàm dùng chung cho pipeline dữ liệu
  fetch_fineweb.py       # Tải FineWeb/FineWeb-2
  fetch_starcoder.py     # Tải dữ liệu code
  prep_data.py           # Pilot: Wikipedia VI+EN, train tokenizer 8k
  prep_extra.py          # Pilot: trộn văn bản chung + toán GSM8K
  prep_code.py           # Pilot: trộn code CPython + FineWeb EN
  pack_data.py           # Đóng gói dữ liệu
  brosllm-moe1b-data.ipynb  # Notebook xây dữ liệu trên Kaggle CPU
  DE_XUAT_KIEN_TRUC.md   # Đề xuất kiến trúc, ngân sách, lộ trình chi tiết
  README_DATA_MOE.md     # Thiết kế pipeline dữ liệu v1
  FAILURE_LEDGER.md      # Nhật ký lỗi công khai: mọi lỗi + cách sửa
  README.md              # File này
```

Dữ liệu token, checkpoint và log chạy **không** nằm trong repo (dung lượng
lớn, xem mục dưới). Repo chỉ chứa mã nguồn và tài liệu.

---

## 13. Trọng số và checkpoint

- **Repo này chứa mã nguồn + tài liệu, không chứa trọng số.** Lý do:
  checkpoint `moe-tiny` nặng 752.179.233 byte (~752 MB, gồm optimizer để
  resume); GitHub chặn file > 100 MB và snapshot push chỉ nhận UTF-8.
  Trọng số suy luận thuần (safetensors/GGUF) của `moe-1b` sau này dự kiến
  phát hành qua GitHub Releases hoặc Hugging Face Hub, không commit vào git.
- Checkpoint `moe-tiny` bước 20.000 hiện lưu ở Kaggle Dataset riêng tư
  `santran686/brosllm-moe-tiny-cpu-checkpoints` (kèm `manifest.json` ghi
  `latest_step`), và bản sao cục bộ của dự án (giữ 3 bản gần nhất:
  19.000 / 19.500 / 20.000 theo quy tắc luân phiên).
- Dữ liệu pretrain v1 lưu ở Kaggle Dataset riêng tư
  `santran686/brosllm-moe1b-data-v1` (~4,05 GB nén).
- Muốn tự tạo checkpoint: chạy `train.py` theo mục 6; checkpoint xuất ra
  `checkpoints/<run>/` gồm `last.pt`, `best.pt` và thư mục `hf/`.

---

## 14. Giới hạn trung thực

- **Chưa có model dùng được.** `moe-1b` chưa pretrain; `moe-tiny` chỉ là
  bản kiểm chứng pipeline. Mọi mô tả năng lực ở mục 1 là **mục tiêu thiết kế**,
  chưa phải kết quả đo.
- Model ~300M kích hoạt **không thắng được model lớn về kiến thức rộng**;
  "thông minh" ở đây nghĩa là suy luận tốt trên cùng cỡ, bịa ít hơn nhờ
  SFT "không biết" + kiểm chứng, và đo được bằng benchmark.
- Chưa SFT/DPO nên model pretrain xong cũng **chưa biết trả lời theo yêu cầu**
  và còn có thể bịa tự tin — đó là việc của giai đoạn 4.
- Đường GGUF và MLX **chưa kiểm chứng thực tế** trong dự án này (mục 8).
- Dữ liệu v1 còn các cắt scope đã ghi: thiếu OpenStax/arXiv, khử trùng mới
  ở mức hash toàn văn, tokenizer train trên mẫu nhỏ, dữ liệu suy luận mới
  đạt 250M/500M token mục tiêu.
- Số liệu thời sự (giá, BCTC mới, lãi suất) **không** nằm trong trọng số;
  cần công cụ/RAG đi kèm mới trả lời đúng.

---

## 15. Giấy phép và nguồn dữ liệu

- Mã nguồn trong repo: dự án chưa chốt giấy phép phát hành chính thức;
  trước khi dùng lại, vui lòng liên hệ chủ dự án. (Tài liệu tham chiếu
  Lyra-326M theo Apache-2.0; mã BrosLLM tự viết, không sao chép từ Lyra
  hay nanoGPT.)
- Dữ liệu huấn luyện chỉ dùng nguồn giấy phép mở hoặc văn bản công:
  Wikipedia (CC BY-SA), FineWeb/FineWeb-2/FineWeb-Edu (ODC-By),
  GSM8K/MATH (MIT), Stack Exchange (CC BY-SA), SEC EDGAR (văn bản công),
  văn bản pháp luật Việt Nam (không thuộc đối tượng bảo hộ quyền tác giả
  theo Luật SHTT Điều 15), tài liệu kỹ thuật chính thức theo giấy phép
  từng nguồn, mã nguồn mở theo giấy phép từng dự án. Chi tiết từng nguồn
  ở [DE_XUAT_KIEN_TRUC.md](DE_XUAT_KIEN_TRUC.md) mục 6 và
  [README_DATA_MOE.md](README_DATA_MOE.md).
- Không dùng tin tức, blog hay sách có bản quyền khi chưa được phép.
