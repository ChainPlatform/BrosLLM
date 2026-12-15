# BrosLLM

**BrosLLM** là mô hình ngôn ngữ nhỏ tiếng Việt và tiếng Anh, tự huấn luyện
từ đầu, tập trung vào tài chính và công nghệ, chạy tốt trên máy cấu hình
thấp không cần GPU.

Model hiện tại là **moe-tiny**, đã huấn luyện xong 20.000 bước và công khai
trọng số tại Hugging Face:
[santran686/BrosLLM](https://huggingface.co/santran686/BrosLLM).

## Vì sao dùng MoE

MoE (Mixture of Experts) tách sức chứa kiến thức khỏi chi phí tính toán:
mỗi token chỉ chạy qua một phần nhỏ của model, nên máy yếu vẫn chạy nhanh
mà model vẫn chứa được nhiều kiến thức. Với moe-tiny, tổng tham số là
62,7 triệu nhưng mỗi token chỉ kích hoạt 24,9 triệu.

Việc khó không dựa vào trí nhớ của model: số liệu chính xác do công cụ
tính, thông tin mới lấy từ tài liệu, kết quả được kiểm chứng trước khi
trả lời. Model lo hiểu yêu cầu, lập kế hoạch, gọi công cụ và diễn đạt.

## Thông số moe-tiny

| Hạng mục | Giá trị |
|---|---|
| Kiến trúc | Transformer decoder-only, layout Mixtral |
| Tổng tham số | 62,7 triệu |
| Tham số kích hoạt mỗi token | 24,9 triệu |
| Số lớp / chiều ẩn | 8 / 384 |
| Attention | GQA 6 đầu Q / 2 đầu KV, RoPE |
| Chuyên gia | 10 mỗi lớp, chọn 2 cho mỗi token, FFN SwiGLU 512 |
| Từ vựng | 32.000 token SentencePiece BPE, tách từng chữ số |
| Ngữ cảnh | 1.024 token |
| Ngôn ngữ | Tiếng Việt, tiếng Anh |
| File trọng số | Một file `model.safetensors` fp16, khoảng 150 MB |
| Huấn luyện | 20.000 bước, 163,84 triệu token |
| Val loss tốt nhất | 2,4672 |

## Dữ liệu

Bộ dữ liệu gồm 5.221.710 tài liệu sau lọc, 4,75 tỷ token huấn luyện và
56,5 triệu token kiểm chứng. Tỷ lệ miền: kiến thức chung và giáo dục
tiếng Việt 22%, tiếng Anh 18%, tài chính/kinh tế/kế toán/pháp lý 15%,
công nghệ 15%, code 12%, toán 8%, suy luận và gọi công cụ sinh bằng
chương trình 10%.

Nguồn dữ liệu đều có giấy phép mở hoặc là văn bản công: Wikipedia,
FineWeb, FineWeb-2, FineWeb-Edu, GSM8K, MATH, Stack Exchange, SEC EDGAR,
văn bản pháp luật Việt Nam, tài liệu kỹ thuật chính thức và mã nguồn mở.
Dữ liệu toán, tài chính và vết gọi công cụ do chương trình sinh, đáp án
được tính lại bằng code nên số liệu đúng tuyệt đối.

Quy trình xử lý: tải đa nguồn, sinh dữ liệu, lọc chất lượng và miền bằng
bộ phân loại tự huấn luyện, lọc thông tin cá nhân, loại trùng với bộ
đánh giá, khử trùng lặp, token hóa và kiểm chứng.

## Cách dùng

```python
from transformers import AutoModelForCausalLM
import sentencepiece as spm
import torch

model = AutoModelForCausalLM.from_pretrained("santran686/BrosLLM")
sp = spm.SentencePieceProcessor(model_file="tokenizer.model")

prompt = "Thủ đô của Việt Nam là"
ids = torch.tensor([[sp.bos_id()] + sp.encode(prompt, out_type=int)])
out = model.generate(ids, max_new_tokens=32, do_sample=False)
print(sp.decode(out[0].tolist()))
```

## Giới hạn

Đây là model nền: nó nối tiếp văn bản, chưa được dạy trả lời theo yêu
cầu. Model nhỏ nên kiến thức và suy luận còn hạn chế, có thể lặp câu
hoặc nói sai một cách tự tin. Không dùng để tư vấn tài chính, y tế hay
pháp lý. Thông tin thời sự không nằm trong trọng số.

## Giấy phép

Trọng số công khai cho mục đích nghiên cứu. Dữ liệu huấn luyện thuộc
giấy phép của từng nguồn nêu trên.
