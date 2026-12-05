# Báo cáo thí nghiệm của nhóm 4: SDFT, từ Lab 1 đến Lab 2

*Cập nhật 04/12/2026. Mọi con số ở đây lấy từ `results/` (một file JSON cho mỗi lần đánh giá, có đủ từng câu trả lời) và từ W&B project `sdft-continual-learning`.*

Tài liệu này dùng để đọc hiểu trước khi bảo vệ poster. Tài liệu gồm 4 phần:

1. Đề bài poster yêu cầu những gì.
2. Lab 2 đang ở đâu.
3. Nhóm đã chạy những thí nghiệm nào, ra số gì, và đọc số đó thế nào.
4. Những câu thầy có thể hỏi, cùng câu trả lời trung thực.

---

## 1. Yêu cầu của poster

Poster là sản phẩm của **hai** phần đề bài gộp lại: milestone 3 `analysis.md` (phản biện lý thuyết) và Lab 2 `empirics.md` (chứng minh bằng thực nghiệm). Phần tái hiện (Lab 1) đã được trình bày trong bộ slide nộp trước đó. Đề bài viết rõ: *"The deck already told the full story. The poster is the distilled argument."*

### 1.1 Hình thức

- Đúng **một file `.pptx`, một slide, khổ A2 dọc** (420 × 594 mm), nộp qua Moodle.
- Buổi workshop là **bài thi vấn đáp cuối kỳ**: nhóm đứng trình bày ngay trên poster và trả lời giám khảo tại đó.

### 1.2 Nội dung bắt buộc (các "mức sàn" trong `analysis.md`)

| Yêu cầu | Số lượng tối thiểu | Điều kiện |
|---|---|---|
| Điểm mạnh của phương pháp | **≥ 3** | Mỗi điểm phải có bằng chứng từ paper hoặc từ phần tái hiện, không được chỉ khẳng định |
| Hạn chế (limitation) | **≥ 2** | Là hạn chế **lý thuyết**, paper chưa trả lời, phát biểu đủ rõ để **thiết kế được thí nghiệm** kiểm chứng |
| Hướng phát triển | **≥ 2** | Mỗi hướng **gắn với một hạn chế** ở trên, đọc như lời giải cho hạn chế đó |

### 1.3 Quy tắc trình bày (`empirics.md`)

- Mỗi hạn chế được trình bày thành **một cặp: lập luận lý thuyết đặt cạnh bằng chứng đo được**, đi từng vấn đề một.
- Nếu chứng minh được hơn 2 hạn chế, chỉ chọn **2 hạn chế nổi bật nhất** đưa lên poster. Các hạn chế còn lại ghi trong `README.md`, kèm bằng chứng.
- **Mỗi con số của nhóm phải trỏ tới một run W&B.** Số không truy được nguồn bị coi là "unbacked".
- Các run Lab 2 nằm cùng W&B project nhưng **gắn tag riêng**. Nhóm dùng tag `lab2`.

### 1.4 Vì sao poster trông "toàn phản biện"?

Vì đề bài yêu cầu đúng như vậy: milestone 3 chỉ phản biện **lý thuyết** (giả định ẩn, tính đúng của các khẳng định, cách đặt bài toán, câu chuyện độ phức tạp), còn Lab 2 chứng minh các điểm yếu đó bằng số đo. Tuy vậy, poster **không chỉ có phản biện**:

- Dải trên cùng có **3 điểm mạnh** (S1–S3), mỗi điểm kèm số liệu. Đề bài nói rõ: *"praise argued with evidence scores the same as criticism argued with evidence"*. Khen có bằng chứng được tính điểm ngang chê có bằng chứng.
- Phần lớn diện tích dành cho **2 hạn chế**, vì mỗi hạn chế cần đủ hai cột lý thuyết và thực nghiệm. Đề bài gọi đây là *"the poster's strongest axis"*.
- Dải cuối có **2 hướng phát triển**.

Nếu muốn poster cân bằng hơn, có thể nói rõ hơn kết quả tái hiện: **SDFT có hơn SFT ở Science 7B (+4,7 pp, p = 0,047)**. Đó là bằng chứng cho điểm mạnh S1. Nhưng không được bỏ hai hạn chế, vì đó là phần bắt buộc.

### 1.5 Poster hiện đáp ứng tới đâu

| Yêu cầu | Trạng thái |
|---|---|
| 3 điểm mạnh có bằng chứng | ✅ S1, S2, S3, mỗi điểm có số và run W&B |
| 2 hạn chế lý thuyết | ✅ H1 (lý thuyết reverse KL ≠ thực tế forward KL), H2 (SDFT bị chặn bởi chất lượng teacher) |
| Mỗi hạn chế có bằng chứng thực nghiệm | ⚠️ **Chưa đủ.** H1 mới có một minh hoạ số chạy trên CPU (không phải LLM). H2 có bằng chứng quan sát từ Lab 1 nhưng chưa có thí nghiệm có kiểm soát. Các ô Lab 2 đều đang ghi "chờ chạy" |
| 2 hướng phát triển gắn với 2 hạn chế | ✅ Hướng 1 ← H1, Hướng 2 ← H2 |
| Số của nhóm có run W&B | ✅ cho Lab 1; ❌ Lab 2 chưa có run nào |

**Đây là chỗ yếu nhất hiện nay.** Đề bài yêu cầu điểm yếu trở thành *"measurable facts"*, nên cần chạy Lab 2 trước khi bảo vệ.

---

## 2. Lab 2 đang ở đâu

**Tóm lại: code đã viết xong và đã kiểm tra trên máy, nhưng chưa có thí nghiệm nào chạy.**

| Hạng mục | Trạng thái |
|---|---|
| Code (`src/demo_noise.py`, các cờ `--kl_mode`, `--log_both_kl`, `--demo_noise` trong trainer/evaluate, các job `lab2_*` trong `scripts/kaggle_jobs.sh`, `tests/test_lab2.py`) | Viết xong, **chưa commit, chưa push** lên GitHub |
| Unit test `tests/test_lab2.py` | Chạy trên máy ngày 04/12: **6 passed, 2 skipped** (2 test cần thư viện GPU nên bị bỏ qua khi chạy local) |
| Chạy trên Kaggle | **Chưa.** Notebook Kaggle `git clone` repo từ GitHub, mà GitHub chưa có code Lab 2, nên không thể đã chạy |
| Kết quả trong `results/` | Không có file `lab2-*` nào |

### 2.1 Ba thí nghiệm đã thiết kế

Tất cả chạy trên Qwen2.5-3B, task Science, đúng cấu hình run 3B của Lab 1, và **mỗi run chỉ đổi một nút vặn** (chi tiết trong `docs/huong_dan_lab2.md`).

| Job | Kiểm chứng | Cách làm | Thời gian ước tính |
|---|---|---|---|
| `lab2_smoke` | Code chạy được | Run rất nhỏ (16 mẫu, 128 token) | ~20–30 phút |
| `lab2_e4` | **H1** | SDFT `--kl_mode forward` vs `--kl_mode reverse`, mỗi run ghi **cả hai** chiều KL; thêm SFT; có đánh giá prior | ~7 giờ (2 × T4) |
| `lab2_teacher` | **H2, bước 1** | Độ chính xác teacher (3B và 7B) khi tráo tỉ lệ p = 0 / 0,5 / 1 demo sang demo của câu khác | ~1,5 giờ |
| `lab2_e5` | **H2, bước 2** | SDFT và SFT với p = 0,5 và p = 1 | ~5–6 giờ (2 × T4) |

### 2.2 Để Lab 2 chạy được

1. Commit và push code Lab 2 lên `main`.
2. Chạy `lab2_smoke` trước để chắc code chạy.
3. Chạy song song `lab2_e4` (tài khoản A) và `lab2_e5` (tài khoản B), sau đó chạy `lab2_teacher`.
4. Tải output về `results/lab2/`, rồi điền số vào poster.

Tổng thời gian khoảng một ngày nếu dùng 2 tài khoản Kaggle song song.

---

## 3. Các thí nghiệm nhóm đã chạy (Lab 1)

### 3.1 Cấu hình chung

| Thành phần | Paper | Nhóm | Vì sao khác |
|---|---|---|---|
| Mô hình | Qwen2.5-7B-Instruct | Qwen2.5-7B-Instruct (và 3B cho E3) | — |
| Dữ liệu | Bộ dữ liệu do tác giả công bố | **Cùng bộ đó**, đọc từ bản mirror HF `Baokin/sdft-official-data`; đã kiểm tra trùng khớp với GitHub | — |
| Số mẫu train | Toàn bộ (Science 2 674, Tool 4 046) | **Tập con 14 %: Science 352, Tool 528.** SFT và SDFT dùng **đúng cùng các mẫu** | T4 đo được 50,6 s/mẫu (Science); toàn bộ dữ liệu, 2 epoch sẽ mất ~71 giờ |
| Fine-tuning | Full FT, bf16, H200 | **LoRA r = 32, mọi lớp linear; QLoRA 4-bit NF4 khi train; đánh giá fp16 trên 2 × T4** | Kaggle T4 16 GB |
| Learning rate | sweep {5e-6, 1e-5, 5e-5} | 1e-4, không sweep | LoRA cần LR cao hơn; ngân sách |
| Batch | sweep {16, 32, 64} | 16 (22 bước/epoch với 352 mẫu) | Giữ số bước tương đương paper ở batch 32 |
| Epoch | SFT 1, SDFT 2 | SFT 1, SDFT 2 (chọn epoch tốt nhất trên val) | — |
| EMA teacher | α ∈ {0,01; 0,02; 0,05} | α = 0,01 | Giống code chính thức |
| Loss SDFT | Lý thuyết: reverse KL; thực tế: forward KL từng token | **Forward KL từng token**, bỏ 3 token đầu | Giống code chính thức |
| Độ dài sinh tối đa | 2048 | 1024 | Giống code chính thức; tỉ lệ bị cắt ≤ 1,8 % |
| Seed | 3 | **1** (seed 42) | Ngân sách |
| Val | — | 5 % tập train tách ra (data seed 0), dùng chọn epoch | — |
| Prior (6 benchmark) | đầy đủ | lm-eval-harness, `--limit 0.25` (25 % mỗi benchmark) | Thời gian T4 |

**Hệ quả quan trọng nhất:** với 352 mẫu, SFT chỉ có **22 bước tối ưu** và SDFT có 44 bước. Đây là lý do chính khiến độ chính xác tuyệt đối của nhóm thấp hơn paper nhiều. Vì vậy, mọi so sánh trên poster dùng **chênh lệch cặp giữa SDFT và SFT**: cùng dữ liệu, cùng cấu hình, cùng câu hỏi test.

### 3.2 E1: Science Q&A, 7B (test, n = 507)

| Phương pháp | Paper | Nhóm | W&B |
|---|---|---|---|
| Base | 32,1 % | **32,5 %** | `dkbn0qev` |
| SFT (epoch 1) | 66,2 % | **36,5 %** | `5ovyo04j` |
| SDFT (epoch 2, tốt nhất trên val) | 70,2 % | **41,2 %** | test `4px6nl5i` |

- SDFT trên val: epoch 1 đạt 39,6 %, epoch 2 đạt 41,8 % (n = 134). Vì vậy chọn epoch 2.
- **Kiểm định cặp** trên cùng 507 câu:

| So sánh | Δ | Bootstrap 95 % CI | McNemar p |
|---|---|---|---|
| SFT − Base | +3,9 pp | [−1,2; +8,9] | 0,138 (không có ý nghĩa thống kê) |
| SDFT − Base | +8,7 pp | [+3,6; +13,8] | 0,001 |
| **SDFT − SFT** | **+4,7 pp** | **[+0,2; +9,1]** | **0,047** |

**Cách đọc:**

- Base khớp paper (32,5 so với 32,1), nên pipeline đánh giá đúng.
- SFT và SDFT đều thấp hơn paper khoảng 30 pp, chủ yếu vì chỉ train trên 14 % dữ liệu với LoRA.
- Dù vậy, **chiều kết quả giống paper**: SDFT hơn SFT 4,7 pp, paper báo 4,0 pp. Kết quả có ý nghĩa thống kê nhưng sát ngưỡng (p = 0,047, CI chạm gần 0), và chỉ có 1 seed.

### 3.3 E2: Tool Use, 7B (test, n = 97)

| Phương pháp | Paper | Nhóm | W&B |
|---|---|---|---|
| Base | 42,9 % | **41,2 %** | `brrhsz1p` |
| SFT (epoch 1) | 63,2 % | **62,9 %** | `sv8cpi0m` |
| SDFT (**chỉ epoch 1**) | 70,6 % | **61,9 %** | test `zeqs4yqw` |

| So sánh | Δ | Bootstrap 95 % CI | McNemar p |
|---|---|---|---|
| SFT − Base | +21,6 pp | [+12,4; +32,0] | < 0,001 |
| SDFT − Base | +20,6 pp | [+12,4; +28,9] | < 0,001 |
| **SDFT − SFT** | **−1,0 pp** | **[−10,3; +9,3]** | **1,00** |

**Cách đọc:**

- Base và SFT gần như trùng paper.
- SDFT **không hơn SFT**. Tuy vậy, kết luận này yếu vì ba lý do:
  1. SDFT chỉ được đánh giá ở epoch 1. Run bị CUDA OOM hai lần và chạy chậm (10–18 phút/bước khi câu trả lời dài dần), nên epoch 2 không kịp.
  2. Tập test chỉ có 97 câu, nên CI rộng ±10 pp. Với cỡ mẫu này không thể phát hiện được chênh lệch 7 pp như paper báo.
  3. Teacher Tool Use của nhóm yếu (xem 3.5).

### 3.4 E3: kích thước mô hình, Science

| Mô hình | Base (test) | Teacher (val, có demo) | SFT (test) | SDFT (test) | SDFT − SFT | p |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | 27,8 % | 89,6 % | 34,7 % | 37,3 % (epoch 1) | +2,6 pp, CI [−2,4; +7,5] | 0,35 |
| Qwen2.5-7B | 32,5 % | 92,5 % | 36,5 % | 41,2 % (epoch 2) | +4,7 pp | 0,047 |

- Run SDFT 3B (`a0d9b8f7`) dừng ở bước 41/44. Phần đánh giá epoch 2 bị lỗi, nên dùng epoch 1.
- Bản 1,5B **không chạy** vì hết GPU quota.

**Cách đọc:** mô hình lớn hơn thì SDFT hơn SFT nhiều hơn (+2,6 lên +4,7), cùng chiều với Fig. 5 của paper. Nhưng chênh lệch ở 3B không có ý nghĩa thống kê, và chỉ có 2 điểm dữ liệu.

### 3.5 Teacher: mô hình có demo trong ngữ cảnh (val)

Đây là phép đo trực tiếp cho **giả định In-Context** của paper: mô hình nhìn thấy lời giải mẫu c thì phải trả lời gần như hoàn hảo.

| Teacher | Độ chính xác | n | Paper |
|---|---|---|---|
| 7B, Science | **92,5 %** | 134 | — |
| 3B, Science | **89,6 %** | 134 | — |
| 7B, Tool Use | **55,9 %** (strict: 55,4 %) | 202 | **100 %** (§3.2, đọc tay 50 mẫu) |

Đây là bằng chứng chính cho **H2** trên poster: ở Science teacher tốt (~90 %) và SDFT hơn SFT; ở Tool Use teacher chỉ đạt 56 % và lợi thế của SDFT biến mất.

### 3.6 Năng lực cũ (prior capabilities): 6 benchmark, `--limit 0.25`

| Mô hình | Trung bình (Paper → Nhóm) |
|---|---|
| Base 7B | 65,5 → **67,3** |
| SFT Science | 53,4 → **68,1** |
| SDFT Science | 64,5 → **69,0** |
| SFT Tool Use | 56,0 → **69,5** |
| SDFT Tool Use | 65,4 → **70,0** |

**Cách đọc:**

- Paper thấy SFT **quên** nặng (53,4 so với 65,5). Nhóm **không thấy quên** ở cả SFT lẫn SDFT.
- Lý do hợp lý nhất: LoRA chỉ đổi rất ít tham số, và chỉ có 22–44 bước train. Vì vậy, nhóm **không kiểm chứng được** điểm mạnh "SDFT quên ít hơn SFT" trong cấu hình này. Trên poster, S2 dẫn số của paper, còn số của nhóm chỉ để cho thấy SDFT không gây hại.
- Ngay cả Base của nhóm cũng lệch paper ở từng benchmark: HellaSwag 52,9 so với 62,0, HumanEval 90,2 so với 65,8. Đó là do khác phiên bản harness, chat template và `--limit`. **Chỉ so các số prior trong nội bộ nhóm**, không so từng số với paper.

### 3.7 Minh hoạ số cho H1 (CPU, không phải LLM)

Được sinh bằng `scripts/make_poster.py`, hàm `toy_kl`. Cho một teacher có hai mode (hai đỉnh), student chỉ có một mode (một Gaussian), rồi tìm nghiệm tối ưu theo từng loại KL:

| Mục tiêu | Nghiệm student | Xác suất đặt vào vùng teacher gần như bằng 0 |
|---|---|---|
| Forward KL (thuật toán thực tế của paper) | μ = 37,5; σ = 22,2: phủ cả hai đỉnh | **26,5 %** |
| Reverse KL (lý thuyết §3.1) | μ = 22; σ = 4,5: bám một đỉnh | **0,3 %** |

Ý nghĩa: khi student không biểu diễn được teacher (ví dụ vì không thấy c), hai mục tiêu cho **nghiệm khác nhau**. Do đó chứng minh IRL ở §3.1 (dựa trên reverse KL) không áp dụng được cho thuật toán đã tạo ra kết quả (forward KL). Đây **chỉ là minh hoạ**, không phải bằng chứng trên LLM. Bằng chứng thật cần đến `lab2_e4`.

### 3.8 Sự cố và những gì chưa làm được

| Sự cố | Hệ quả |
|---|---|
| T4 chậm hơn ước tính 4–5 lần (50,6 s/mẫu) | Phải dùng tập con 14 % |
| SDFT Tool 7B bị CUDA OOM 2 lần (19/11, 21/11) | Chỉ có epoch 1 |
| SDFT 3B dừng ở bước 41/44, đánh giá epoch 2 lỗi | Dùng epoch 1 |
| 1,5B (E3) | Không chạy, vì hết quota |
| Job `sft_sci_2ep` (SFT 7B Science 2 epoch, cùng ngân sách với SDFT) | Đã viết job, **chưa có kết quả** trong repo |
| 3 seed | Chỉ có 1 seed |

---

## 4. Câu hỏi có thể gặp khi bảo vệ

**"Số của nhóm thấp hơn paper 30 pp, vậy có tái hiện được không?"**
Số tuyệt đối thì không, vì nhóm chỉ train trên 14 % dữ liệu với LoRA (22 bước SFT). Nhưng các số kiểm soát (Base Science, Base Tool, SFT Tool) đều khớp paper trong vòng 2 pp, nên pipeline đúng. Và chênh lệch SDFT − SFT ở Science (+4,7 pp) cùng chiều, cùng cỡ với paper (+4,0 pp).

**"Teacher Tool Use 55,9 % có phải do code của nhóm sai?"**
Không loại trừ được hoàn toàn: prompt và bộ so khớp đáp án có thể khác của tác giả. Nhưng có ba điều chắc chắn:
- Cùng code đó cho teacher Science đạt 92,5 %.
- SFT Tool đạt 62,9 %, khớp paper.
- Paper tự kiểm teacher Tool chỉ bằng cách **đọc tay 50 mẫu**.

Lập luận của H2 không phụ thuộc vào con số 55,9 %. H2 chỉ nói rằng khi teacher kém thì SDFT mất lợi thế, và `lab2_e5` kiểm chứng điều đó bằng cách **chủ động** làm teacher kém đi.

**"Bằng chứng cho H1 chỉ là ví dụ đồ chơi?"**
Đúng, cho tới khi `lab2_e4` chạy xong. Lập luận lý thuyết thì độc lập với thí nghiệm: gradient của forward KL là cross-entropy với nhãn mềm (giống DAgger), không phải policy gradient của phần thưởng r. Chính README của repo tác giả cũng thừa nhận mọi kết quả dùng forward KL.

**"Sao chọn 2 hạn chế này?"**
Hai hạn chế này đều là **lý thuyết** (đúng yêu cầu milestone 3). Mỗi cái đánh vào một trụ cột của paper: H1 vào §3.1 (SDFT ≡ IRL), H2 vào §3.2 (giả định In-Context). Và mỗi cái **thiết kế được thí nghiệm** chỉ đổi một nút vặn. Các điểm yếu khác nằm trong README, mỗi điểm kèm bằng chứng: chi phí (sinh rollout chiếm 50–56 % mỗi bước SDFT, nên SDFT tốn ít nhất gấp đôi SFT), lợi thế "ít quên" mất đi khi dùng LoRA, và kết luận Tool Use chỉ dựa trên 97 câu test.

**"Một seed thì tin được không?"**
Chỉ tin được ở mức có kiểm định cặp. McNemar và bootstrap đều tính trên cùng các câu hỏi test, nên phần dao động do đề bài được loại bỏ. Phần dao động do seed thì chưa đo được. Run SDFT forward của `lab2_e4` chính là một lần chạy lại run 3B của Lab 1 (37,3 %). Chênh lệch giữa hai lần chạy cho biết mức dao động đó.
