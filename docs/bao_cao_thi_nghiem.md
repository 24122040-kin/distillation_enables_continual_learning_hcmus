# Báo cáo thí nghiệm của nhóm 4: SDFT, từ Lab 1 đến Lab 2

*Cập nhật tối 05/12/2026, sau khi có kết quả Lab 2 cho Hạn chế 1 và `lab2_e5` cho Hạn chế 2. Mọi con số ở đây lấy từ `results/` (một file JSON cho mỗi lần đánh giá, có đủ từng câu trả lời) và từ W&B project `sdft-continual-learning`.*

Tài liệu này dùng để đọc hiểu trước khi bảo vệ poster. Tài liệu gồm 4 phần:

1. Đề bài poster yêu cầu những gì.
2. Lab 2: tiến độ và kết quả.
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
| Mỗi hạn chế có bằng chứng thực nghiệm | H1: ✅ **đã có** thí nghiệm trên LLM (mục 2.2). H2: ✅ `lab2_e5` xong (mục 2.3): **xác nhận nửa đầu, bác nửa sau** của dự đoán; ⏳ `lab2_teacher` đang chạy |
| 2 hướng phát triển gắn với 2 hạn chế | ✅ Hướng 1 ← H1, Hướng 2 ← H2 |
| Số của nhóm có run W&B | ✅ Lab 1; ✅ Lab 2 phần H1 và SFT/SDFT của H2 (tag `lab2`); ⏳ teacher của H2 |

Việc còn lại: điền độ chính xác teacher ở p = 0,5 và 1 khi `lab2_teacher` xong (để đặt các điểm Lab 2 lên hình H2), và điền 2 ô KL của bảng H1 khi có file CSV xuất từ W&B.

---

## 2. Lab 2: tiến độ và kết quả

### 2.1 Tiến độ (05/12)

Tất cả chạy trên Qwen2.5-3B, task Science, đúng cấu hình run 3B của Lab 1. **Mỗi run chỉ khác run sinh đôi ở Lab 1 đúng một nút vặn.** Code nằm trên nhánh `feat/lab2`. Unit test `tests/test_lab2.py`: 6 passed, 2 skipped. Run kiểm tra `lab2_smoke` chạy đạt trong đêm 04/12.

| Job | Kiểm chứng | Nội dung | Trạng thái |
|---|---|---|---|
| `lab2_pair "sdft:forward:0" "sdft:reverse:0"` | **H1** | SDFT train bằng forward KL và bằng reverse KL; mỗi run ghi **cả hai** chiều KL | ✅ Xong. Kết quả ở mục 2.2 |
| `lab2_teacher` | **H2, bước 1** | Độ chính xác teacher (3B và 7B) khi tráo tỉ lệ p = 0 / 0,5 / 1 demo sang demo của câu khác | ⏳ Đang chạy (tài khoản A). Cả 3B lẫn 7B mất khoảng 6–7 giờ; 3 run 3B là phần cần cho poster |
| `lab2_e5` | **H2, bước 2** | SDFT và SFT với p = 0,5 và p = 1 | ✅ Xong (Kin push lên `feat/lab2`, commit `9ce78bd`). Kết quả ở mục 2.3 |

Do quota GPU, phần H1 chạy **bản rút gọn** `lab2_pair` thay cho `lab2_e4`, nên không có số prior và không có run SFT mới. Số SFT dùng lại từ Lab 1 (3B, 34,7 %, cùng cấu hình). Số liệu nằm ở `results/lab2/`, và `results/lab2/summary_lab2.md` được sinh lại bằng lệnh `python scripts/lab2_results.py`.

### 2.2 Kết quả Hạn chế 1: forward KL hay reverse KL

**Câu hỏi.** §3.1 chứng minh "SDFT ≡ Inverse RL" cho **reverse KL**, nhưng mọi kết quả của paper chạy bằng **forward KL**. Nếu đổi sang đúng mục tiêu mà lý thuyết mô tả thì kết quả có đổi không, và quá trình train có khác không?

**Độ chính xác trên tập test** (507 câu, cùng 352 mẫu train, seed 42, 1 epoch = 22 bước):

| Run | Acc test | Bị cắt | W&B train / test |
|---|---|---|---|
| SDFT forward (Lab 1) | 37,3 % | — | `a0d9b8f7` |
| **SDFT forward (Lab 2)** | **35,1 %** | 0,6 % | `b370e53e` / `g1rxc0jw` |
| **SDFT reverse (Lab 2)** | **39,1 %** | 0,8 % | `87ae4d41` / `4bch67na` |
| SFT (Lab 1) | 34,7 % | — | `0oxz9j4b` |

**Kiểm định cặp** trên cùng 507 câu:

| So sánh (B − A) | Δ | Bootstrap 95 % CI | McNemar p |
|---|---|---|---|
| SDFT reverse − SDFT forward (Lab 2) | **+3,9 pp** | [−0,8; +8,7] | 0,10 |
| SDFT forward: Lab 2 − Lab 1 (cùng cấu hình, chạy lại) | −2,2 pp | [−6,7; +2,4] | 0,39 |
| SDFT reverse (Lab 2) − SFT (Lab 1) | +4,3 pp | [−0,4; +9,1] | 0,09 |

**Diễn biến lúc train** (log `results/lab2/a-lab2-pair/lab2_gpu*.log`, cột `kl=` là KL của chiều đang được train):

| | Run forward | Run reverse |
|---|---|---|
| KL được train: 3 bước đầu → 3 bước cuối | 0,20 → 0,11 | 0,19 → 0,11 |
| KL chiều kia ở bước cuối (W&B summary) | KL_rev = 0,108 | KL_fwd = 0,129 |
| Độ dài câu trả lời | ổn định 338–596 token | **co lại còn 156–208 token ở bước 9–12** (trước đó ~410–475) |
| Đột biến | không có (cao nhất 0,36 ở bước 7) | **KL vọt 0,62 → 1,08 → 1,46 ở bước 9–11**, gấp ~10 lần trung vị, rồi hồi lại từ bước 13 |
| Thời gian | 3,46 giờ, ~8 phút/bước | 3,06 giờ, ~8 phút/bước |

**Cách đọc:**

1. **Chênh lệch độ chính xác chưa có ý nghĩa thống kê.** Reverse cao hơn forward 3,9 pp nhưng p = 0,10, CI chứa 0. Chạy lại forward với đúng cấu hình Lab 1 cũng đã lệch 2,2 pp. Nghĩa là dao động giữa hai lần chạy cỡ 2 pp, và 3,9 pp chỉ gần gấp đôi mức đó.
2. **Khác biệt rõ ràng nằm ở diễn biến lúc train.** Run reverse có một đợt mất ổn định: KL tăng khoảng 10 lần, và câu trả lời co còn khoảng 1/3 độ dài. Đây đúng là hành vi "bám một mode" (mode-seeking) mà lý thuyết dự đoán cho reverse KL, giống minh hoạ số ở mục 3.7: student bỏ bớt các cách trả lời dài để tập trung vào vùng teacher cho xác suất cao. Run forward không gặp hiện tượng này.
3. **Hệ quả cho Hạn chế 1.** Hai mục tiêu **không thay thế được cho nhau**: cùng dữ liệu, cùng điểm xuất phát, nhưng diễn biến train khác hẳn và độ chính xác cuối cũng khác. Như vậy chứng minh IRL ở §3.1 mô tả một thuật toán khác với thuật toán đã tạo ra các con số trong paper. Thí nghiệm **không** cho thấy forward KL làm hại kết quả. Ngược lại, mục tiêu của lý thuyết còn cho số cao hơn, nhưng kém ổn định hơn.
4. **Không nên nói quá.** Không được nói "reverse tốt hơn forward", vì chưa có ý nghĩa thống kê, chỉ 1 seed, 1 mô hình, 1 task. Cách nói đúng: *"đổi sang mục tiêu của lý thuyết làm thay đổi cả diễn biến train lẫn kết quả; lý thuyết không giải thích được thuật toán mà paper thực sự dùng."*

Còn thiếu: đường đầy đủ của **chiều KL không được train** (KL_rev của run forward và KL_fwd của run reverse) chỉ có trên W&B. Khi Kin xuất 2 file CSV, `scripts/lab2_results.py` sẽ tự điền 2 ô "chờ W&B" trên poster. Biểu đồ dạng sparkline trong log cho thấy KL_rev của run forward **cũng giảm dần**. Nghĩa là train bằng forward KL vẫn kéo mục tiêu của lý thuyết đi xuống, nhưng phải chờ số chính xác mới kết luận được.

### 2.3 Kết quả Hạn chế 2: khi demo, tức teacher, kém đi

**Câu hỏi.** SDFT học từ chính mô hình có demo trong ngữ cảnh (teacher), còn SFT học thẳng từ demo. Nếu teacher kém đi thì SDFT có mất lợi thế so với SFT không? Cách làm teacher kém đi: tráo một tỉ lệ p demo sang demo của **câu khác**, ở cả tập train lẫn val. Mọi thứ khác giữ nguyên như run 3B của Lab 1.

**Độ chính xác trên tập test** (507 câu, 352 mẫu train, seed 42; p = 0 là run Lab 1):

| p (demo bị tráo) | SFT | SDFT | SDFT − SFT | Bootstrap 95 % | McNemar p |
|---|---|---|---|---|---|
| 0 (Lab 1) | 34,7 % | 37,3 % | +2,6 pp | [−2,4; +7,5] | 0,35 |
| 0,5 | 32,7 % | 33,7 % | +1,0 pp | [−4,3; +6,1] | 0,77 |
| 1 | **25,0 %** | 32,7 % | **+7,7 pp** | [+2,4; +13,0] | **0,006** |

Mô hình base 3B chưa train đạt 27,8 %. So với p = 0: SDFT ở p = 1 giảm 4,5 pp (p = 0,08); SFT ở p = 1 giảm 9,7 pp (p < 0,001). Độ chính xác teacher ở p = 0,5 và 1 sẽ có khi `lab2_teacher` xong.

**Cách đọc (đây là phần cần nắm kỹ nhất):**

1. **Nửa đầu của Hạn chế 2 được xác nhận.** SDFT giảm dần khi demo kém đi: 37,3 → 33,7 → 32,7. SDFT đúng là bị chặn bởi chất lượng teacher. Mức giảm ở p = 1 gần ngưỡng ý nghĩa (p = 0,08) và lớn gấp đôi dao động giữa hai lần chạy đã đo (2,2 pp).
2. **Nửa sau, dự đoán "SDFT − SFT co lại", bị bác.** Khoảng cách không co mà **tăng** lên +7,7 pp, có ý nghĩa thống kê. Lý do: SFT học thẳng lời giải của câu khác nên bị hỏng nặng, còn thấp hơn cả base. SDFT thì vẫn cao hơn base khoảng 5 pp, vì teacher vẫn là chính mô hình, và khi demo sai nó vẫn trả lời bằng kiến thức của mình.
3. **Vì sao thí nghiệm không kiểm được đúng ý nhóm muốn.** Tráo demo làm hỏng **đồng thời** teacher của SDFT và nhãn của SFT. Hạn chế 2 nói về trường hợp teacher kém **trong khi demo vẫn đúng**, ví dụ Tool Use ở Lab 1: demo đúng, teacher chỉ đạt 55,9 %, và lợi thế của SDFT biến mất (−1,0 pp). Muốn kiểm tra sạch phải làm yếu teacher mà giữ demo đúng, ví dụ dùng mô hình nhỏ hơn làm teacher. Ý này được đưa vào Hướng 2 trên poster.
4. **Kết quả phụ có giá trị:** SDFT **bền hơn SFT khi demo bị nhiễu**. Paper không xét demo nhiễu, nên đây là một điểm mạnh mới của phương pháp, đo bằng thí nghiệm của nhóm.

**Trên poster:** dòng dự đoán ghi rõ "Lab 2 xác nhận nửa đầu và bác nửa sau", và dưới bảng có một đoạn kết quả sinh tự động từ số liệu (`h2_note` trong `scripts/lab2_results.py`). Báo một dự đoán bị bác là hợp lệ: yêu cầu của đề bài là hạn chế phải kiểm chứng được, và kết quả phải được báo trung thực.

W&B: các run `lab2-sdft_…_noise{0.5,1}_s42`, `lab2-sft_…_noise{0.5,1}_s42` và các run `lab2-test-…` tương ứng, tag `lab2`.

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

Ý nghĩa: khi student không biểu diễn được teacher (ví dụ vì không thấy c), hai mục tiêu cho **nghiệm khác nhau**. Do đó chứng minh IRL ở §3.1 (dựa trên reverse KL) không áp dụng được cho thuật toán đã tạo ra kết quả (forward KL). Đây **chỉ là minh hoạ**, không phải bằng chứng trên LLM. Bằng chứng trên LLM nằm ở mục 2.2: run reverse có đợt "co" câu trả lời đúng kiểu bám một mode.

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

Lập luận của H2 không phụ thuộc vào con số 55,9 %. H2 nói rằng SDFT chỉ giỏi bằng teacher của nó. `lab2_e5` chủ động làm teacher kém đi (tráo demo) và thấy SDFT giảm theo (mục 2.3).

**"Bằng chứng cho H1 chỉ là ví dụ đồ chơi?"**
Không. Minh hoạ số chỉ để giải thích trực quan. Bằng chứng trên LLM là thí nghiệm Lab 2 (mục 2.2): cùng Qwen2.5-3B, cùng 352 mẫu, chỉ đổi forward ↔ reverse. Diễn biến train khác hẳn (reverse có đợt KL ×10 và câu trả lời co còn 1/3), và độ chính xác khác 3,9 pp. Lập luận lý thuyết thì độc lập với thí nghiệm: gradient của forward KL là cross-entropy với nhãn mềm (giống DAgger), không phải policy gradient của phần thưởng r. Chính README của repo tác giả cũng thừa nhận mọi kết quả dùng forward KL.

**"Reverse còn cho kết quả cao hơn, vậy Hạn chế 1 có còn là hạn chế không?"**
Có. Hạn chế 1 không nói forward KL cho kết quả kém. Nó nói **lý thuyết của paper không mô tả thuật toán đã tạo ra kết quả của paper**. Thí nghiệm cho thấy hai mục tiêu cho diễn biến train và kết quả khác nhau, nên không thể dùng chứng minh cho reverse KL để giải thích các con số chạy bằng forward KL. Việc reverse có thể tốt hơn (chưa chắc chắn, p = 0,10) còn làm hạn chế này đáng nói hơn: paper có thể đang báo cáo một biến thể không tốt nhất của chính phương pháp mình. Hướng phát triển 1 trên poster trả lời đúng điểm này.

**"Vì sao run reverse lại mất ổn định?"**
Reverse KL phạt nặng khi student đặt xác suất vào chỗ teacher cho xác suất thấp, nên nó đẩy student về một vùng hẹp mà teacher chắc chắn (mode-seeking). Ở bước 9–11, student co câu trả lời còn ~160 token, KL tăng vọt, rồi hồi lại. Forward KL thì "phủ" mọi chỗ teacher có xác suất nên ít bị cú sốc này. Đây là giải thích hợp lý, chưa được tách riêng bằng thí nghiệm. Muốn chắc chắn phải chạy thêm seed.

**"Dự đoán của Hạn chế 2 bị bác, vậy Hạn chế 2 sai à?"**
Không sai, nhưng phải nói chính xác hơn. Hạn chế có hai phần. Phần "SDFT bị chặn bởi teacher" được xác nhận: SDFT giảm từ 37,3 xuống 32,7 khi demo bị tráo hết. Phần "lợi thế SDFT − SFT co lại" bị bác **trong thí nghiệm tráo demo**, vì tráo demo làm SFT hỏng còn nặng hơn (học thẳng lời giải sai, rơi xuống dưới base). Thí nghiệm này không tách được teacher kém với demo sai. Ở trường hợp teacher kém mà demo đúng (Tool Use, Lab 1) thì lợi thế của SDFT đúng là biến mất. Nhóm báo cả hai phần lên poster, và ghi thí nghiệm sạch hơn vào Hướng 2.

**"Vậy SDFT có điểm mạnh nào mà paper chưa nói?"**
Có: SDFT bền hơn SFT khi demo bị nhiễu. Ở p = 1, SDFT hơn SFT 7,7 pp (p = 0,006). Lý do là SDFT không học thẳng demo mà học từ chính mô hình nhìn thấy demo, nên demo sai chỉ làm teacher kém đi chứ không áp nhãn sai lên student.

**"Sao chọn 2 hạn chế này?"**
Hai hạn chế này đều là **lý thuyết** (đúng yêu cầu milestone 3). Mỗi cái đánh vào một trụ cột của paper: H1 vào §3.1 (SDFT ≡ IRL), H2 vào §3.2 (giả định In-Context). Và mỗi cái **thiết kế được thí nghiệm** chỉ đổi một nút vặn. Các điểm yếu khác nằm trong README, mỗi điểm kèm bằng chứng: chi phí (sinh rollout chiếm 50–56 % mỗi bước SDFT, nên SDFT tốn ít nhất gấp đôi SFT), lợi thế "ít quên" mất đi khi dùng LoRA, và kết luận Tool Use chỉ dựa trên 97 câu test.

**"Một seed thì tin được không?"**
Chỉ tin được ở mức có kiểm định cặp. McNemar và bootstrap đều tính trên cùng các câu hỏi test, nên phần dao động do đề bài được loại bỏ. Phần dao động giữa các lần chạy thì đã đo được một lần: run SDFT forward của Lab 2 là bản chạy lại run 3B của Lab 1 với đúng cấu hình. Kết quả 35,1 % so với 37,3 %, tức lệch 2,2 pp. Vì vậy mọi chênh lệch dưới khoảng 2–4 pp giữa hai run đơn lẻ cần được đọc thận trọng, kể cả +3,9 pp của reverse so với forward.
