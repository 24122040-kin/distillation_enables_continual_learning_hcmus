# Chạy Lab 2 trên Kaggle: tài khoản A (Hiếu) và B (Kin)

Deadline: hết ngày **thứ Bảy 05/12**.

**Quota GPU:** tài khoản A chỉ còn khoảng 1 giờ GPU trong tuần. Quota Kaggle reset lúc **00:00 UTC thứ Bảy, tức 7:00 sáng 05/12** (giờ Việt Nam).
- Quota tính theo **giờ phiên có bật GPU**, kể cả lúc GPU ngồi chờ.
- Vì vậy chạy xong là **tắt phiên ngay**: góc phải trên → **Stop session**.
- Xem quota còn lại: kaggle.com → ảnh đại diện → **Settings**, hoặc ngay trong panel phải của notebook.

## Lịch chạy

| Giờ | Tài khoản | Việc | Xong khoảng |
|---|---|---|---|
| **Tối 04/12, ngay bây giờ** | A (Hiếu) | `lab2_smoke` với 1 giờ quota còn lại, **chạy xong tắt phiên ngay**, gửi phần cuối log ô 3 để kiểm tra | +25 phút |
| Tối 04/12, nếu B còn **≥ 8 giờ** quota | B (Kin) | `lab2_e5` (Hạn chế 2), chờ smoke trên A đạt rồi mới chạy | sáng 05/12 |
| **7:00 sáng 05/12** | A | Ưu tiên 1: `lab2_pair "sdft:forward:0" "sdft:reverse:0"` (Hạn chế 1, bản rút gọn) | ~11:00 |
| 7:00 sáng 05/12, nếu B chưa chạy tối qua | B | `lab2_e5` | ~13:30–14:00 |
| Khi A xong ưu tiên 1 | A | `lab2_teacher` | ~12:30 |
| Còn dư thời gian | A hoặc B | Bản đầy đủ `lab2_e4` (thêm SFT và prior), **chỉ khi kịp xong trước ~19:00** | |
| **Chậm nhất 16:00** | cả hai | Tải output, gửi kết quả để điền poster và nộp | |

**Vì sao sáng chạy bản rút gọn trước:**
- `lab2_pair` xong trong khoảng 4 giờ và đủ số cho Hạn chế 1: độ chính xác của SDFT forward và reverse, cùng đường `train/kl_forward` và `train/kl_reverse`.
- Nếu có lỗi phải chạy lại, vẫn còn thời gian trong ngày.
- Bản đầy đủ `lab2_e4` mất 7–8 giờ. Hỏng một lần là hết ngày.
- Số SFT (p = 0) đã có từ Lab 1: 3B SFT đạt 34,7 %, cùng cấu hình.

### Các lệnh cho ô 3

| Việc | Ô 3 | Thời gian |
|---|---|---|
| Smoke | `!bash scripts/kaggle_jobs.sh lab2_smoke` | ~25 phút |
| Hạn chế 1, rút gọn (**ưu tiên 1**) | `!bash scripts/kaggle_jobs.sh lab2_pair "sdft:forward:0" "sdft:reverse:0"` | ~4 giờ |
| Hạn chế 2, đầy đủ | `!bash scripts/kaggle_jobs.sh lab2_e5` | ~6–7 giờ |
| Teacher theo tỉ lệ nhiễu (3B và 7B) | `!bash scripts/kaggle_jobs.sh lab2_teacher` | ~1,5 giờ |
| Hạn chế 1, đầy đủ (thêm SFT và prior) | `!bash scripts/kaggle_jobs.sh lab2_e4` | ~7–8 giờ |

Nếu quota của B cũng thiếu, Hạn chế 2 chạy **bản rút gọn** (~5 giờ, gồm cả teacher 3B), đặt trong ô 3:

```python
!bash scripts/kaggle_jobs.sh lab2_pair "sdft:forward:1" "sft:forward:1 sft:forward:0.5"
!TEACHER_MODELS=3B bash scripts/kaggle_jobs.sh lab2_teacher
```

---

## Phần chung: tạo một notebook (làm lại y hệt cho mỗi job)

### 1. Tạo notebook

1. kaggle.com → **Create → New Notebook**. Đặt tên theo job, ví dụ `lab2-e4`.
2. Panel phải → **Session options**: **Accelerator** `GPU T4 x2`, **Internet** `On`.
3. Panel phải → **Add-ons → Secrets**:
   - Nếu đã có `WANDB_API_KEY` thì chỉ cần **tick Attach**.
   - Nếu chưa có: **Add Secret**, Label `WANDB_API_KEY`, Value là **API key W&B của Kin** (lấy ở https://wandb.ai/authorize), rồi **tick Attach**.
   - Cả hai tài khoản đều dùng key của Kin, để mọi run vào chung project của nhóm.
   - Không dán key vào ô code.
4. Xoá ô code mẫu, rồi tạo 3 ô dưới đây.

### 2. Ba ô code

**Ô 1**: đăng nhập W&B

```python
%cd /kaggle/working
import os, wandb
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
os.environ["WANDB_PROJECT"] = "sdft-continual-learning"
wandb.login(key=os.environ["WANDB_API_KEY"], verify=True)
```

**Ô 2**: lấy code Lab 2. Chú ý `-b feat/lab2`: code Lab 2 nằm trên nhánh này, chưa có trên `main`.

```python
%cd /kaggle/working
!rm -rf /kaggle/working/distillation_enables_continual_learning_hcmus
!git clone --depth 1 -b feat/lab2 https://github.com/24122040-kin/distillation_enables_continual_learning_hcmus.git /kaggle/working/distillation_enables_continual_learning_hcmus
%cd /kaggle/working/distillation_enables_continual_learning_hcmus
!git log --oneline -1
!bash scripts/kaggle_jobs.sh setup
```

**Ô 3**: chạy đúng **một** job. Thay `TEN_JOB` bằng `lab2_smoke`, `lab2_e4`, `lab2_e5` hoặc `lab2_teacher`.

```python
!bash scripts/kaggle_jobs.sh TEN_JOB
```

### 3. Kiểm tra trước khi chạy (khoảng 5 phút)

Bấm **Run** ô 1, rồi ô 2. **Chưa chạy ô 3.**

- Ô 1 in ra `True` hoặc `Logged in`. Nếu báo lỗi, kiểm tra lại secret đã tick **Attach** chưa.
- Ô 2: dòng `git log` là `feat: Lab 2 critique experiments ...` hoặc một commit mới hơn trên nhánh `feat/lab2`. Cuối ô có chữ `Tesla T4`.

### 4. Chạy job dài (mọi job trừ smoke)

1. Góc phải trên → **Save Version** → chọn **Save & Run All (Commit)** → **Save**.
2. Kaggle chạy toàn bộ notebook ở chế độ nền. Có thể **tắt phiên đang mở và đóng trình duyệt**. Job vẫn chạy và tự lưu output khi xong.
3. Theo dõi ở **Your Work → notebook → Versions**, hoặc trên W&B.

---

## Tài khoản A (Hiếu)

### Bước A1. `lab2_smoke` (chạy trực tiếp, ngồi chờ ~25 phút)

1. Tạo notebook `lab2-smoke` theo phần chung. Ô 3:

   ```python
   !bash scripts/kaggle_jobs.sh lab2_smoke
   ```

2. Bấm **Run** cả 3 ô ngay trong phiên, **không** dùng Save Version.
3. **Smoke đạt** khi có đủ hai điều:
   - Cuối log ô 3 có các dòng chứa `"acc"`.
   - Trên W&B (lọc tag `lab2-smoke`), run `lab2-smoke-sdft` có **cả hai** biểu đồ `train/kl_forward` và `train/kl_reverse`, với giá trị là số chứ không phải `NaN`.
4. Smoke đạt → **nhắn Kin bắt đầu B1 ngay**, rồi làm A2.
5. Smoke lỗi → chép khoảng 50 dòng cuối log ô 3 gửi để sửa. **Không chạy job dài.**

### Bước A2. Lúc 7:00 sáng 05/12: Hạn chế 1 (Save & Run All)

1. Tạo notebook mới `lab2-h1` theo phần chung. Ô 3 (bản rút gọn, ~4 giờ):

   ```python
   !bash scripts/kaggle_jobs.sh lab2_pair "sdft:forward:0" "sdft:reverse:0"
   ```

   Bản đầy đủ `lab2_e4` (thêm SFT và prior, ~7–8 giờ) chỉ chạy khi còn dư thời gian, xem bảng lịch ở đầu file.

2. Kiểm tra ô 1 và ô 2, rồi **Save Version → Save & Run All (Commit)**.
3. Job này chạy trên 2 GPU song song: GPU0 là SDFT forward, GPU1 là SDFT reverse. Mỗi run train xong thì tự đánh giá test.
4. Sau ~30 phút, lọc W&B theo tag `lab2`: phải thấy **2 run train chạy cùng lúc**, `lab2-sdft_science_…_forward_s42` và `…_reverse_s42`.

---

## Tài khoản B (Kin)

### Bước B1. `lab2_e5` (Save & Run All): tối nay nếu B còn ≥ 8 giờ quota và A đã báo smoke đạt, nếu không thì 7:00 sáng 05/12

1. Tạo notebook `lab2-e5` theo phần chung. Ô 3:

   ```python
   !bash scripts/kaggle_jobs.sh lab2_e5
   ```

2. Kiểm tra ô 1 và ô 2, rồi **Save Version → Save & Run All (Commit)**.
3. Job này chạy trên 2 GPU song song:
   - GPU0: SDFT p=1 → SFT p=1.
   - GPU1: SDFT p=0,5 → SFT p=0,5.
4. Sau ~30 phút, trên W&B (tag `lab2`) phải thấy 2 run có `noise1` và `noise0.5` trong tên đang chạy.

### Bước B2. `lab2_teacher` (Save & Run All): ai rảnh trước thì chạy (thường là A, sau Bước A2)

1. Tạo notebook `lab2-teacher`. Ô 3:

   ```python
   !bash scripts/kaggle_jobs.sh lab2_teacher
   ```

2. **Save & Run All (Commit)**.
3. Job này chỉ đánh giá, không train: 6 run `lab2-teacher-…-noise{0,0.5,1}` cho 3B và 7B.

---

## Khi một job hỏng hoặc hết giờ

Các job **chạy tiếp được** từ chỗ dừng:
- Run đã có `epoch1/` thì được bỏ qua.
- File kết quả `.json` đã có thì không đánh giá lại.
- SDFT đang dở thì chạy tiếp từ `resume/`.

Lưu ý về quota: chạy lại vẫn tốn quota GPU. Trước khi chạy lại, kiểm tra tài khoản còn đủ giờ.

Cách chạy lại:

1. Tạo notebook mới, cùng cài đặt như trên.
2. **Add Input → Your Work → Notebooks** → chọn notebook vừa hỏng.
3. Thêm ô này **giữa ô 2 và ô 3**:

   ```python
   !mkdir -p /kaggle/working/checkpoints /kaggle/working/eval_results
   !cp -r /kaggle/input/*/checkpoints/* /kaggle/working/checkpoints/
   !cp -r /kaggle/input/*/eval_results/* /kaggle/working/eval_results/ 2>/dev/null || true
   ```

4. Ô 3 giữ nguyên job cũ, rồi **Save & Run All**.

Muốn biết lỗi ở đâu, xem trong tab **Output** của notebook hỏng:
- `eval_results/FAILED.txt`: bước nào lỗi.
- `eval_results/lab2_gpu0.log` và `lab2_gpu1.log`: log đầy đủ của từng GPU.

Gửi các file này để sửa.

---

## Khi job xong: gửi kết quả

1. Mở notebook → **Versions** → version đã chạy xong → tab **Output**.
2. Tải về:
   - mọi file `eval_results/lab2-*.json`;
   - thư mục `eval_results/prior/lab2-*` (chỉ `lab2_e4` có);
   - các file `lab2_gpu*.log` và `FAILED.txt` nếu có.
3. **Không cần** tải thư mục `checkpoints/`, vì rất nặng.
4. Gửi các file trên (nén zip) để đưa vào `results/lab2/` và điền vào poster.

| Job | Các file kết quả phải có |
|---|---|
| `lab2_pair` (Hạn chế 1) | `lab2-test-sdft_…_forward_s42-epoch1.json`, `lab2-test-sdft_…_reverse_s42-epoch1.json` |
| `lab2_e4` | `lab2-test-sdft_…_forward_s42-epoch1.json`, `lab2-test-sdft_…_reverse_s42-epoch1.json`, `lab2-test-sft_science_…_n352_s42-epoch1.json`, 3 thư mục `prior/lab2-*` |
| `lab2_e5` | `lab2-test-sdft_…_forward_noise1_s42-epoch1.json`, `…noise0.5…`, `lab2-test-sft_…_noise1_s42-epoch1.json`, `…noise0.5…` |
| `lab2_teacher` | 6 file `lab2-teacher-Qwen2.5-{3B,7B}-Instruct-science-noise{0,0.5,1}.json` |
