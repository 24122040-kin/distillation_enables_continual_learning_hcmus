# Hướng dẫn chạy Lab 2: thí nghiệm kiểm chứng hai hạn chế cho poster

Tất cả thí nghiệm dùng **Qwen2.5-3B-Instruct trên Science** (352 mẫu train, seed 42, QLoRA 4-bit, 1 T4 mỗi run)
với **đúng cấu hình của các run 3B ở Lab 1**. Mỗi run Lab 2 chỉ khác "run sinh đôi" ở Lab 1 đúng **một nút vặn**.
Mọi run Lab 2 có tag **`lab2`** trên W&B và tên bắt đầu bằng **`lab2-`**, cùng project `sdft-continual-learning`.

## 1. Ba thí nghiệm và hạn chế mà chúng kiểm chứng

| Job | Hạn chế (poster) | Lập luận lý thuyết (paper) | Thí nghiệm | Đo gì |
|---|---|---|---|---|
| `lab2_e4` | **H1. Lý thuyết lệch thực tế** | §3.1 chứng minh SDFT ≡ IRL chỉ với **reverse KL** cấp chuỗi (Eq. 1, 6); thực tế dùng **forward KL** (§3 "Practical Implementation", README repo gốc) với bộ ước lượng có độ chệch (App. A.1) | SDFT `--kl_mode forward` vs `--kl_mode reverse`; mỗi run log **cả hai** chiều KL (`--log_both_kl`). Kèm SFT cùng ngân sách | Độ chính xác test, prior (6 benchmark), đường `train/kl_forward` và `train/kl_reverse` |
| `lab2_teacher` | **H2. SDFT bị chặn bởi chất lượng teacher** (bước 1) | Giả định In-Context (Eq. 4) cần điều kiện **Optimality** (§3.2); paper chỉ kiểm ở 1 model, 1 dataset | Teacher (model + demo trong ngữ cảnh) khi tỉ lệ p = 0 / 0.5 / 1 demo bị **tráo sang demo của câu khác**; 3B và 7B | `eval/acc` trên val, tách `acc_clean` / `acc_corrupted` |
| `lab2_e5` | **H2** (bước 2) | Nếu teacher không còn gần tối ưu thì "reward nội tại" (Eq. 5) không còn chỉ đúng hướng | SDFT và SFT với p = 0.5 và p = 1 (p = 0 lấy từ `lab2_e4`) | Độ chính xác test của SDFT và SFT theo p |

**Cách đọc kết quả cho poster:**

- **H1:** Nếu reverse ≠ forward rõ rệt, dù tốt hơn hay kém hơn, thì kết quả trong paper đến từ một thuật toán mà phần lý thuyết không mô tả. Đường `train/kl_reverse` của run forward cho biết khi train bằng forward KL, mục tiêu của lý thuyết có giảm hay không.
- **H2:** Vẽ trục x là độ chính xác teacher (theo p), trục y là mức SDFT − Base và SFT − Base. Nếu mức lợi của SDFT giảm theo chất lượng teacher, thì giả định In-Context là điểm yếu đơn lẻ của phương pháp. Nếu SDFT bền hơn SFT, đó là một điểm mạnh và cũng ghi được lên poster.
- Demo bị tráo là **demo thật của một câu khác**, nên độ dài và văn phong giữ nguyên, chỉ cặp câu hỏi–demo bị sai. **Nhãn đúng không bị đổi**, nên điểm luôn được chấm theo đáp án thật. SFT và SDFT bị tráo **đúng cùng các mẫu** (`src/demo_noise.py`, test trong `tests/test_lab2.py`).

## 2. Thời gian và lịch chạy

Run SDFT 3B ở Lab 1 mất khoảng 9 phút/step, 22 step/epoch, tức **khoảng 3,2 tiếng/epoch** trên một T4.

| Thứ tự | Job | Thời gian ước tính | Gợi ý tài khoản |
|---|---|---|---|
| 1 | `lab2_smoke` | ~20–30 phút | A, trước tiên |
| 2 | `lab2_e4` | ~7 tiếng (GPU0: SDFT forward → SFT, có prior; GPU1: SDFT reverse, có prior) | A |
| 2 | `lab2_e5` | ~5–6 tiếng (GPU0: p=1; GPU1: p=0.5) | B, chạy song song với A |
| 3 | `lab2_teacher` | ~1,5 tiếng (cả 2 GPU) | ai xong trước |

Mỗi run SDFT dừng sau 8 tiếng (`MAX_HOURS`), và mỗi chuỗi GPU bị ngắt sau 11,1 tiếng (`CHAIN_SECONDS`), để
notebook kết thúc và lưu output trước giới hạn 12 tiếng của Kaggle.

## 3. Các bước trên Kaggle

1. **Create → New Notebook**. Accelerator `GPU T4 x2`, Internet `On`, tick **Attach** cho secret `WANDB_API_KEY`.
2. **Ô 1** và **ô 2** giống hệt `docs/huong_dan_nguoi_2.md` (đăng nhập W&B; clone repo; `setup`). Dòng `git log`
   ở ô 2 phải là commit có chữ `Lab 2` hoặc mới hơn.
3. **Ô 3**: chạy đúng một job, ví dụ:

   ```python
   !bash scripts/kaggle_jobs.sh lab2_smoke
   ```

   Với `lab2_smoke`, bấm **Run** trực tiếp và chờ khoảng 20 phút. Cuối log phải có các dòng `"acc"`, và trên W&B phải
   có run `lab2-smoke-sdft` hiện **cả** `train/kl_forward` lẫn `train/kl_reverse`. Dòng `[ep 1 step 1/2] ... gen=…s train=…s`
   cho biết thời gian mỗi step với batch 8 và 128 token, chỉ dùng để kiểm tra code chạy được, không dùng để ước lượng thời gian.

4. Với các job dài (`lab2_e4`, `lab2_e5`, `lab2_teacher`): **Save Version → Save & Run All (Commit)**, rồi tắt phiên.
5. Sau khoảng 30 phút, mở W&B và lọc theo tag `lab2`. Phải thấy 2 run train chạy cùng lúc, `train/kl_loss` là số, không phải `NaN`.

### Nếu một job chưa xong (hết giờ, lỗi giữa chừng)

Job có thể chạy lại từ chỗ dừng: run đã có `epoch1/` thì được bỏ qua, file kết quả `.json` đã có thì không đánh giá lại,
còn SDFT đang dở thì chạy tiếp từ checkpoint `resume/`. Tạo notebook mới, **Add Input → Your Work → Notebooks** → chọn
notebook cũ, rồi thêm ô này trước ô 3:

```python
!mkdir -p /kaggle/working/checkpoints /kaggle/working/eval_results
!cp -r /kaggle/input/*/checkpoints/* /kaggle/working/checkpoints/
!cp -r /kaggle/input/*/eval_results/* /kaggle/working/eval_results/ 2>/dev/null || true
```

Lỗi của từng bước được ghi vào `eval_results/FAILED.txt`. Log của từng GPU nằm ở `eval_results/lab2_gpu0.log` và `lab2_gpu1.log`.

## 4. Thu kết quả về repo

Tải output của notebook (tab **Output**), chép các file `lab2-*.json` và thư mục `prior/lab2-*` vào `results/lab2/`, rồi commit.
Mọi con số trên poster phải trỏ về một file trong `results/lab2/` và một run W&B có tag `lab2`.

| Kết quả cần có | File / run W&B |
|---|---|
| SDFT forward (Lab 2), test | `lab2-test-sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_forward_s42-epoch1` |
| SDFT reverse, test | `lab2-test-sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_reverse_s42-epoch1` |
| SFT p=0 / 0.5 / 1, test | `lab2-test-sft_science_Qwen2.5-3B-Instruct_n352[_noise0.5|_noise1]_s42-epoch1` |
| SDFT p=0.5 / 1, test | `lab2-test-sdft_science_Qwen2.5-3B-Instruct_n352_ema0.01_forward_noise{0.5,1}_s42-epoch1` |
| Teacher 3B/7B theo p | `lab2-teacher-Qwen2.5-{3B,7B}-Instruct-science-noise{0,0.5,1}` |
| Đường KL khi train | run `lab2-sdft_science_…_{forward,reverse}_s42`, biểu đồ `train/kl_forward`, `train/kl_reverse` |
| Prior | `prior-lab2-sdft_…_forward_s42`, `prior-lab2-sdft_…_reverse_s42`, `prior-lab2-sft_…_s42` |

Run SDFT forward của Lab 2 cũng là một lần chạy lại run 3B của Lab 1 (37.3 %). Chênh lệch giữa hai con số này
cho thấy mức dao động giữa các lần chạy, nên ghi cạnh mọi so sánh trên poster.
