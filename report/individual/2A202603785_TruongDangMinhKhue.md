# Day 23 · Báo cáo · nhánh AV

- Họ tên: Trương Đặng Minh Khuê
- MSSV: 2A202603785
- Nhánh chính: AV
- Dùng AI thế nào (nếu có): Dùng Claude Code (agent) hỗ trợ làm lab: viết lời giải 7 TODO + bonus trong `av_lab/solution.py`, soạn các câu dự đoán A–D (ghi bằng `run_lab.py predict` **trước** mỗi lần chạy, đúng thứ tự trong `results/runs.csv`), chạy thí nghiệm và soạn nháp báo cáo từ `results.json` / `results/*.csv`. Ngoài ra mình dùng AI để học: sau mỗi TODO nhờ vẽ diagram minh hoạ (thư mục `learn/`), hỏi thêm các khái niệm chưa rõ và làm quiz để tự kiểm tra mức hiểu.

Mọi số dưới đây là trung bình 4 seed, lấy từ `src/av/results.json` (A/B/C: `tuning_means`, `eval_means`; D: `D.final.means`) và `src/av/results/*.csv`. Seed tuning `[592168, 605462, 713455, 447608]`, seed eval `[550909, 95056, 180399, 468562]`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `24 passed` (gồm cả 2 test bonus ORU).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 3–4 (cost và gán). Lúc đầu mình tưởng Greedy / Hungarian và IoU / Euclid / Mahalanobis cùng làm một việc. Thực ra chúng là hai tầng khác nhau: tầng cost + gate đo mỗi cặp track–detection "xa" bao nhiêu (Mahalanobis còn tính theo độ bất định P của track), tầng gán (Greedy / Hungarian) mới chọn cặp nào đi với nhau dựa trên ma trận cost đó. Kalman / Bayes filter cũng khó hiểu khi chỉ đọc giải thích ngắn, vì mình không chuyên tự lái, phải xem diagram từng bước mới nắm được nhịp predict → update. Về code, chỗ dễ sai là lọc cặp `> max_cost` **sau** khi giải: với `[[.49, .51], [0, .49]]`, `max_cost = .5`, Hungarian thuần chọn (0,1)+(1,0) tổng 0.51, lọc xong mất một cặp. Phải thay ô ngoài gate bằng `INF_COST` **trước** khi gọi `linear_sum_assignment` để bài toán ưu tiên số cặp hợp lệ. Lỗi đầu tiên thực tế gặp phải không nằm trong TODO mà là `UnicodeEncodeError` khi in tiếng Việt ra console Windows (cp1258), sửa bằng `PYTHONIOENCODING=utf-8` (lượt `check` lỗi vẫn được giữ trong `runs.csv`).

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): "Tôi đoán cấu hình mặc định (σa 1, σR×1) có NIS_mean trung bình ≫ 2 (overconfident) vì nhiễu thật lớn hơn danh định và xe máy lượn làm gia tốc thật vượt 1 m/s²; khi đó gate 9.21 loại nhầm phép đo đúng → mất ID. HOTA tuning (normal, trung bình 4 seed) cao nhất ở σa 4 · σR×1 hoặc σR×2: tăng σa cho P đủ rộng để theo xe máy đổi làn. NIS giảm đơn điệu khi tăng σa hoặc σR, nhưng HOTA không chọn đúng ô NIS ≈ 2: ô NIS gần 2 nhất có Q/R quá lớn, gate rộng ra nên dễ ghép nhầm hai xe máy song song, HOTA thấp hơn đỉnh một chút."

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.4392 | 0.4438 | 2.6218 |
| chọn | σa 4 · σR×3 | 0.6200 | 0.5759 | 0.5110 |

(normal, trung bình 4 seed; IDSW eval 40.5 → 5.5.)

- **NIS của cấu hình chọn so với 2:** 0.511 (eval), thấp hơn 2 khoảng 1.49, dưới ngưỡng 0.8·2 = 1.6 → `nis_check` kết luận **underconfident** (cột `NIS_verdict`). Ngược lại cấu hình mặc định 2.62 > 1.2·2 = 2.4 → overconfident. Gate và việc ghép cặp ảnh hưởng NIS theo hai hướng: NIS chỉ tính trên cặp đã qua gate 9.21 nên đuôi lớn bị cắt (kéo NIS xuống), còn cặp ghép nhầm thì kéo NIS lên. Với R danh định, gate hẹp loại bớt các phép đo lệch xa nên 2.62 thực ra **đánh giá thấp** độ overconfident thật. HOTA chọn ô "quá thận trọng" vì sai số thật không Gauss: phần lớn residual nhỏ (nên khi S phình ×9, NIS trung bình rất nhỏ), nhưng thỉnh thoảng lệch lớn (xe máy lượn, vật bị che một phần); gate phải đủ rộng cho các lần lệch lớn đó, nếu không track bị cắt và đổi ID (IDSW tuning 41.5 ở mặc định).
- **Hai ô cùng tỉ lệ σa / σR** (tuning, normal): (σa 1 · σR×1) → (σa 2 · σR×2): HOTA 0.439 → 0.597, NIS 2.723 → 1.097, IDSW 41.5 → 4.5, nhưng RMSE_pos gần như không đổi 0.232 → 0.241. Tương tự (σa 2 · σR×1) → (σa 4 · σR×2): HOTA 0.492 → 0.604, NIS 2.623 → 0.909. Giải thích: nhân cả Q và R với k² thì (nếu P khởi tạo cũng nhân) P, S đều nhân k² nên gain `K = P Hᵀ S⁻¹` **không đổi** → ước lượng trạng thái như cũ (khớp RMSE_pos gần bằng nhau). Nhưng NIS = yᵀ S⁻¹ y chia cho k² (k = 2 → ÷4; thực tế ÷2.5–2.9 vì P khởi tạo không nhân theo và gate rộng hơn cho thêm cặp residual lớn lọt vào). HOTA đổi vì gate χ² 9.21 cố định theo **đơn vị chuẩn hoá**: bán kính gate vật lý ∝ √S tăng ×k, nên ít phép đo đúng bị loại → ít đổi ID. Tức là trong tracker, "tỉ lệ q/r" quyết định bộ lọc, còn "độ lớn tuyệt đối" quyết định gate.
- **Dự đoán đúng / sai:** Đúng: mặc định overconfident (2.72 > 2.4, nhưng không "≫ 2" như mình nghĩ — một phần vì gate cắt đuôi); NIS giảm đơn điệu theo cả σa và σR (cả 3 hàng, 4 cột); HOTA và NIS không chọn cùng ô. Sai: ô HOTA cao nhất là σa 4 · σR×3 chứ không phải σR×1/×2 — **σR quan trọng hơn σa**; và sai chiều cơ chế: ô NIS ≈ 2 là ô nhiễu **nhỏ nhất** (mặc định), không phải ô Q/R lớn. Mình đã nghĩ gate rộng gây ghép nhầm, nhưng trong kịch bản này các xe hiếm khi sát nhau (README), nên cái giá của gate hẹp (cắt phép đo đúng) lớn hơn nhiều cái giá của gate rộng.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): "Tôi đoán trên seed eval (normal, trung bình 4 seed), bậc tăng HOTA nhiều nhất là Euclid 2 m → Mahalanobis (greedy, 1 tầng): gate Euclid cố định 2 m cắt mất phép đo của xe vừa ra khỏi sau xe buýt (P đã nở rộng sau vài giây chỉ predict) nên track mới mở → IDSW tăng; Mahalanobis co giãn theo P nên giữ được. Hungarian hơn greedy rất ít (< 0.01 HOTA) vì sau gate mỗi track chỉ còn 1 ứng viên trong hầu hết khung, chỉ khác ở cặp xe máy song song. ByteTrack 2 tầng tăng nhẹ HOTA nhờ dùng phép đo điểm thấp sau xe buýt. Ở dense khoảng cách giữa các xe máy nhỏ hơn nên Hungarian vs greedy chênh nhiều hơn một chút, nhưng thứ tự các bậc không đổi."

Nhiễu dùng chung từ A: σa 4 · σR×3. Eval, trung bình 4 seed.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5399 | 0.5956 | 5.50 | 0.5073 |
| Mahalanobis · greedy · 1 tầng | 0.5448 | 0.6090 | 4.00 | 0.4888 |
| Mahalanobis · Hungarian · 1 tầng | 0.5449 | 0.6088 | 5.75 | 0.5064 |
| + ByteTrack 2 tầng (chọn) | 0.5759 | 0.6444 | 5.50 | 0.5440 |
| Euclid 2 m · Hungarian · 2 tầng | 0.5716 | 0.6348 | 3.75 | 0.5356 |

(IDF1 và IDSW là cột normal.)

- **Bậc tăng HOTA nhiều nhất:** + ByteTrack 2 tầng, +0.0310 (eval normal, 0.5449 → 0.5759) và +0.0376 (eval dense, 0.5064 → 0.5440). Cơ chế: xe phía sau xe buýt / ở xa chỉ cho vài điểm LiDAR **điểm thấp** (< 0.5). Một tầng bỏ hết chúng nên track bị "đói" phép đo, phải coast rồi bị xoá; tầng hai dùng chúng (gate chặt 5.99) để nuôi track đã có, nên MOTA tăng 0.5019 → 0.5433 (recall tăng) và IDF1 0.6088 → 0.6444. Cái giá: FP 0 → 2.0 (một số phép đo điểm thấp là bóng ma). Detection điểm thấp không được mở track mới, nên bóng ma không thành track riêng.
- **Hungarian so với greedy:** eval normal chênh **+0.0001 HOTA** (0.5448 → 0.5449), IDSW thậm chí 4.00 → 5.75. Chỉ chừng đó vì sau gate ma trận cost gần như "đường chéo": mỗi track chỉ còn 0–1 detection ứng viên trong hầu hết khung (xe giữ khoảng cách, không chồng lên nhau), nên lựa chọn tham lam trùng nghiệm tối ưu. Hai cách chỉ khác ở vài khung có hai xe máy sát nhau. Ở dense chênh lớn hơn: +0.0176 (0.4888 → 0.5064), IDSW 20.25 → 15.25, vì 16 xe máy tạo nhiều khung có ≥ 2 ứng viên/track.
- **`dense` có đổi kết luận không:** Bậc đáng giá nhất vẫn là ByteTrack. Nhưng dense đổi kết luận về Mahalanobis vs Euclid: với greedy, Euclid 2 m (0.5073) **hơn** Mahalanobis (0.4888), IDSW 11.75 vs 20.25. Lý do: với σR×3 và σa 4, track đang coast có S rất lớn nên gate Mahalanobis (tính theo σ) rộng hơn 2 m nhiều, cho track "cướp" detection của xe máy bên cạnh; gate Euclid cố định 2 m thì không. Khi R đã chỉnh (to), lợi thế của Mahalanobis gần như biến mất: Euclid · Hungarian · 2 tầng 0.5716 vs Mahalanobis 0.5759 (normal), 0.5356 vs 0.5440 (dense).
- **Đối chiếu dự đoán:** sai bậc lớn nhất (đoán Euclid → Mahalanobis, thực tế chỉ +0.0049 ở normal và −0.0185 ở dense); đúng "Hungarian hơn greedy < 0.01 HOTA" ở normal và "dense chênh nhiều hơn"; sai "thứ tự bậc không đổi" ở dense.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): "Tôi đoán HOTA tuning (normal, trung bình 4 seed) cao nhất ở n_init 3 · max_age 40. Cơ chế: xe buýt dừng 7 s che xe phía sau nhiều giây, max_age 10 (1 s) xoá track quá sớm nên xe hiện lại bị mở ID mới (IDSW, IDF1 giảm); max_age 40 (4 s) giữ track qua phần lớn quãng che và P nở rộng cho gate Mahalanobis bắt lại. max_age 3 tệ nhất về IDSW. n_init 1 làm FP tăng rõ vì bóng ma và biển báo được xác nhận ngay; n_init 5 giảm FP nhưng mất vài khung đầu mỗi vật nên DetA/MOTA giảm nhẹ."

- **Cấu hình chọn:** n_init 1 · max_age 10 (HOTA tuning 0.6387, cao nhất trong 9 ô). Eval normal so với mặc định n_init 3 · max_age 10: HOTA 0.5759 → 0.5951, MOTA 0.5433 → 0.5689, IDF1 0.6444 → 0.6662, nhưng **FP 2.0 → 20.75** và IDSW 5.5 → 6.5.
- **Đánh đổi:** n_init nhỏ thì track được xuất ngay từ phép đo đầu → recall/DetA tăng (nhiều vật chỉ thấy ngắn ở rìa vùng 50 m hoặc vừa ra khỏi chỗ che), đổi lại bóng ma và biển báo thành FP. max_age dài thì **tệ hơn** ở đây: n_init 3 · max_age 40 có HOTA tuning 0.599 (< 0.620), IDSW 9.5 vs 2.25, FP 21.0 vs 4.25. Track coast 4 s với σa 4 có P khổng lồ, gate Mahalanobis rộng ra nhiều mét nên track cũ "chộp" detection của vật khác → đổi ID và FP. Hơn nữa xe buýt dừng 7 s = 70 bước > 40, nên max_age 40 cũng không cứu được ca che dài nhất. max_age 3 thì quá ngắn: các quãng mất 2–10 bước giết track (n_init 1 · max_age 3: IDSW 12.25).
- **Đối chiếu dự đoán:** sai cấu hình tốt nhất (đoán n_init 3 · max_age 40). Đúng về n_init 1 làm FP tăng (21.75 vs 4.25 tuning) và n_init 5 giảm FP (0.5) nhưng giảm MOTA (0.531). Sai lầm cốt lõi: mình nghĩ P nở rộng là **lợi** (bắt lại được), thực tế nó là **hại** vì bắt nhầm vật khác.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (cấu hình chọn ở C, tuning, normal; `results/diagnose_tuning.csv`):

| seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 592168 | 5 | 1 | 2 | 2 | 4 | 1 | 3 | 1 |
| 605462 | 5 | 2 | 1 | 2 | 5 | 0 | 0 | 0 |
| 713455 | 5 | 3 | 2 | 0 | 5 | 0 | 0 | 0 |
| 447608 | 15 | 9 | 3 | 3 | 13 | 2 | 0 | 2 |
| **tổng** | **30** | **15** | **8** | **7** | **27** | **3** | **3** | **3** |

- **Loại nhiều nhất:** `swap_0gap` (15/30), gần như toàn xe máy (27/30 là `bike`). Trong `diagnose_tuning_events.csv` chúng xuất hiện thành chuỗi "lật qua lật lại" mỗi bước: seed 713455, actor 11, 13.2–14.2 s, ID 4 → 12 → 4 → 12 → 4; seed 447608, actor 11 và 12, 12.8–13.1 s, ba ID 9 / 11 / 16 xoay vòng giữa hai xe máy. Đó là hai xe máy đi gần nhau: với σR×3 cả hai detection đều nằm trong gate của cả hai track, cost gần bằng nhau nên lời giải gán đổi qua lại theo nhiễu. Cờ ngữ cảnh đi kèm ít: chỉ 3 sự kiện `pair_bikes` và 3 `after_occlusion` — đa số swap không thuộc cặp song song được định nghĩa sẵn, mà là xe máy lượn tới gần nhau.
- **Ví dụ cụ thể:** seed 592168 (tuning, `--index 0`), t = 12.4 s, actor 7 (ô tô), ID **10 → 11**, `gap_steps` = 21, `after_occlusion` = True. Xe bị che (theo cờ: ≥ 50 % bị che, nhiều khả năng sau xe buýt hoặc xe tải) 21 bước = 2.1 s > max_age 10 bước, nên track 10 đã bị xoá khi xe hiện lại và một track mới (11) được mở. Trình xem: `python run_lab.py view --mssv 2A202603785 --index 0` → `src/av/results/view_tuning0_normal.html` (không commit), tua tới 12.4 s.
- **Tracker cần thêm thông tin gì:** (1) Với swap xe máy: thông tin phân biệt hai vật ngoài vị trí — kích thước/hình dạng cụm điểm LiDAR, hướng di chuyển (heading), hoặc vận tốc đo trực tiếp (radar Doppler); cost chỉ dùng vị trí tâm không phân biệt nổi khi hai xe cách nhau ≈ độ bất định. (2) Với xe sau xe buýt: biết **vùng bị che** (bóng của xe buýt trong tầm nhìn LiDAR) để không xoá track khi vị trí dự đoán nằm trong vùng đó (max_age theo ngữ cảnh che thay vì cố định), cộng một đặc trưng nhận dạng lại (re-ID theo kích thước/loại vật) khi xe xuất hiện trở lại.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép `predictions.D.text`): "Giả thuyết: bật oru=True (OC-SORT re-update) trên cấu hình chọn ở C (n_init 1, max_age 10) gần như không đổi HOTA (|ΔHOTA| < 0.01, tuning và eval, normal và dense, trung bình 4 seed). Cơ chế: ORU chỉ chạy khi track được ghép lại sau gap ≤ max_age = 10 bước; theo diagnose, phần lớn đổi ID có gap 1–3 bước, quãng đó predict CV với σa 4 trôi rất ít nên đường thẳng ảo z_last→z_new gần trùng quỹ đạo coast. Các quãng che dài (xe sau xe buýt, 21–58 bước) đã vượt max_age nên track bị xoá trước khi ORU kịp sửa. Có thể IDSW giảm nhẹ ở dense nhờ vận tốc sau che sát thực tế hơn."
- **Các lần thử trên tuning:** một nhãn duy nhất `oru` (chỉ đổi `oru: true`). HOTA tuning normal 0.6387 → 0.6446, dense 0.5632 → 0.5649 (đều tăng nhẹ, IDSW 4.75 → 4.5 và 16.5 → 14.0), nên chốt `--final --label oru` (eval chạy đúng một lần).
- **Thay đổi** (`src/av/configs/oru.json`): `{"oru": true}`, trên nền cấu hình chọn ở C (σa 4, σR×3, Hungarian, ByteTrack, n_init 1, max_age 10).

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.6387 | 0.5632 | 0.5951 | 0.5546 | 6.50 |
| của bạn (`oru`) | 0.6446 | 0.5649 | 0.5939 | 0.5637 | 7.00 |

- **Kết luận và cơ chế:** Giả thuyết **đúng**: |ΔHOTA| < 0.01 ở cả 4 ô (+0.0059, +0.0017, −0.0012, +0.0091). Mức thay đổi nằm trong biến thiên giữa các seed — ví dụ ở eval dense, seed 550909 tăng 0.4836 → 0.5092 nhưng IDSW cũng tăng 62 → 68 (`results/D.csv`), các seed khác gần như không đổi — nên không kết luận ORU giúp hay hại. Phần đoán "IDSW giảm ở dense" chỉ đúng trên tuning (16.5 → 14.0), sai trên eval (24.0 → 25.0). Cơ chế, đối chiếu `diagnose`: quãng mất dấu mà ORU có thể sửa là 2–10 bước (8/30 lần đổi ID); trong ≤ 1 s, CV predict trôi rất ít nên quỹ đạo ảo gần như trùng; còn 7 lần `gap_11plus` (21, 25, 28, 47, 58, 157 bước...) dài hơn max_age, track đã bị xoá nên ORU không bao giờ chạy; và loại lỗi lớn nhất (`swap_0gap`, 15/30) là lỗi gán, không phải lỗi trôi trạng thái.

## 7. Metric

Thí nghiệm C, tuning normal: so n_init 1 · max_age 40 với n_init 1 · max_age 10 (cấu hình chọn). **MOTA nói max_age 40 tốt hơn** (0.608 vs 0.592, cao nhất cả lưới C), nhưng **HOTA nói tệ hơn** (0.624 vs 0.639) và IDF1 cũng thấp hơn (0.700 vs 0.704), AssA giảm mạnh 0.714 → 0.661, IDSW 4.75 → 13.5, FP 21.75 → 41.0. Vì sao: MOTA = 1 − (FN + FP + IDSW)/GT bị chi phối bởi FN (hàng nghìn khung) — giữ track lâu hơn giảm FN nhiều hơn mức FP và IDSW tăng, và mỗi lần đổi ID chỉ bị phạt **1** lần ở khung xảy ra. IDF1 và AssA của HOTA thì chấm **cả quãng** một ID bám đúng vật: track coast 4 s chộp nhầm xe máy bên cạnh làm sai danh tính trong nhiều khung liên tiếp, nên association sụp dù detection trông tốt hơn. Tương tự ở B (eval normal): Euclid · Hungarian · 2 tầng có MOTA cao nhất (0.5503 > 0.5433) nhưng HOTA (0.5716 < 0.5759) và IDF1 (0.6348 < 0.6444) thấp hơn cấu hình chọn.

## 8. Bonus · ORU (oru_reupdate)

- `oru_reupdate` qua 2 test (`test_bonus_oru_follows_virtual_trajectory`, `test_bonus_oru_fixed_values`). Cài đặt: từ `(x_last, P_last)` chạy lại `gap` bước, mỗi bước `kf_predict` rồi `kf_update` với phép đo ảo `z_i = z_last + (z_new − z_last)·i/gap`, cùng `R`.
- Bật `oru=True` trong D, đo trên tuning và eval (bảng mục 6): ΔHOTA +0.0059 / +0.0017 (tuning normal / dense), −0.0012 / +0.0091 (eval normal / dense); IDSW eval normal 6.5 → 7.0, dense 24.0 → 25.0.
- **Vì sao gần như không giúp ở kịch bản này:** độ dài quãng bị che thực tế lớn hơn nhiều so với cửa sổ ORU. Xe buýt dừng 7 s = **70 bước** ở 10 Hz; các sự kiện `after_occlusion` trong `diagnose_tuning_events.csv` có gap **21, 58, 12** bước; các gap dài khác 25, 28, 47, 157 bước. Với max_age 10, track chỉ sống qua quãng ≤ 10 bước, nên ORU chỉ được gọi ở quãng ngắn — nơi coast vốn đã chính xác. OC-SORT mạnh ở MOT17/DanceTrack vì quãng che ở đó vừa đủ dài để vận tốc trôi mà track vẫn còn sống; muốn ORU có tác dụng ở đây phải đi kèm max_age đủ dài, nhưng C đã cho thấy max_age dài làm track chộp nhầm vật khác.
