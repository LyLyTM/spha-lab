# spha-lab — Prototype cầu và nhận biết nút khó trong phân cụm đồ thị

Mô phỏng và kiểm chứng cơ chế của bài báo **“Spherical Prototype-Guided
Graph Clustering with Hard-Node Awareness”** (Jimei Li và cộng sự,
arXiv:2612.28242, nộp 17/12/2026).

## Bài toán và cơ chế của bài báo

Phân cụm đồ thị thuộc tính không giám sát có hai loại nút khó khác nhau:
**mơ hồ biên** (nút gần đều hai cụm trong một view) và **bất ổn giữa hai
view** (phân phối gán mềm thay đổi giữa view sạch và view nhiễu). SPHA đặt
prototype cụm trên siêu cầu đơn vị làm hệ quy chiếu chung và đo:

- margin góc `b_i = θ_(2) − θ_(1)` (hiệu khoảng cách góc tới prototype gần
  thứ hai và gần nhất); tập biên `B = {i : b_i < δ}`;
- tập attention `H` = `|B|` nút có `min(margin view 1, margin view 2)` nhỏ
  nhất, tinh chỉnh bằng attention một lớp trên ngữ cảnh `[nút khó;
  prototype]`, trọng số theo độ khó `η = 1 − max q` (β = 0,6, γ = 0,5);
- tập xung đột tin cậy cao `F` (hai view dự đoán khác nhau, cả hai đều tự
  tin ≥ c); nút trong `B ∪ F` nhận nhiễu thuộc tính yếu hơn
  (`σ_h < σ_s`) ở epoch sau;
- bất ổn `D_i` = phân kỳ Jensen–Shannon chuẩn hoá giữa hai phân phối gán
  mềm; tập nhạy `S = {i : D_i ≥ 0,02}`;
- quan hệ đồng cụm mềm `W_ij = 1[p_i,p_j ≥ 0,7] · Σ_k Q_ik Q_jk`, hạ trọng
  số ×ρ = 0,75 nếu một đầu thuộc `S`, đưa vào tử số của loss tương phản
  với hệ số `λ_pos`; prototype cập nhật EMA mỗi 10 epoch.

Bài báo báo cáo tốt nhất 14/24 so sánh dataset–metric trên 6 dataset
(Cora ACC 78,42%, ARI 57,79%; Coauthor-CS ACC 76,72%), ablation bỏ quan hệ
phụ làm ARI tụt 14,44–22,54 điểm, và cảnh báo δ tăng 0,07 → 0,09 trên EAT
làm ACC sụp 56,64% → 26,07%.

## Cài đặt trong repo

- `spha_lab/core.py` — dữ liệu SBM thuộc tính có **nút khó trồng sẵn biết
  trước**: nút biên là hỗn hợp gần đều của prototype thật và prototype đối
  thủ, nút bất ổn chịu nhiễu view gấp 4 lần. Cài đúng các công thức trên
  (margin góc, `B/H/F/S`, attention, `W/W̃`, loss tương phản kèm gradient
  chính xác kiểm chứng bằng sai phân hữu hạn, EMA prototype), baseline
  spherical/Euclidean k-means, prototype oracle, và các biến thể ablation
  (tắt từng cơ chế, attention chỉ-prototype/chỉ-nút-khó, chọn `H` theo
  margin hợp nhất/ngẫu nhiên/oracle, `S` theo nhãn bất đồng thay JS).
- `tests/test_core.py` — 19 test `unittest`.
- `benchmarks/bench_spha.py` — benchmark 15 bảng (~5 phút).

Khác biệt có chủ đích so với bài báo: encoder GCN sâu được thay bằng ma
trận embedding học trực tiếp bằng gradient của chính loss tương phản
(straight-through qua attention), và attention dùng phép chiếu đồng nhất
thay vì tham số huấn luyện. Vì vậy repo kiểm chứng **cơ chế** (chọn nút,
đo độ khó, trọng số quan hệ) đối chiếu ground truth, không tái lập số liệu
dataset thật của bài báo.

Chạy:

```bash
python3 -m unittest discover -s tests
python3 benchmarks/bench_spha.py
```

## Phát hiện chính (regime mặc định: n=240, K=4, d=16, prototype tương quan, 18% nút biên, 15% nút bất ổn, lọc Laplacian t=2, 120 epoch)

1. **JS nhận diện nút bất ổn rất tốt; margin gần như không nhận diện được
   nút biên trồng sẵn.** AUC của `D_i` đối với nút bất ổn thật là
   0,91–0,94 ngay epoch 0 và 0,92–0,98 cuối huấn luyện (F1 của `S`
   0,55–0,74). Ngược lại AUC của margin đối với nút biên chỉ 0,48–0,56 —
   lọc Laplacian theo hàng xóm cùng cụm và EMA prototype đã “rửa” hỗn hợp
   thuộc tính trồng sẵn. Nhưng margin dự đoán **lỗi phân cụm** tốt
   (AUC 0,75–0,98): tập `B` chọn đúng nút dễ sai, chỉ là không đúng định
   nghĩa “biên” gốc.
2. **Attention với phép chiếu đồng nhất là cơ chế gây hại nhất**:
   ARI 0,581 so với 0,657 khi tắt attention (−0,076). Ngữ cảnh chỉ
   prototype đỡ hơn (0,613), chỉ nút khó tệ như bản gốc (0,579). Hệ quả
   ngược đời: chọn `H` **ngẫu nhiên** (0,642) thắng chọn theo margin
   (0,581), và chọn oracle đúng nút biên (0,623, F1 = 0,886) vẫn thua
   ngẫu nhiên — tinh chỉnh càng trúng nút khó thật càng đầu độc chúng khi
   attention chưa được huấn luyện. Đóng góp dương của attention trong bài
   báo vì vậy phụ thuộc hoàn toàn vào tham số học được, không nằm ở cấu
   trúc chọn nút.
3. **Quan hệ phụ giúp thật nhưng bão hoà sớm**: `λ_pos = 0` cho ARI 0,615,
   `λ_pos ≥ 0,25` cho 0,629–0,631 (4 seed); ablation 5 seed: bỏ aux
   0,581 → 0,568. Nhóm nhiễu động giúp +0,005. Hạ trọng số JS gần như
   không đổi ARI (0,631–0,634 với mọi ρ kể cả ρ = 0) dù độ chính xác quan
   hệ phụ tăng 0,765 → 0,773 — `S` đúng người nhưng trọng số của chúng
   không phải nút thắt. Phản hồi xung đột `F` gần như rỗng (|F|/n ≈ 0,4%,
   quét c = 0,38–0,85 không đổi kết quả): với `T_p = 0,1`, hai view hiếm
   khi cùng tự tin cao mà bất đồng.
4. **δ nhỏ thắng δ của bài báo trong regime này, và cơ chế sụp đổ giống
   EAT**: δ = 0,01 (|B|/n = 2,3%) cho ARI 0,685; δ = 0,06 cho 0,631;
   δ = 0,20 (|B|/n = 53%) sụp còn 0,548. Vì δ đồng thời quyết định nhóm
   nhiễu yếu và ngân sách attention `|H| = |B|`, mở rộng tập biên là mở
   rộng cả can thiệp — đúng hướng sụp đổ bài báo quan sát trên EAT.
5. **Nhiệt độ gán mềm `T_p` tương tác mạnh với ngưỡng tin cậy ξ**:
   `T_p = 0,02` cho ARI 0,687 so với 0,631 ở `T_p = 0,10`; `T_p = 0,4`
   làm mọi `max q < ξ = 0,7` nên quan hệ phụ biến mất hoàn toàn
   (aux-mass = 0, |S| = 0) dù AUC-JS vẫn 0,937 — tín hiệu bất ổn còn đó
   nhưng bị ngưỡng lọc nuốt. Ngược lại ξ = 0,5 hạ độ chính xác quan hệ
   0,769 → 0,630 nhưng ARI tăng nhẹ 0,637 nhờ khối lượng quan hệ lớn hơn;
   ξ = 0,9 chính xác 0,879 nhưng ARI tụt 0,611.
6. **Nhiễu view tự nó là chi phí, nhóm nhiễu động chỉ bù một phần**:
   không nhiễu view 2 cho ARI 0,657; nhiễu đồng đều 0,624; nhóm động
   0,03/0,05 cho 0,631; `σ_h = 0,01` cho 0,639. Prototype đóng băng
   (m = 1) cho 0,667, tốt hơn EMA m = 0,9 (0,631) trong mô phỏng này —
   prototype trôi theo embedding đang học làm margin mất ý nghĩa dần
   (AUC biên 0,56 → 0,54).
7. **Lọc đồ thị là điều kiện tiên quyết và cũng là giới hạn**: thuộc tính
   thô ARI 0,039; lọc t = 2 nâng spherical k-means lên 0,709, t = 4 lên
   0,795 nhưng SPHA-toy tụt còn 0,552 (làm mịn quá mức + động lực học).
   Mất homophily (p_in = p_out hoặc heterophily) làm mọi phương pháp sụp
   về ARI ≈ 0. K = 6 chỉ còn 0,239; n = 480 đạt 0,919 so với n = 120 là
   0,436 (p cố định nên bậc trung bình tăng theo n).
8. **Chi phí bậc hai đúng như bài báo thừa nhận**: ops/epoch mô hình
   `O(NKd + M(M+K)d + N²d + N²K)` tăng 1,19M → 18,83M khi n = 240 → 960,
   thời gian đo 4,9 → 126,3 ms/epoch.

## Giới hạn

Dữ liệu tổng hợp, encoder đồ chơi, attention không huấn luyện: các kết
luận âm về attention/EMA là về cơ chế khi tách khỏi huấn luyện sâu, không
phủ định số liệu dataset thật của bài báo. Hướng tiếp theo: attention có
tham số học bằng gradient đầy đủ, margin tính trước lọc Laplacian, ngân
sách `|H|` tách khỏi δ, và `S` hạ trọng số theo độ lớn `D_i` liên tục thay
vì ngưỡng nhị phân.

## English summary

Toy simulation of SPHA (arXiv:2612.28242) on attributed SBM data with
planted boundary (prototype-mixture) and unstable (view-noise) hard nodes.
The JS-divergence sensitive set detects unstable nodes well (AUC
0.91–0.98), while the angular margin barely detects planted boundary
nodes (AUC 0.48–0.56, washed out by Laplacian filtering) yet predicts
clustering errors (AUC 0.75–0.98). Identity-projection attention hurts
(ARI 0.581 vs 0.657 without; random hard-node selection beats
margin-based selection), auxiliary soft relations help and saturate by
λ_pos ≥ 0.25, JS downweighting and conflict feedback are near-inert
(|F|/n ≈ 0.4%), small δ wins, and T_p interacts strongly with the
confidence threshold ξ. 19 unit tests, 15-table benchmark.
