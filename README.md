# weight-sampling-lab

Mô phỏng cơ chế lấy mẫu trong không gian trọng số, cảm hứng từ
*Sampling a Language Model by Perturbing Its Weights*
([arXiv:2612.27227](https://arxiv.org/abs/2612.27227), nộp 16/12/2026).
Bài báo cộng nhiễu Gaussian đẳng hướng vào trọng số model rồi luôn lấy
top-1; tần suất mỗi token thắng (phân phối top-1) khớp phân phối token ở
một temperature nào đó, nhiễu lớn hơn khớp temperature cao hơn, và chỉ
nhiễu các lớp normalization (<0,01% tham số) thu hồi phần lớn biến thiên.

Đây là mô hình đồ chơi (numpy, không model thật), không tái lập số liệu
benchmark của bài báo. Điểm mấu chốt: với một đầu tuyến tính
`z = W h + b`, nhiễu đẳng hướng trên `W` cho nhiễu logit
`dz = dW h` có các thành phần độc lập `N(0, σ²‖h‖²)`. Tức weight-space
sampling ở đầu tuyến tính là một **cuộc đua Gaussian**
`argmax_i (z_i + s·g_i)`, còn softmax temperature `T` là **cuộc đua
Gumbel** `argmax_i (z_i + T·u_i)`. Toàn bộ câu hỏi một-token rút gọn
thành hình dạng nhiễu Gaussian so Gumbel — và tính được chính xác.
Nhiễu chỉ norm-scale `γ` (d tham số) cho nhiễu logit tương quan
`dz = W(dγ⊙h)`, covariance `σ² W diag(h²) Wᵀ`. Nhiễu chỉ bias thì lại
độc lập như nhiễu toàn bộ `W`. Mặc định: V=64 token, d=32, 24 context,
độ lệch chuẩn logit 1,5, 20.000 model nhiễu cho mỗi ước lượng;
`T_match` cực tiểu hoá KL trung bình `KL(top1 ‖ softmax(z/T))`.

## Phát hiện chính

- **Khớp temperature là thật nhưng không phải một hằng số tỉ lệ.**
  `T_match` tăng đơn điệu theo `s` (0,075 ở s=0,1 → 1,760 ở s=4,0)
  nhưng tỉ số `T/s` trôi từ 0,745 xuống 0,440: sigma gấp đôi không cho
  temperature gấp đôi, nhất là ở vùng nhiễu lớn. KL ở điểm khớp nhỏ
  (0,0015–0,023) nhưng TV không nhỏ tương ứng (tới 0,071 ở s=1) —
  "khớp" theo KL che mất lệch hình dạng hệ thống bên dưới.
- **Gaussian race lấy khối lượng từ cả đỉnh lẫn đuôi xa, dồn vào hạng
  giữa.** Ở s=1, T khớp 0,546: hạng 1 được 0,357 so với 0,397 của
  softmax, hạng 2–5 được 0,424 so với 0,373, hạng 21–64 chỉ 0,016 so
  với 0,037. Cặp hai token giải thích: kẻ thua cách gap 1 thắng với xác
  suất 0,240 (Gaussian) so 0,140 (softmax T=0,55), gap 3 là 0,017 so
  0,004, nhưng gap 6 thì Gaussian thua ngược (0,00001 so 0,00002) vì
  đuôi Gaussian mỏng hơn đuôi Gumbel. Hệ quả thực tế: weight sampling
  khám phá các ứng viên hạng trung mạnh hơn temperature tương đương,
  và gần như không bao giờ chạm token rất xa — khác hẳn trực giác
  "temperature cao thì đuôi dài".
- **Vocab càng lớn, khớp càng tệ và temperature khớp càng thấp.**
  s=1 cố định: V=8 cho T=0,662/KL=0,007, V=2048 cho T=0,435/KL=0,064.
  Max của nhiều biến Gaussian tăng như √(2 ln V) còn của Gumbel như
  ln V, nên cùng một sigma "nóng" ít hơn trên vocab lớn; hiệu chuẩn
  sigma trên vocab nhỏ rồi mang sang vocab lớn sẽ nguội hơn dự kiến.
  Thang logit cũng dịch điểm khớp: logit std 0,5→4,0 đưa T_match
  0,449→0,665 ở cùng s=1.
- **Nhiễu norm-layer thu hồi entropy nhưng không thu hồi hình dạng —
  trong mô hình một lớp này.** Ở entropy ~2,0 khớp nhau: nhiễu toàn bộ
  W (2048 tham số) KL tới softmax khớp nhất 0,021; chỉ norm-scale
  (32 tham số) KL 0,498 — gấp ~24 lần, p_top 0,414 so 0,322, khối
  lượng cùng cụm với token greedy 0,591 so 0,791. Nguyên nhân đo được:
  nhiễu logit tương quan mạnh trong cụm token (corr ~0,91 cùng cụm so
  ~0,04 khác cụm) cộng phương sai từng token không đều. Đây là cảnh
  báo về cách đọc khẳng định của bài báo: "thu hồi phần lớn biến
  thiên" (entropy/đa dạng) không đồng nghĩa phân phối giống temperature
  — và trong model thật nhiễu norm đi qua nhiều lớp phi tuyến, nên con
  số 0,498 là của đồ chơi một lớp, không phải dự đoán cho LLM.
- **Nhiễu tương đối theo |W| tạo thiên lệch tìm phương sai rất mạnh.**
  Khi mọi logit bằng 0 (không token nào đáng thắng hơn), nhiễu tỉ lệ
  với |W| cho tứ phân vị row-norm cao nhất 0,419 khối lượng thắng ngay
  cả khi row-norm không hề được trồng thêm độ lệch (spread=0, chỉ dao
  động χ của d=32), và 0,852/0,952 ở spread 0,5/1,0 so mức đều 0,25.
  Bất kỳ sơ đồ nhiễu nào mà phương sai logit phụ thuộc token — tương
  đối, norm-layer, lượng tử hoá — đều âm thầm ưu ái token phương sai
  cao, độc lập với logit của chúng.
- **‖h‖ không đều biến một sigma thành một dải temperature.** Vì
  s = σ‖h‖, context có ‖h‖ lớn tự động "nóng" hơn. Độ lệch lognormal
  của ‖h‖ spread 0,6: T khớp từng context trải p10–p90 là 0,171–0,824
  trong khi một T chung duy nhất vẫn báo 0,462, và KL chung tăng từ
  0,023 (spread 0) lên 0,252. Temperature sampling không có hiệu ứng
  này; weight sampling có, trừ khi chuẩn hoá theo ‖h‖ từng context.
- **Khác biệt thật nằm ở phân phối chung của chuỗi, không ở biên từng
  bước.** Giữ một model nhiễu cho cả chuỗi 16 bước (tương quan nhiễu
  logit giữa các bước ρ như cos của hidden state): biên P(A) không đổi
  (~0,487 mọi ρ) nhưng xác suất toàn A hoặc toàn B đi 0,000 (ρ=0/vẽ
  lại/token) → 0,134 (ρ=0,7) → 0,413 (ρ=0,95), corr lựa chọn hai bước
  kề 0,44 ở ρ=0,7. Weight sampling là lấy mẫu một *model nhất quán*,
  token sampling là lấy mẫu từng token độc lập — hai thứ trùng biên,
  khác hẳn tính nhất quán phong cách/kế hoạch. Lưu ý biên cũng không
  trùng tuyệt đối: ở T khớp theo KL, token sampling cho P(A)=0,529 so
  0,481 của weight, đúng lệch hình dạng ở mục hai.
- **Nhưng dùng một model nhiễu cho cả k mẫu self-consistency thì hại.**
  Nếu chất lượng model nhiễu dao động giữa các lần vẽ (τ trên thang
  logit), majority vote k=15 của một model cố định thua vẽ lại model
  mỗi mẫu: τ=1,0 cho 0,686 so 0,740, τ=1,5 cho 0,651 so 0,732;
  pass@15 cũng thua 0,966 so 0,999 ở τ=1,5. τ=0 thì không chênh.
  Tức cách dùng đúng là vẽ model mới cho mỗi *chuỗi* (giữ nhất quán
  trong chuỗi, độc lập giữa các chuỗi), không phải một model cho mọi
  mẫu — ranh giới này bài báo không nhấn mạnh.
- **Hiệu chuẩn sigma bền với lệch thang logit hơn dự kiến, nhưng ước
  lượng phân phối top-1 thì đắt.** Sigma khớp T≈0,7 ở logit std 1,5
  khi thang logit lệch ×0,5–×4 chỉ đưa T_match 0,601–0,883 và KL tới
  softmax T=0,7 giữ ≤0,031. Ngược lại, ước lượng chính phân phối top-1
  từ M model nhiễu hội tụ chậm: TV lỗi 0,305 ở M=16, 0,087 ở M=256,
  0,022 ở M=4096; M=64 vẫn bỏ sót 6,9% khối lượng thật. Ai muốn *đo*
  phân phối top-1 (thay vì chỉ lấy mẫu từ nó) phải trả giá này.

## Chạy thử

```bash
python3 -m unittest discover -s tests -v   # 22 test
python3 benchmarks/bench_weight_sampling.py  # 11 bảng, ~64 giây
```

## Cấu trúc

- `weight_sampling_lab/core.py` — softmax/KL/entropy, phân phối top-1
  cho nhiễu độc lập/tương quan (factor)/phương sai từng token, khớp
  temperature, head tuyến tính có cụm token và row-norm lệch, factor
  norm-layer, thang nhiễu tương đối, chuỗi cố định/vẽ lại/token,
  majority vote.
- `tests/test_core.py` — 22 test: cặp hai token khớp công thức Φ,
  σ→0 về greedy, σ lớn về đều, T_match đơn điệu theo σ, covariance
  norm-layer, tương quan cùng cụm, thiên lệch tìm phương sai, nhất
  quán chuỗi, majority vote.
- `benchmarks/bench_weight_sampling.py` — 11 bảng số liệu ở trên.

## Giới hạn

Đầu tuyến tính một lớp: trong model thật nhiễu trọng số đi qua nhiều
lớp phi tuyến, nhiễu logit không còn Gaussian độc lập và ρ giữa các
bước do động học hidden state quyết định chứ không đặt tay. Context ở
đây cố định theo bước (không có phản hồi token đã sinh lên logits).
Số liệu là của mô hình đồ chơi này, dùng để hiểu cơ chế và đặt câu hỏi
kiểm chứng, không phải ước lượng cho LLM thật.

## English summary

Toy simulation of weight-space sampling (arXiv:2612.27227). On a linear
head, isotropic weight noise is exactly a Gaussian race
`argmax(z + s·g)`, while softmax temperature is a Gumbel race. Findings:
the matched temperature grows sublinearly in the noise scale (T/s drifts
0.745→0.440); at the KL-matched temperature the Gaussian race moves mass
from both the top token and the far tail into mid-ranked tokens; larger
vocabularies match worse and colder; norm-layer-only perturbation
recovers entropy but not distribution shape in this one-layer toy
(KL 0.498 vs 0.021); relative-to-|W| noise strongly favours
high-variance tokens; uneven ‖h‖ turns one sigma into a spread of
effective temperatures; the real difference from token sampling is
joint sequence coherence at identical marginals; reusing one perturbed
model for all k self-consistency samples hurts majority vote and pass@k
when model quality varies across draws; sigma calibration is robust to
logit-scale shift, but estimating the top-1 distribution itself needs
thousands of perturbed models.
