# Cooperative Spectrum Sensing Using Energy Detection and Deep Learning

*Cảm nhận phổ hợp tác bằng phát hiện năng lượng và học sâu*

> **Lịch sử bản nộp.** Bản nộp nhập mã nền từ đồ án trước và trình bày phần mở rộng cooperative sensing thành sáu commit theo chức năng. Các commit được sắp xếp lại sau khi phần mở rộng đã hoàn thành để tiện đối chiếu.

**Sinh viên:** Hồ Văn Hoàng (2311040)

Đồ án mô phỏng nhiều thiết bị cùng kiểm tra một kênh tần số. Mỗi thiết bị dùng Energy Detection (ED) hoặc SmallConNet để phân biệt kênh trống (`H0`) với kênh có tín hiệu (`H1`). Điểm số hoặc quyết định cục bộ được gửi về trung tâm hợp nhất. Các thí nghiệm đo lợi ích khi tăng số thiết bị, tác động của lỗi báo cáo và chi phí xử lý.

## Code tham khảo ban đầu

Đồ án phát triển từ [repo cảm nhận phổ một máy thu](https://github.com/hoangg2323/Deep-Learning-based-Spectrum-Sensing) tại [commit 00b00f9](https://github.com/hoangg2323/Deep-Learning-based-Spectrum-Sensing/commit/00b00f9). Phần phát hiện bằng học sâu tham khảo bài [Spectrum Sensing for Cognitive Radio Based on Feature Extraction and Deep Learning](https://doi.org/10.1088/1742-6596/2261/1/012016).

## Các phần kế thừa, sửa và bổ sung

| Hạng mục | Thay đổi | Mã nguồn |
|---|---|---|
| Detector cục bộ | Kế thừa phép đo năng lượng và kiến trúc SmallConNet. Huấn luyện lại SmallConNet trên đặc trưng do pipeline Python sinh ra. | [SmallConNet](Python/models/small_connet.py), [huấn luyện và đánh giá](Python/cooperative_experiment.py) |
| Dữ liệu nhiều máy thu | Thêm bộ sinh QPSK/8PSK. Trong mỗi trial H1, các máy thu quan sát cùng tín hiệu phát qua kênh và nhiễu được sinh độc lập. Các cấu hình K dùng chung trial. | [cooperative_data.py](Python/cooperative_data.py) |
| Fusion và ngưỡng | Thêm OR, AND, Majority và trung bình điểm số. Chọn ngưỡng bằng tập H0 calibration rồi đo Pd và global Pfa trên tập test riêng. | [cooperative_experiment.py](Python/cooperative_experiment.py) |
| Lỗi báo cáo và chi phí | Mô phỏng lật bit cho hard fusion. Đo kết quả khi giữ ngưỡng và khi hiệu chỉnh ngưỡng theo mức lỗi. Đo thời gian trích đặc trưng, suy luận và hợp nhất. | [cooperative_experiment.py](Python/cooperative_experiment.py) |
| Độ ổn định và tái tạo | Huấn luyện qua nhiều seed với cách chia tập cố định, xuất bảng số liệu và vẽ hình. | [cooperative_multiseed.py](Python/cooperative_multiseed.py), [plot_cooperative.py](Python/plot_cooperative.py) |

Pipeline mới dùng cấu hình K = 1 làm mốc so sánh với K > 1 trên cùng dữ liệu và cùng quy ước SNR. Các thí nghiệm một máy thu của đồ án trước nằm trong [MATLAB](MATLAB) và được điều phối bằng [run_all_experiments.py](Python/run_all_experiments.py).

## Cài đặt và chạy

Phần cooperative chạy hoàn toàn bằng Python trên CPU. Cần Python 3.10 trở lên. Các lệnh dưới đây dùng PowerShell trên Windows. Nếu mở bằng VS Code, chọn **File → Open Folder**, mở thư mục dự án rồi chọn **Terminal → New Terminal**.

### 1. Tải mã nguồn

Nếu nhận repo qua nút **Code → Download ZIP**, giải nén và mở thư mục chứa đồng thời `README.md`, `Python/` và `MATLAB/`. Nếu dùng Git, lấy URL từ nút **Code** của repo được gửi để nộp. Ví dụ với repo cooperative hiện có:

```powershell
git clone https://github.com/hoangg2323/Cooperative-Spectrum-Sensing.git
cd .\Cooperative-Spectrum-Sensing
```

Khi dùng repo có tên khác, thay URL và tên thư mục ở hai lệnh trên. Chạy `Test-Path .\Python\run_cooperative_experiments.py` để kiểm tra bạn đang ở đúng thư mục. Lệnh cần trả về `True`.

### 2. Tạo môi trường Python

Gọi trực tiếp Python trong `.venv` để các lệnh cùng dùng một môi trường. Cách này cũng dùng được khi PowerShell chặn script kích hoạt môi trường.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch numpy scipy matplotlib
.\.venv\Scripts\python.exe -c "import torch, numpy, scipy, matplotlib; print('Dependencies OK')"
```

Nếu máy dùng lệnh `py` để mở Python trên Windows, thay hai lệnh đầu bằng `py -3 --version` và `py -3 -m venv .venv`. Các lệnh gọi Python trong `.venv` giữ nguyên.

### 3. Kiểm tra nhanh rồi chạy bộ kết quả

Chạy `--smoke` trước. Khi chương trình in dòng `Cooperative results:` và tạo `results/cooperative/smoke/metrics.json`, chuyển sang cấu hình `full` để lấy bảng và biểu đồ dùng trong báo cáo.

| Mục đích | Lệnh |
|---|---|
| Kiểm tra nhanh tại một mức SNR | `.\.venv\Scripts\python.exe Python\run_cooperative_experiments.py --smoke` |
| Chạy thử trên toàn bộ dải SNR với ít trial | `.\.venv\Scripts\python.exe Python\run_cooperative_experiments.py --quick` |
| Chạy bộ thí nghiệm dùng cho báo cáo | `.\.venv\Scripts\python.exe Python\run_cooperative_experiments.py` |
| Chạy SmallConNet với ba seed | `.\.venv\Scripts\python.exe Python\run_cooperative_experiments.py --seeds 2026 2027 2028` |

Trên một bản clone mới, script tự sinh dữ liệu, huấn luyện SmallConNet, hiệu chỉnh ngưỡng, đánh giá và vẽ hình. Lần đầu ở chế độ `full` mất thêm thời gian vì phải sinh dữ liệu và huấn luyện. `smoke` và `quick` có ít trial nên dùng để kiểm tra cách chạy.

## Cấu trúc mã nguồn

| Tệp hoặc thư mục | Vai trò |
|---|---|
| [run_cooperative_experiments.py](Python/run_cooperative_experiments.py) | Điểm chạy duy nhất cho phần cooperative |
| [cooperative_data.py](Python/cooperative_data.py) | Sinh tín hiệu, đặc trưng và các tập dữ liệu theo SNR |
| [cooperative_experiment.py](Python/cooperative_experiment.py) | Huấn luyện, tính điểm local, hiệu chỉnh global Pfa và đánh giá |
| [cooperative_multiseed.py](Python/cooperative_multiseed.py) | Đánh giá các seed và tổng hợp kết quả |
| [plot_cooperative.py](Python/plot_cooperative.py) | Đọc kết quả số để tạo hình và bảng |
| [test_cooperative.py](Python/test_cooperative.py) | Kiểm tra logic của bộ sinh, fusion và calibration |
| [MATLAB/](MATLAB/) | Bộ sinh dữ liệu của đồ án trước |

## Tham số chính

| Tham số | Giá trị mặc định |
|---|---|
| Số máy thu K | 1, 2, 4, 8 |
| SNR danh định | −20, −15, −10, −5, 0, 5 dB |
| Nguồn và kênh | QPSK/8PSK, fading Rayleigh hai đường và nhiễu AWGN |
| Đặc trưng | Ma trận 64 × 4. SmallConNet dùng cả ma trận, ED dùng cột năng lượng. |
| Fusion | OR, AND, Majority nghiêm ngặt và trung bình điểm |
| Global Pfa mục tiêu | 0,10. Đồ thị so sánh dùng dung sai hiển thị ±0,03 trên Pfa test. |
| Số trial mỗi SNR trong bộ full | 1.000 mỗi lớp cho nguồn train/validation, 1.000 H0 calibration, 1.000 mỗi lớp cho test |
| Seed sinh dữ liệu và chia train/validation | 2026 |
| Chia tập huấn luyện | 80% train, 20% validation theo trial. Calibration và test được sinh riêng. |
| Huấn luyện SmallConNet | Adam, learning rate 0,001, batch size 64, tối đa 25 epoch ở chế độ full. Chọn checkpoint theo validation loss. |
| Xác suất lật bit trên đường báo cáo hard fusion | 0, 0,05 và 0,10. Thí nghiệm tại −10 dB. |

Để thay đổi cấu hình thí nghiệm, xem `PROFILES` và `SNRS` trong [cooperative_data.py](Python/cooperative_data.py), hoặc `KS` và `TARGET_PFA` trong [cooperative_experiment.py](Python/cooperative_experiment.py). Sau khi thay đổi cấu hình sinh dữ liệu, chạy lại với `--regenerate-data --retrain` để đồng bộ dữ liệu và checkpoint.

## Tái tạo kết quả

### Tải sẵn bộ dữ liệu NPZ full

[Tải cooperative-dataset-full.zip (138 MiB)](https://github.com/hoangg2323/Cooperative-Spectrum-Sensing/releases/download/dataset-full-v1/cooperative-dataset-full.zip) từ [GitHub Release dataset-full-v1](https://github.com/hoangg2323/Cooperative-Spectrum-Sensing/releases/tag/dataset-full-v1).

Gói ZIP gồm 18 tệp NPZ cho sáu mức SNR. Mỗi mức có `train.npz`, `cal.npz` và `test.npz`. Gói cũng có `metadata.json` và `training_split.json` để giữ cùng cấu hình và cách chia train/validation.

Từ thư mục gốc của bản clone, giải nén với PowerShell. Thay đường dẫn ZIP nếu bạn lưu ở vị trí khác.

```powershell
$datasetZip = Join-Path $env:USERPROFILE 'Downloads/cooperative-dataset-full.zip'
Expand-Archive -LiteralPath $datasetZip -DestinationPath .
Test-Path .\Python\cooperative_data\full\snr_-10\test.npz
.\.venv\Scripts\python.exe Python\run_cooperative_experiments.py
```

`Test-Path` cần trả về `True`. Lệnh chạy dùng lại các tệp NPZ đã giải nén và huấn luyện SmallConNet nếu chưa có checkpoint. Để dùng dữ liệu tải về, chạy lệnh trên với cấu hình mặc định. Cờ `--regenerate-data` sẽ sinh lại dữ liệu.

### Chạy lại thí nghiệm

Nếu chỉ cần đối chiếu số liệu với hình, dùng bộ kết quả có sẵn trong mục bên dưới. Lệnh chạy `full` ghi lại các tệp trong cùng thư mục kết quả, nên chạy trên một bản sao riêng nếu muốn giữ bộ kết quả tham chiếu để so sánh.

1. Dùng cấu hình mặc định để tạo bộ `full`. Nếu dữ liệu và checkpoint đã có, chương trình dùng lại chúng để chạy đánh giá và tạo hình.
2. Để sinh lại dữ liệu và huấn luyện từ đầu, chạy lệnh dưới đây. Lệnh làm mới dữ liệu và checkpoint của bộ `full`.

   ```powershell
   .\.venv\Scripts\python.exe Python\run_cooperative_experiments.py --regenerate-data --retrain
   ```

3. Chạy lệnh ba seed ở trên để tái tạo phần phân tích độ ổn định. Các seed dùng cùng dữ liệu và cùng tập test. Ngưỡng được hiệu chỉnh riêng cho từng mô hình.
4. Nếu đã có `metrics.json` và chỉ muốn vẽ lại bộ hình, chạy `.\.venv\Scripts\python.exe Python\plot_cooperative.py --profile full`.

Sau khi chạy `full`, mở `results/cooperative/full/summary.md` để xem tổng quan. Dùng `fixed_pfa.csv` để tra cả Pd và Pfa đo được ứng với từng SNR, detector, số user và luật fusion. Đồ thị so sánh lược bỏ các điểm có Pfa test nằm ngoài khoảng 0,07–0,13. Những điểm đó vẫn có trong CSV.

| Đầu ra | Vị trí |
|---|---|
| Dữ liệu train, calibration, test dạng NPZ, cùng metadata và checkpoint | `Python/cooperative_data/full/` |
| Kết quả bộ full | `results/cooperative/full/` |
| Kết quả riêng từng seed sau khi chạy | `results/cooperative/full/seeds/seed_<seed>/` |

Dữ liệu NPZ, checkpoint và kết quả riêng từng seed được sinh trên máy khi chạy thí nghiệm. Kết quả khi huấn luyện lại có thể thay đổi theo môi trường PyTorch và thiết bị. Thời gian chạy phụ thuộc phần cứng.

## Đối chiếu số liệu với hình trong bản nộp

Bộ `full` đi kèm các bảng CSV và JSON bên dưới. Có thể mở CSV trong Excel hoặc VS Code để kiểm tra số liệu ngay. Hai bản tóm tắt trình bày [kết quả chính](results/cooperative/full/summary.md) và [kết quả ba seed](results/cooperative/full/multiseed_summary.md).

| Hình hoặc nội dung | Tệp số liệu và cách tra |
|---|---|
| [ROC single-user và cooperative](results/cooperative/full/roc_single_vs_cooperative.png) | [metrics.json](results/cooperative/full/metrics.json), mục `roc_at_minus10db`. Mỗi cấu hình có dãy `pfa` và `pd` tương ứng với các ngưỡng. |
| [Pd theo SNR](results/cooperative/full/pd_vs_snr_fixed_global_pfa.png), [Pd theo K](results/cooperative/full/pd_vs_number_of_users.png), [so sánh luật fusion](results/cooperative/full/or_and_majority_soft_comparison.png) và [ED so với DL](results/cooperative/full/cooperative_ed_vs_dl.png) | [fixed_pfa.csv](results/cooperative/full/fixed_pfa.csv). Lọc theo `snr`, `detector`, `k` và `fusion`. Đọc `pd` cùng `test_pfa`. Cột `pfa_comparable` cho biết điểm có nằm trong dung sai hiển thị hay không. |
| [Lỗi đường báo cáo khi giữ ngưỡng](results/cooperative/full/reporting_error_effect.png) và [khi hiệu chỉnh lại theo mức lỗi](results/cooperative/full/reporting_error_recalibrated.png) | [reporting_error.csv](results/cooperative/full/reporting_error.csv) và [reporting_error_recalibrated.csv](results/cooperative/full/reporting_error_recalibrated.csv). Tra `pe`, `pd` và `pfa` cho từng luật. |
| [Chi phí tính toán và truyền báo cáo](results/cooperative/full/runtime_and_reporting_cost.png) | [runtime.csv](results/cooperative/full/runtime.csv) và [tradeoff_summary.csv](results/cooperative/full/tradeoff_summary.csv). Bảng trade-off ghép thời gian và payload với Pd và Pfa. |
| [Pd theo SNR qua ba seed](results/cooperative/full/multiseed_pd_vs_snr.png) | [multiseed_fixed_pfa.csv](results/cooperative/full/multiseed_fixed_pfa.csv). Tra `pd_mean`, `pd_sd` và `all_pfa_comparable`. |

## Xử lý lỗi thường gặp

| Dấu hiệu | Cách xử lý |
|---|---|
| PowerShell không tìm thấy `python` | Dùng `py -3 --version` để kiểm tra hoặc cài Python và mở lại Terminal. |
| Báo `ModuleNotFoundError` | Cài thư viện bằng `.\.venv\Scripts\python.exe -m pip install torch numpy scipy matplotlib`, rồi chạy lại bằng cùng trình thông dịch. |
| Báo không tìm thấy script trong `Python/` | Mở Terminal tại thư mục gốc và kiểm tra lại bằng `Test-Path`. |
| Báo `Incomplete cooperative dataset` sau khi một lần chạy bị dừng giữa chừng | Chạy lại với `--regenerate-data --retrain`. Giữ `--quick` hoặc `--smoke` nếu đang khôi phục đúng bộ chạy thử đó. |
| Chưa có kết quả ở chế độ `smoke`, `quick` hoặc cho từng seed | Chạy script với chế độ tương ứng để sinh các tệp. Lệnh vẽ riêng cần có `metrics.json` trong thư mục kết quả. |

## Chạy lại pipeline MATLAB của đồ án trước

Phần này dùng để tái tạo các kết quả single-user cũ. Cần MATLAB có **Communications Toolbox** và **Signal Processing Toolbox**, với lệnh `matlab` truy cập được từ PowerShell. Dùng môi trường Python đã cài ở trên.

```powershell
matlab -batch "disp(which('awgn')); disp(which('pwelch')); disp(which('comm.RayleighChannel'))"
.\.venv\Scripts\python.exe Python\run_all_experiments.py --quick
```

Khi chạy đủ các phép đánh giá cũ, bỏ `--quick`. Script sinh dữ liệu MATLAB, huấn luyện các mạng single-user và ghi kết quả trong `results/`. Kết quả của đề tài cooperative nằm trong `results/cooperative/`.
