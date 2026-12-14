# Spectrum Sensing for Cognitive Radio Using Deep Learning

Dự án này mô phỏng bài toán **cảm nhận phổ** (`spectrum sensing`) trong vô
tuyến nhận thức. Mục tiêu là quyết định một kênh tần số đang:

- `H0`: không có tín hiệu người dùng chính, chỉ có nhiễu.
- `H1`: có tín hiệu người dùng chính cần phát hiện.

MATLAB được dùng để sinh tín hiệu QPSK/8PSK, mô phỏng kênh truyền và trích xuất
đặc trưng. Python/PyTorch được dùng để huấn luyện mạng CNN, đánh giá hiệu năng
và vẽ các hình dùng trong báo cáo.

Các phương pháp được so sánh:

| Phương pháp | Vai trò |
|---|---|
| Energy Detection (`ED`) | Phương pháp nền, chỉ dựa vào năng lượng |
| `ConNet` | Mạng CNN ban đầu |
| `SmallConNet` | Mạng CNN giảm tham số để so sánh tốc độ/hiệu năng |

## Kết Quả Minh Họa

Một số hình được sinh bởi dự án:

| Nội dung | Hình |
|---|---|
| `Pd` theo `SNR` | ![Pd versus SNR](results/pd_vs_snr.png) |
| ROC dưới ba điều kiện môi trường | ![ROC channel conditions](results/roc_channel_conditions.png) |
| So sánh tổ hợp đặc trưng QPSK/8PSK | ![Feature comparison](results/feature_comparison_qpsk_8psk.png) |

## Dành Cho Người Muốn Chạy Nhanh

Nếu đã cài MATLAB và Python, từ thư mục gốc của dự án chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch numpy scipy matplotlib
python Python\run_all_experiments.py --regenerate-data --retrain
```

Lệnh cuối sẽ:

1. Sinh dataset MATLAB.
2. Huấn luyện `ConNet` và `SmallConNet`.
3. Chạy các thí nghiệm chính.
4. Sinh các hình và bảng kết quả vào thư mục `results/`.

Lần chạy đầu tiên có thể mất nhiều thời gian, đặc biệt ở bước sinh dữ liệu,
huấn luyện và so sánh đặc trưng 5-fold.

## 1. Yêu Cầu Hệ Thống

Hướng dẫn bên dưới ưu tiên **Windows + PowerShell**, là môi trường dự án đã
được kiểm tra.

### 1.1. MATLAB

Cần cài MATLAB có các toolbox:

| Thành phần | Được sử dụng cho |
|---|---|
| Communications Toolbox | `awgn`, `comm.RayleighChannel` |
| Signal Processing Toolbox | `pwelch`, xử lý phổ |

Dự án đã được chạy với MATLAB R2026a. Phiên bản MATLAB khác có thể hoạt động
nếu hỗ trợ các hàm trên.

Kiểm tra MATLAB đã gọi được từ PowerShell:

```powershell
matlab -batch "disp(version)"
```

Kiểm tra các hàm cần thiết:

```powershell
matlab -batch "disp(which('awgn')); disp(which('pwelch')); disp(which('comm.RayleighChannel'))"
```

Kết quả đúng là MATLAB in ra đường dẫn của cả ba hàm. Nếu một dòng trống,
toolbox tương ứng chưa được cài hoặc chưa có license.

### 1.2. Python

Khuyến nghị sử dụng Python `3.10+`. Dự án hiện đã chạy thành công với Python
`3.14` trên Windows.

Kiểm tra Python:

```powershell
python --version
```

Nếu PowerShell báo không tìm thấy `python`, hãy cài Python từ
<https://www.python.org/downloads/> và chọn tùy chọn thêm Python vào `PATH`
trong quá trình cài.

### 1.3. Dung Lượng Và Thời Gian

Khi chạy từ đầu, dự án sinh hàng nghìn file `.mat`. Cần chuẩn bị:

| Tài nguyên | Ghi chú |
|---|---|
| Dung lượng đĩa | Tối thiểu khoảng `100 MB` trống cho dữ liệu, model và kết quả |
| GPU | Không bắt buộc; PyTorch tự dùng GPU CUDA nếu có |
| CPU | Chạy được, nhưng so sánh đặc trưng 5-fold có thể mất nhiều phút |

## 2. Lấy Mã Nguồn Và Mở Đúng Thư Mục

Sau khi repository được đưa lên GitHub, có thể tải mã nguồn bằng Git:

```powershell
git clone <URL_REPOSITORY_GITHUB>
cd <TEN_THU_MUC_REPOSITORY>
```

Hoặc nếu tải file ZIP từ GitHub:

1. Chọn `Code` -> `Download ZIP`.
2. Giải nén file ZIP.
3. Mở PowerShell tại thư mục vừa giải nén.

Để kiểm tra bạn đang ở đúng thư mục, chạy:

```powershell
Get-ChildItem
```

Bạn phải thấy các mục:

```text
MATLAB
Python
results
README.md
```

Tất cả lệnh trong README này phải được chạy từ thư mục gốc đó.

## 3. Cài Môi Trường Python

### 3.1. Tạo Môi Trường Ảo

Trong PowerShell tại thư mục gốc dự án:

```powershell
python -m venv .venv
```

Kích hoạt môi trường:

```powershell
.\.venv\Scripts\Activate.ps1
```

Khi kích hoạt thành công, đầu dòng PowerShell thường xuất hiện `(.venv)`.

Nếu PowerShell chặn việc chạy script với lỗi `running scripts is disabled`,
chạy lệnh sau một lần trong cửa sổ hiện tại, sau đó kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3.2. Cài Thư Viện

```powershell
python -m pip install --upgrade pip
python -m pip install torch numpy scipy matplotlib
```

Kiểm tra thư viện đã cài:

```powershell
python -c "import torch, numpy, scipy, matplotlib; print('Python dependencies OK'); print('CUDA:', torch.cuda.is_available())"
```

`CUDA: False` không phải lỗi; chương trình sẽ chạy bằng CPU.

## 4. Cấu Trúc Dự Án

```text
MATLAB/
  QPSK.m                       Sinh tín hiệu QPSK
  eightPSK.m                   Sinh tín hiệu 8PSK
  energy_feature.m             Trích xuất đặc trưng năng lượng
  spectrum.m                   Trích xuất đặc trưng phổ công suất
  cs_feature.m                 Trích xuất đặc trưng cyclostationary
  features.m                   Sinh dataset chính cho huấn luyện/thí nghiệm
  generate_roc_conditions.m    Sinh dataset kiểm tra ROC theo môi trường
  dataset/                     Được sinh tự động, không lưu trong Git
  roc_conditions/              Được sinh tự động, không lưu trong Git
Python/
  run_all_experiments.py       Lệnh chính chạy toàn bộ pipeline
  ConNet.py                    Kiến trúc CNN gốc
  models/small_connet.py       Kiến trúc CNN giảm tham số
  Train_CovNet.py              Huấn luyện ConNet
  Train_SmallConNet.py         Huấn luyện SmallConNet
  experiment.py                Thí nghiệm tổng quan và benchmark
  plot_results.py              Sinh hình từ kết quả thí nghiệm tổng quan
  plot_fig7.py                 So sánh QPSK và 8PSK
  plot_feature_comparison.py   So sánh E & P+CS, E & P, CS
  plot_roc_conditions.py       ROC cho AWGN/Rayleigh/noise uncertainty
  model.mdl                    Sinh sau khi huấn luyện, không lưu trong Git
  model_small.mdl              Sinh sau khi huấn luyện, không lưu trong Git
results/
  *.png                        Hình kết quả
  *.json, *.csv                Số liệu sinh tự động, không lưu trong Git
```

## 5. Dữ Liệu Sử Dụng Trong Dự Án

Repository không chứa dataset `.mat` và checkpoint `.mdl`, vì đây là sản phẩm
được sinh tự động. Người chạy sẽ tạo chúng bằng MATLAB/Python theo các lệnh
bên dưới.

### 5.1. Dataset Chính: `MATLAB/dataset`

Dataset chính được tạo bởi:

```powershell
matlab -batch "cd('MATLAB'); features"
```

Cấu trúc được sinh:

```text
MATLAB/dataset/
  signal0/    Các mẫu thuộc H0: không có tín hiệu, chỉ có nhiễu
  signal1/    Các mẫu thuộc H1: có tín hiệu cần phát hiện
  signal.csv  Danh sách mẫu dùng để chia train/validation/test
```

Thiết lập sinh dữ liệu:

| Thuộc tính | Giá trị |
|---|---|
| Loại tín hiệu | QPSK và 8PSK |
| Quy ước mẫu | Chỉ số lẻ là QPSK, chỉ số chẵn là 8PSK |
| Kênh mặc định | Rayleigh fading + AWGN |
| Miền SNR | Từ `-20 dB` đến `5 dB`, bước `1 dB` |
| Số mức SNR | `26` |
| Số mẫu H0 tại mỗi SNR | `200` |
| Số mẫu H1 tại mỗi SNR | `200` |
| Tổng mẫu H0 | `5,200` |
| Tổng mẫu H1 | `5,200` |
| Kích thước ma trận đặc trưng | `64 x 4` |

Mỗi file `.mat` chứa biến `feature`, gồm bốn cột:

| Cột trong MATLAB | Ký hiệu | Ý nghĩa |
|---:|---|---|
| 1 | `E` | Đặc trưng năng lượng |
| 2 | `P` | Đặc trưng phổ công suất |
| 3-4 | `CS` | Hai thành phần đặc trưng cyclostationary |

Dataset chính được sử dụng bởi:

| Script | Mục đích |
|---|---|
| `Train_CovNet.py` | Huấn luyện ConNet |
| `Train_SmallConNet.py` | Huấn luyện SmallConNet |
| `experiment.py` | Pd, ROC cơ bản, window size, noise uncertainty, benchmark |
| `plot_fig7.py` | So sánh QPSK với 8PSK |
| `plot_feature_comparison.py` | So sánh nhóm đặc trưng |

### 5.2. Dataset ROC Ba Điều Kiện: `MATLAB/roc_conditions`

Dataset này được tạo bởi:

```powershell
matlab -batch "cd('MATLAB'); generate_roc_conditions"
```

Cấu trúc:

```text
MATLAB/roc_conditions/
  awgn/
    signal0/
    signal1/
  rayleigh/
    signal0/
    signal1/
  noise_uncertainty/
    signal0/
    signal1/
```

Thiết lập:

| Điều kiện | Mô tả |
|---|---|
| `awgn` | AWGN, không có Rayleigh fading |
| `rayleigh` | Rayleigh fading kết hợp AWGN |
| `noise_uncertainty` | Rayleigh fading, SNR thực tế dao động trong `+/-1 dB` |

| Thuộc tính | Giá trị |
|---|---|
| SNR danh định | `-10 dB` |
| Số mẫu H0 mỗi điều kiện | `200` |
| Số mẫu H1 mỗi điều kiện | `200` |
| Mục đích | Đánh giá ROC/AUC độc lập dưới các môi trường khác nhau |

Dataset này **không dùng để huấn luyện**. Nó chỉ được đọc bởi
`plot_roc_conditions.py`.

## 6. Cách Chạy Khuyến Nghị: Một Lệnh

Script [run_all_experiments.py](Python/run_all_experiments.py) là điểm vào
chính của dự án. Script tự kiểm tra dataset và model đã tồn tại hay chưa, sau
đó chạy các bước cần thiết.

### 6.1. Chạy Từ Đầu Trên Một Bản Clone Mới

Với lần chạy đầu tiên, dùng lệnh:

```powershell
python Python\run_all_experiments.py --regenerate-data --retrain
```

Thứ tự các bước:

| Bước | Việc thực hiện | Đầu ra chính |
|---:|---|---|
| 1 | MATLAB sinh dataset chính | `MATLAB/dataset/` |
| 2 | Huấn luyện ConNet | `Python/model.mdl` |
| 3 | Huấn luyện SmallConNet | `Python/model_small.mdl` |
| 4 | Chạy đánh giá tổng quan | `results/*.json` |
| 5 | Vẽ các biểu đồ tổng quan và bảng benchmark | `results/*.png`, `benchmark_table.csv` |
| 6 | Vẽ biểu đồ QPSK/8PSK | `fig7_pd_pf_qpsk_8psk.png` |
| 7 | Huấn luyện/đánh giá 5-fold cho tổ hợp đặc trưng | `feature_comparison_*.png` |
| 8 | MATLAB sinh dataset ROC môi trường | `MATLAB/roc_conditions/` |
| 9 | Vẽ ROC ba điều kiện | `roc_channel_conditions.png` |

### 6.2. Chạy Lại Hình/Bảng Mà Không Huấn Luyện Lại

Sau khi đã có dữ liệu và model, chạy:

```powershell
python Python\run_all_experiments.py
```

Script sẽ dùng lại dataset và checkpoint hiện có, nhưng tạo lại các kết quả
đánh giá và hình. Bước so sánh đặc trưng vẫn huấn luyện mô hình của riêng nó
theo quy trình 5-fold.

### 6.3. Chạy Kiểm Tra Nhanh

Để kiểm tra cài đặt và tạo lại các hình chính mà bỏ qua bước 5-fold tốn thời
gian:

```powershell
python Python\run_all_experiments.py --quick
```

Lệnh này phù hợp khi:

- Vừa cài xong môi trường và muốn biết pipeline hoạt động chưa.
- Chỉ vừa sửa màu/chú thích/bố cục của hình tổng quan.
- Không cần cập nhật biểu đồ so sánh tổ hợp đặc trưng.

### 6.4. Các Tùy Chọn

| Tùy chọn | Khi nào dùng | Tác dụng |
|---|---|---|
| Không có tùy chọn | Đã có dataset/model và cần tạo lại toàn bộ kết quả | Dùng lại dữ liệu/model; chạy đánh giá và hình, gồm cả 5-fold |
| `--quick` | Muốn kiểm tra nhanh | Bỏ qua so sánh đặc trưng 5-fold |
| `--retrain` | Muốn huấn luyện lại mô hình CNN | Ghi đè `model.mdl`, `model_small.mdl` |
| `--regenerate-data` | Muốn sinh lại toàn bộ dữ liệu MATLAB | Sinh lại dataset chính và dataset ROC |
| `--regenerate-roc-data` | Chỉ muốn cập nhật hình ROC môi trường | Sinh lại riêng `roc_conditions` |

Ví dụ chỉ sinh lại dữ liệu ROC môi trường rồi vẽ lại kết quả:

```powershell
python Python\run_all_experiments.py --regenerate-roc-data --quick
```

## 7. Cách Chạy Từng Bước

Phần này hữu ích khi cần kiểm tra hoặc chỉnh sửa từng thí nghiệm riêng.

### Bước 1: Sinh Dataset Chính

```powershell
matlab -batch "cd('MATLAB'); features"
```

Kiểm tra sau khi chạy:

```powershell
Get-ChildItem MATLAB\dataset\signal0 -Filter *.mat | Measure-Object
Get-ChildItem MATLAB\dataset\signal1 -Filter *.mat | Measure-Object
```

Mỗi thư mục phải có `5200` file `.mat`.

### Bước 2: Huấn Luyện ConNet

```powershell
python Python\Train_CovNet.py
```

Sau khi hoàn thành phải có:

```text
Python/model.mdl
```

### Bước 3: Huấn Luyện SmallConNet

```powershell
python Python\Train_SmallConNet.py
```

Sau khi hoàn thành phải có:

```text
Python/model_small.mdl
```

### Bước 4: Chạy Các Thí Nghiệm Tổng Quan

```powershell
python Python\experiment.py
```

Script này sinh dữ liệu số cho:

- `Pd` theo SNR tại `Pfa = 0.1`.
- ROC cơ bản tại `SNR = -10 dB`, `-5 dB`, `0 dB`.
- Ảnh hưởng kích thước cửa sổ đối với Energy Detection.
- Ảnh hưởng bất định nhiễu `+/-1 dB`.
- Benchmark số tham số và thời gian suy luận.

### Bước 5: Vẽ Biểu Đồ Và Bảng Tổng Quan

```powershell
python Python\plot_results.py
```

Các hình/bảng được tạo:

```text
results/pd_vs_snr.png
results/roc_curves.png
results/window_size.png
results/noise_uncertainty.png
results/benchmark_table.csv
```

### Bước 6: Vẽ QPSK So Với 8PSK

```powershell
python Python\plot_fig7.py
```

Đầu ra:

```text
results/fig7_pd_pf_qpsk_8psk.png
```

### Bước 7: So Sánh Tổ Hợp Đặc Trưng

```powershell
python Python\plot_feature_comparison.py
```

Ba cấu hình được huấn luyện/so sánh:

| Tên đường biểu diễn | Các đặc trưng sử dụng |
|---|---|
| `E & P+CS` | Energy + Power spectrum + Cyclostationary |
| `E & P` | Energy + Power spectrum |
| `CS` | Cyclostationary |

Script sử dụng đánh giá `5-fold paired stratified out-of-fold`. Mỗi mẫu được
đánh giá khi không nằm trong tập train của fold tương ứng, giúp kết quả đáng
tin hơn so với chấm trực tiếp trên dữ liệu huấn luyện.

Đầu ra:

```text
results/feature_comparison_qpsk.png
results/feature_comparison_8psk.png
results/feature_comparison_qpsk_8psk.png
results/feature_comparison_metrics.json
```

### Bước 8: Sinh Dữ Liệu ROC Ba Điều Kiện

```powershell
matlab -batch "cd('MATLAB'); generate_roc_conditions"
```

Đầu ra:

```text
MATLAB/roc_conditions/
```

### Bước 9: Vẽ ROC Ba Điều Kiện

```powershell
python Python\plot_roc_conditions.py
```

Đầu ra:

```text
results/roc_channel_conditions.png
results/roc_channel_conditions.json
```

## 8. Giải Thích Các Kết Quả Đầu Ra

| File | Dùng để phân tích nội dung nào trong báo cáo |
|---|---|
| `pd_vs_snr.png` | Khả năng phát hiện của ED, ConNet, SmallConNet khi SNR thay đổi |
| `roc_curves.png` | ROC cơ bản tại ba mức SNR |
| `roc_channel_conditions.png` | ROC dưới AWGN, Rayleigh fading và noise uncertainty |
| `window_size.png` | Ảnh hưởng số mẫu quan sát đến Energy Detection |
| `noise_uncertainty.png` | Độ nhạy của ED so với ConNet khi nhiễu không chắc chắn |
| `benchmark_table.csv` | So sánh số tham số, tốc độ và Pd của mô hình giảm tham số |
| `fig7_pd_pf_qpsk_8psk.png` | Khác biệt phát hiện QPSK và 8PSK |
| `feature_comparison_qpsk_8psk.png` | Vai trò của các nhóm đặc trưng |

Các file `.json` trong `results/` lưu số liệu dùng để vẽ biểu đồ. Có thể dùng
chúng để lập bảng bổ sung trong báo cáo.

## 9. Khi Chạy Lại, Kết Quả Có Thay Đổi Không?

Có thể có.

| Trường hợp | Mức thay đổi dự kiến |
|---|---|
| Chạy lại chỉ phần vẽ từ cùng JSON | Hình không đổi về dữ liệu |
| Chạy lại `experiment.py` với cùng model/dataset | Chỉ benchmark thời gian có thể dao động |
| Chạy `--retrain` | Kết quả CNN có thể thay đổi do huấn luyện lại |
| Chạy `--regenerate-data` | Nhiều kết quả có thể thay đổi do dữ liệu mô phỏng mới |

Thời gian suy luận trong `benchmark_table.csv` phụ thuộc tải CPU/GPU tại thời
điểm đo, nên không nên kỳ vọng giống hoàn toàn giữa hai lần chạy.

## 10. Xử Lý Lỗi Thường Gặp

### Lỗi: `python` hoặc `matlab` không được nhận diện

Nguyên nhân: chương trình chưa cài hoặc chưa được thêm vào biến môi trường
`PATH`.

Kiểm tra:

```powershell
Get-Command python
Get-Command matlab
```

Khắc phục: cài lại Python/MATLAB hoặc thêm thư mục cài đặt vào `PATH`, sau đó
mở cửa sổ PowerShell mới.

### Lỗi: MATLAB không tìm thấy `awgn`, `pwelch` hoặc `comm.RayleighChannel`

Nguyên nhân: thiếu toolbox MATLAB.

Kiểm tra:

```powershell
matlab -batch "disp(which('awgn')); disp(which('pwelch')); disp(which('comm.RayleighChannel'))"
```

Cần cài/bật license cho Communications Toolbox và Signal Processing Toolbox.

### Lỗi: `ModuleNotFoundError`

Nguyên nhân: chưa kích hoạt môi trường ảo hoặc chưa cài thư viện.

Khắc phục:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install torch numpy scipy matplotlib
```

### Lỗi: thiếu `model.mdl` hoặc `model_small.mdl`

Nguyên nhân: chưa huấn luyện mô hình.

Khắc phục:

```powershell
python Python\Train_CovNet.py
python Python\Train_SmallConNet.py
```

Hoặc dùng pipeline tự động:

```powershell
python Python\run_all_experiments.py --retrain
```

### Lỗi: thiếu dữ liệu trong `MATLAB/dataset`

Khắc phục:

```powershell
matlab -batch "cd('MATLAB'); features"
```

### Lỗi: thiếu dữ liệu ROC trong `MATLAB/roc_conditions`

Khắc phục:

```powershell
matlab -batch "cd('MATLAB'); generate_roc_conditions"
python Python\plot_roc_conditions.py
```

### PowerShell Không Cho Kích Hoạt `.venv`

Chạy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Tùy chọn `-Scope Process` chỉ áp dụng cho cửa sổ PowerShell hiện tại.

## 11. Ghi Chú Về Phương Pháp Đánh Giá

- `plot_feature_comparison.py` sử dụng đánh giá 5-fold out-of-fold để hạn chế
  dao động do số mẫu test nhỏ tại từng mức SNR và từng loại điều chế.
- `plot_roc_conditions.py` đánh giá trên dữ liệu môi trường độc lập với dữ liệu
  huấn luyện.
- `experiment.py` tạo các hình tổng quan từ dataset chính; với kết luận định
  lượng nghiêm ngặt, nên ưu tiên quy trình kiểm thử độc lập hoặc cross-validation.
- `Pd` là xác suất phát hiện đúng và `Pfa`/`Pf` là xác suất báo động giả; đây
  không hoàn toàn đồng nghĩa với accuracy phân loại thông thường.

## 12. Tài Liệu Tham Khảo

Mã nguồn được phát triển dựa trên bài báo:

> *Spectrum Sensing for Cognitive Radio Based on Feature Extraction and Deep Learning*

Tệp PDF tham khảo không được đưa vào repository công khai; người dùng cần tự
truy cập nguồn xuất bản hợp lệ nếu muốn đọc bài báo gốc.
