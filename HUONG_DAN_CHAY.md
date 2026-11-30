# Hướng dẫn chạy 5 mô hình nhận diện cử chỉ tay

Các lệnh bên dưới chạy trong **PowerShell** (terminal của VS Code), tại thư mục `d:\hand_gesture_classification`.

> **Quan trọng:** luôn gọi `.venv\Scripts\python.exe`, **không** gõ `python` trống.
> Máy có nhiều bản Python cài chung (3.11, 3.13, 3.14) không có `cv2`/`torch`,
> gõ `python` dễ chạy nhầm bản đó và gặp lỗi `ModuleNotFoundError: No module named 'cv2'`.

```powershell
cd d:\hand_gesture_classification
```

## Cách nhanh nhất: menu `chay.bat`

```powershell
.\chay.bat
```

Hoặc nhấp đúp vào `chay.bat` trong File Explorer, rồi nhập số:

| Số | Mô hình |
|---|---|
| 1 | MobileNetV2 fine-tune |
| 2 | CNN tự thiết kế |
| 3 | HOG + SVM |
| 4 | HOG + KNN |
| 5 | HOG + Random Forest |
| 6 | Giao diện Streamlit |
| 7 | Bảng so sánh các mô hình |
| 0 | Thoát |

## Lệnh chạy từng mô hình (demo webcam OpenCV)

### 1. HOG + KNN
```powershell
.venv\Scripts\python.exe -m app.demo_opencv --ckpt outputs/hog_knn/model.joblib --thresh 0.4
```

### 2. HOG + Random Forest
```powershell
.venv\Scripts\python.exe -m app.demo_opencv --ckpt outputs/hog_rf/model.joblib --thresh 0.4
```

### 3. HOG + SVM
```powershell
.venv\Scripts\python.exe -m app.demo_opencv --ckpt outputs/hog_svm/model.joblib --thresh 0.4
```

### 4. CNN tự thiết kế
```powershell
.venv\Scripts\python.exe -m app.demo_opencv --ckpt outputs/cnn_scratch/best.pt
```

### 5. MobileNetV2 fine-tune
```powershell
.venv\Scripts\python.exe -m app.demo_opencv --ckpt outputs/mobilenet_v2_finetune/best.pt
```

Ba mô hình HOG thường có độ tin cậy thấp hơn, nên dùng `--thresh 0.4` để bớt hiện `unknown`.
Hai mô hình CNN và MobileNetV2 dùng ngưỡng mặc định 0.6.

**Phím tắt trong cửa sổ webcam:**

| Phím | Chức năng |
|---|---|
| `q` | Thoát (phải thoát trước khi chạy mô hình khác) |
| `m` | Đổi chế độ: nhận diện / oẳn tù tì |
| `SPACE` | Bắt đầu một ván oẳn tù tì |
| `g` | Bật/tắt Grad-CAM (chỉ CNN và MobileNetV2) |

Cửa sổ thường bật lên phía sau VS Code. Nếu không thấy, xem thanh taskbar.
Từ lúc chạy lệnh đến lúc có hình mất khoảng 10–15 giây (load thư viện và mô hình).

## Giao diện Streamlit (chọn mô hình bằng chuột)

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

1. Mở http://localhost:8501 (thường tự mở).
2. Thanh bên trái → **Mô hình** → chọn 1 trong 5 mô hình.
3. Tick **Bật camera**. Muốn đổi mô hình: bỏ tick, chọn mô hình khác, tick lại.
4. Tắt: nhấn `Ctrl+C` trong terminal.

## Bảng so sánh các mô hình

```powershell
.venv\Scripts\python.exe -m src.compare_results
```

Kết quả lưu ở `outputs\comparison.csv` và `outputs\comparison.png`.

| Mô hình | Test accuracy | F1 macro | CPU ms/ảnh | Dung lượng |
|---|---|---|---|---|
| MobileNetV2 fine-tune | 98.87% | 98.86% | 25.7 | 9.2 MB |
| HOG + SVM | 95.45% | 95.42% | 16.0 | 20.2 MB |
| CNN tự thiết kế | 92.64% | 92.65% | 84.5 | 4.9 MB |
| HOG + KNN | 92.28% | 92.17% | 23.3 | 18.6 MB |
| HOG + Random Forest | 89.68% | 89.57% | 55.1 | 547.7 MB |

## Xử lý lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| `No module named 'cv2'` / `'torch'` | Đang dùng nhầm Python. Gọi `.venv\Scripts\python.exe` hoặc dùng `chay.bat` |
| `Không mở được webcam` / `Không đọc được hình từ webcam` | Đang có cửa sổ demo khác, Streamlit, Zoom, Teams hoặc app Camera giữ webcam. Tắt chúng (cửa sổ demo: nhấn `q`) rồi chạy lại |
| Luôn hiện `unknown` | Giảm ngưỡng: `--thresh 0.3` (Streamlit: kéo thanh "Ngưỡng tin cậy") |
| Cảnh báo `InconsistentVersionWarning` khi chạy mô hình HOG | Mô hình train bằng scikit-learn 1.6.1 trên Kaggle. Cài đúng bản: `.venv\Scripts\python.exe -m pip install scikit-learn==1.6.1` |
| Streamlit hỏi `Email:` | Nhấn Enter để bỏ qua |
