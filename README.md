# Tên Đề Tài Bài Tập Lớn (Topic 5)

## 1. Thông tin sinh viên
* **Họ và tên:** Lương Tuấn Tài *(thêm tên thành viên nhóm nếu làm nhóm)*
* **Mã sinh viên:** 23174600012
* **Lớp:** DHKL17A1HN
* **Môn học:** Học sâu (Deep Learning)

## 2. Giới thiệu đề tài
Mô tả ngắn gọn 2–3 dòng về bài toán, bộ dữ liệu sử dụng và 3 kiến trúc mô hình học sâu đã triển khai (1D-CNN, LSTM, Transformer Attention).

## 3. Cấu trúc thư mục
* `dataset.py`: Xử lý, làm sạch và chia tập dữ liệu huấn luyện/kiểm thử.
* `models.py`: Định nghĩa kiến trúc các mô hình (1D-CNN, LSTM, Transformer).
* `train.py`: Huấn luyện mô hình và lưu trọng số (`.pth`).
* `evaluate.py`: Đánh giá độ chính xác, vẽ ma trận nhầm lẫn và biểu đồ so sánh.
* `predict.py`: Chạy dự đoán thử nghiệm trên dữ liệu mới.

## 4. Hướng dẫn cài đặt và chạy chương trình
**Bước 1: Cài đặt thư viện**
```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
