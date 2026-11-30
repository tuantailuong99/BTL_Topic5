# Tên Đề Tài Bài Tập Lớn (Topic 5)
## 1. Giới thiệu đề tài
Bài toán tập trung phân loại chuyển động ngón tay (tay trái hoặc tay phải) dựa trên dữ liệu chuỗi thời gian đa biến từ tín hiệu điện não đồ (EEG) của bộ dữ liệu FingerMovements (gồm 28 kênh cảm biến qua 50 mốc thời gian). Mục tiêu cốt lõi là thực nghiệm và đánh giá khả năng mô hình hóa sự phụ thuộc theo thời gian (temporal dependency) và tương quan chéo giữa các kênh cảm biến (cross-channel dependency) của ba kiến trúc Deep Learning tiêu biểu: 1D-CNN, LSTM và Transformer.
## 2. Cấu trúc thư mục
* `dataset.py`: Xử lý, làm sạch và chia tập dữ liệu huấn luyện/kiểm thử.
* `models.py`: Định nghĩa kiến trúc các mô hình (1D-CNN, LSTM, Transformer).
* `train.py`: Huấn luyện mô hình và lưu trọng số (`.pth`).
* `evaluate.py`: Đánh giá độ chính xác, vẽ ma trận nhầm lẫn và biểu đồ so sánh.
* `predict.py`: Chạy dự đoán thử nghiệm trên dữ liệu mới.
