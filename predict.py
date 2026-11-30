import torch
from dataset import FingerMovementsDataset
from models import BaselineCNN, BaselineLSTM, TimeSeriesTransformer

def predict_sample():
    # 1. Cấu hình thiết bị
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Khởi tạo lại cấu trúc mô hình (phải giống hệt lúc train)
    model = BaselineCNN()
    
    # 3. Tải trọng số từ file .pth
    # Đổi tên file này cho khớp với file tốt nhất bạn vừa sinh ra ở file train.py
    weight_path = "weights_1D_CNN_Cross_channel.pth" 
    
    try:
        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        print(f"Đã nạp thành công trọng số từ: {weight_path}")
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy '{weight_path}'. Hãy chắc chắn đã chạy train.py!")
        return

    model.to(device)
    model.eval()  # Bắt buộc: Chuyển mạng sang chế độ suy luận (tắt tỷ lệ ngẫu nhiên của Dropout/BatchNorm)

    # 4. Chuẩn bị 1 mẫu dữ liệu mới từ tập test
    print("Đang lấy 1 mẫu ngẫu nhiên từ tập Test...")
    train_dataset = FingerMovementsDataset(split="train") # Gọi tập train để lấy bộ chuẩn hóa scaler
    test_dataset = FingerMovementsDataset(split="test", scaler=train_dataset.scaler)
    
    # Chọn mẫu dữ liệu ở vị trí bất kỳ (ví dụ: mẫu số 10)
    sample_idx = 5
    X_sample, y_true = test_dataset[sample_idx]
    
    # Dữ liệu hiện tại có shape [28, 50]. Mô hình cần thêm batch_size -> [1, 28, 50]
    X_input = X_sample.unsqueeze(0).to(device)

    # 5. Chạy dự đoán
    with torch.no_grad(): # Tắt tính gradient để tăng tốc độ và tiết kiệm RAM
        output = model(X_input)
        prediction = output.argmax(dim=1).item()

    # 6. Hiển thị kết quả
    classes = ["Trái (0)", "Phải (1)"]
    print("\n--- KẾT QUẢ DỰ ĐOÁN ---")
    print(f"Nhãn thực tế của dữ liệu: {classes[y_true.item()]}")
    print(f"Mô hình dự đoán là:       {classes[prediction]}")
    
    if prediction == y_true.item():
        print("=> Dự đoán CHÍNH XÁC! 🎉")
    else:
        print("=> Dự đoán SAI! ❌")

if __name__ == "__main__":
    predict_sample()