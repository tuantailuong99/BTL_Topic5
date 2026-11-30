# Cài đặt: pip install aeon torch scikit-learn
import torch
from torch.utils.data import Dataset, DataLoader
from aeon.datasets import load_classification
from sklearn.preprocessing import StandardScaler
import numpy as np

class FingerMovementsDataset(Dataset):
    def __init__(self, split="train", scaler=None):
        X, y = load_classification("FingerMovements", split=split)
        # X có shape: (n_samples, n_channels, n_timepoints)
        # y nhãn dạng chuỗi ('0'/'1' hoặc 'left'/'right'), chuyển sang 0 và 1
        classes = np.unique(y)
        label_map = {c: i for i, c in enumerate(classes)}
        y = np.array([label_map[item] for item in y], dtype=np.int64)

        n_samples, n_channels, n_timepoints = X.shape
        # Chuẩn hóa chuẩn: fit trên train và transform trên test
        X_reshaped = X.reshape(-1, n_timepoints)
        if scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_reshaped)
        else:
            self.scaler = scaler
            X_scaled = self.scaler.transform(X_reshaped)
        
        self.X = torch.tensor(X_scaled.reshape(n_samples, n_channels, n_timepoints), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

if __name__ == "__main__":
    print("Đang tải dữ liệu FingerMovements (có thể mất vài giây lần đầu)...")
    
    # Khởi tạo dataset tập train
    train_dataset = FingerMovementsDataset(split="train")
    
    # Lấy thử mẫu đầu tiên
    X_sample, y_sample = train_dataset[0]
    
    print("\n--- KẾT QUẢ ---")
    print(f"Tổng số mẫu trong tập train: {len(train_dataset)}")
    print(f"Kích thước một mẫu (X): {X_sample.shape} -> (Số kênh, Số bước thời gian)")
    print(f"Nhãn (Class) của mẫu đầu tiên (y): {y_sample}")
    print(f"Kiểu dữ liệu (Dtype): {X_sample.dtype}")
    