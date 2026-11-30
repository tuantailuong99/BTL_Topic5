import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from dataset import FingerMovementsDataset
from models import BaselineCNN # Lấy mạng CNN làm ví dụ phân tích sâu

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Đang chuẩn bị dữ liệu...")
    train_dataset = FingerMovementsDataset(split="train")
    test_dataset = FingerMovementsDataset(split="test", scaler=train_dataset.scaler)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Khởi tạo và huấn luyện nhanh mô hình
    model = BaselineCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    
    print("Đang chạy luồng suy luận (inference)...")
    model.train()
    for epoch in range(10): # Chạy 10 epoch lấy trọng số
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            
    # Bắt đầu đánh giá chuyên sâu trên tập Test
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            
    # 1. In báo cáo phân loại (Classification Report)
    print("\n--- BÁO CÁO KẾT QUẢ PHÂN LOẠI (CLASSIFICATION REPORT) ---")
    print(classification_report(all_targets, all_preds, target_names=["Trái (0)", "Phải (1)"]))
    
    # 2. Vẽ Ma trận nhầm lẫn (Confusion Matrix)
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Trái (0)", "Phải (1)"], 
                yticklabels=["Trái (0)", "Phải (1)"])
    plt.title("Confusion Matrix - Phân loại cử động ngón tay")
    plt.xlabel("Nhãn dự đoán (Predicted)")
    plt.ylabel("Nhãn thực tế (Actual)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("\nĐã lưu ma trận nhầm lẫn vào file 'confusion_matrix.png'")

if __name__ == "__main__":
    evaluate_model()