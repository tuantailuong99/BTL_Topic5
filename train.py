import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset import FingerMovementsDataset
from models import BaselineCNN, BaselineLSTM, TimeSeriesTransformer

def train_and_evaluate(model, train_loader, test_loader, epochs=15, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    test_acc_history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                preds = outputs.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        
        acc = correct / total
        test_acc_history.append(acc)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Test Acc: {acc:.4f}")
        
    return test_acc_history

if __name__ == "__main__":
    print("Đang chuẩn bị dữ liệu...")
    train_dataset = FingerMovementsDataset(split="train")
    test_dataset = FingerMovementsDataset(split="test", scaler=train_dataset.scaler)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Khởi tạo đồng loạt 3 mô hình để so sánh theo đúng chủ đề
    models = {
        "1D-CNN (Cross-channel)": BaselineCNN(),
        "LSTM (Temporal)": BaselineLSTM(),
        "Transformer (Attention)": TimeSeriesTransformer()
    }
    
    results = {}
    
for name, model in models.items():
        print(f"\n--- HUẤN LUYỆN: {name} ---")
        # Chạy 15 epoch để vẽ được đường cong học tập
        acc_history = train_and_evaluate(model, train_loader, test_loader, epochs=15)
        results[name] = acc_history
        
        # --- ĐOẠN CODE THÊM MỚI ĐỂ LƯU TRỌNG SỐ ---
        # Xử lý tên file để không bị lỗi khoảng trắng hay dấu ngoặc
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        save_path = f"weights_{safe_name}.pth"
        
        torch.save(model.state_dict(), save_path)
        print(f"-> Đã lưu trọng số của {name} vào file '{save_path}'!")