import torch
import torch.nn as nn

# Baseline 1: 1D-CNN (mô hình hóa cục bộ qua các kênh tín hiệu)
class BaselineCNN(nn.Module):
    def __init__(self, in_channels=28, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (batch, channels, seq_len)
        feat = self.features(x).squeeze(-1)
        return self.fc(feat)

# Baseline 2: LSTM (mô hình hóa phụ thuộc thời gian temporal dependency)
class BaselineLSTM(nn.Module):
    def __init__(self, in_channels=28, hidden_dim=64, num_layers=2, num_classes=2):
        super().__init__()
        # LSTM nhận đầu vào: (batch, seq_len, in_channels)
        self.lstm = nn.LSTM(in_channels, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1) # đổi sang (batch, seq_len, in_channels)
        out, (hn, _) = self.lstm(x)
        return self.fc(hn[-1])

# Mô hình chính: Time-Series Transformer Encoder
class TimeSeriesTransformer(nn.Module):
    def __init__(self, in_channels=28, d_model=64, nhead=4, num_layers=2, num_classes=2):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1) # (batch, seq_len, in_channels)
        x = self.input_proj(x)
        out = self.transformer(x)
        out = out.mean(dim=1) # Global average pooling theo chiều thời gian
        return self.fc(out)

if __name__ == "__main__":
    dummy_input = torch.randn(16, 28, 50)
    
    cnn = BaselineCNN()
    lstm = BaselineLSTM()
    transformer = TimeSeriesTransformer()
    
    print("CNN output shape:", cnn(dummy_input).shape)
    print("LSTM output shape:", lstm(dummy_input).shape)
    print("Transformer output shape:", transformer(dummy_input).shape)