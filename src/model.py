import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LSTM_SETTINGS
FEATURE_COLS = ['Close', 'Open', 'High', 'Low', 'rolling_mean_30', 'rolling_std_30', 'daily_return', 'sentiment_score']


class GoldLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=1):
        super(GoldLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


def create_sequences(data, target, seq_length=20):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(target[i + seq_length])
    return np.array(X), np.array(y)


def build_dataset(full_df, feature_cols=FEATURE_COLS, seq_length=None, train_ratio=0.8):
    seq_length = seq_length or LSTM_SETTINGS["seq_length"]

    df_copy = full_df.copy()
    df_copy['target_diff'] = df_copy['Close'].diff() 
    df_copy = df_copy.dropna()

    data_matrix = df_copy[feature_cols].values
    target_matrix = df_copy['target_diff'].values.reshape(-1, 1)

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler(feature_range=(-1, 1))

    scaled_data = scaler_x.fit_transform(data_matrix)
    scaled_target = scaler_y.fit_transform(target_matrix)

    split_row = int(len(scaled_data) * train_ratio)

    X_full, y_full = create_sequences(scaled_data, scaled_target, seq_length)

    X_train, y_train = X_full[:split_row], y_full[:split_row]
    X_test, y_test = X_full[split_row:], y_full[split_row:]

    return X_train, y_train, X_test, y_test, scaler_x, scaler_y
def train_model(full_df, feature_cols=FEATURE_COLS, save_plot=True):
    
    seq_length = LSTM_SETTINGS["seq_length"]
    X_train, y_train, X_test, y_test, scaler_x, scaler_y = build_dataset(full_df, feature_cols, seq_length)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                               batch_size=LSTM_SETTINGS["batch_size"], shuffle=False)

    model = GoldLSTM(
        input_size=len(feature_cols),
        hidden_size=LSTM_SETTINGS["hidden_size"],
        num_layers=LSTM_SETTINGS["num_layers"]
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_SETTINGS["lr"])

    print("در حال آموزش مدل LSTM...")
    model.train()
    for epoch in range(LSTM_SETTINGS["epochs"]):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{LSTM_SETTINGS['epochs']}, Loss: {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        predictions_diff_scaled = model(X_test_t).numpy()

    pred_diffs = scaler_y.inverse_transform(predictions_diff_scaled).flatten()
    actual_diffs = scaler_y.inverse_transform(y_test).flatten()

    test_indices = full_df.index[-len(actual_diffs):]
    
    prev_prices = full_df['Close'].shift(1).loc[test_indices].values
    
    actual_prices = prev_prices + actual_diffs
    predicted_prices = prev_prices + pred_diffs

    print("ارزیابی مدل با موفقیت انجام شد.")

    if save_plot:
        plt.figure(figsize=(12, 6))
        plt.plot(test_indices, actual_prices, label='Actual Gold Price', color='gold', linewidth=2)
        plt.plot(test_indices, predicted_prices, label='LSTM Predicted Price', color='red', linestyle='--')
        plt.title('Gold Price Prediction: LSTM vs Actual (Includes Sentiment)')
        plt.xlabel('Date')
        plt.ylabel('Price (USD)')
        plt.legend()
        plt.grid(True)

        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        plt.savefig(os.path.join(project_root, 'data', 'prediction_plot.png'))
        plt.close()
        print("نمودار اصلاح‌شده پیش‌بینی قیمت در پوشه data ذخیره شد.")

    return model, scaler_x, scaler_y


def predict_today(model, scaler_x, scaler_y, full_df, feature_cols=FEATURE_COLS, seq_length=None):
    seq_length = seq_length or LSTM_SETTINGS["seq_length"]
    last_window = full_df[feature_cols].values[-seq_length:]
    scaled_window = scaler_x.transform(last_window)
    x_input = torch.tensor(scaled_window, dtype=torch.float32).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        pred_diff_scaled = model(x_input).numpy()

    predicted_diff = float(scaler_y.inverse_transform(pred_diff_scaled)[0][0])
    
    last_price = float(full_df['Close'].iloc[-1])
    predicted_price = last_price + predicted_diff
    
    last_date = full_df.index[-1]
    predicted_date = last_date + pd.Timedelta(days=1)

    print(f"آخرین قیمت واقعی ({last_date.date()}): {last_price:.2f} دلار")
    print(f"تغییر پیش‌بینی‌شده: {predicted_diff:+.2f} دلار")
    print(f"پیش‌بینی نهایی برای ({predicted_date.date()}): {predicted_price:.2f} دلار")
    
    return predicted_price, predicted_date

def train_and_evaluate():
    
    from data_loader import load_local_data
    from features import build_features
    from news_scraper import fetch_economic_news
    from sentiment import analyze_sentiment_with_llm

    raw_df = load_local_data()
    price_features = build_features(raw_df)

    news_df = fetch_economic_news(price_features.index)
    sentiment_df = analyze_sentiment_with_llm(news_df)

    full_df = price_features.copy()
    full_df['sentiment_score'] = sentiment_df['sentiment_score']
    full_df = full_df.ffill().bfill()

    model, scaler_x, scaler_y = train_model(full_df)
    predicted_price, predicted_date = predict_today(model, scaler_x, scaler_y, full_df)

    print(f"\n💰 پیش‌بینی قیمت طلا برای {predicted_date.date()}: {predicted_price:.2f} دلار")


if __name__ == "__main__":
    train_and_evaluate()