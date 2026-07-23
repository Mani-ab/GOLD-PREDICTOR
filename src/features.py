import pandas as pd
import numpy as np

def build_features(df):
    
    feat_df = df.copy()
    
    feat_df = feat_df.ffill().bfill()
    
    feat_df['rolling_mean_30'] = feat_df['Close'].rolling(window=30).mean()
    feat_df['rolling_std_30'] = feat_df['Close'].rolling(window=30).std()
    
    feat_df['rolling_mean_7'] = feat_df['Close'].rolling(window=7).mean()
    
    feat_df['daily_return'] = feat_df['Close'].pct_change()
    
    feat_df['high_low_ratio'] = feat_df['High'] / feat_df['Low']
    feat_df['close_open_ratio'] = feat_df['Close'] / feat_df['Open']
    
    feat_df = feat_df.dropna().copy()    
    print(f"مهندسی ویژگی‌ها با موفقیت انجام شد. تعداد کل ویژگی‌ها: {feat_df.shape[1]}")
    return feat_df

if __name__ == "__main__":
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_path = os.path.join(project_root, "data", "gold_data.csv")
    
    if os.path.exists(data_path):
        raw_df = pd.read_csv(data_path, skiprows=[1, 2], index_col=0, parse_dates=True)
        raw_df.columns = [col.strip() for col in raw_df.columns]
        raw_df = raw_df.apply(pd.to_numeric, errors='coerce')
        
        final_features = build_features(raw_df)
        print(final_features[['Close', 'rolling_mean_30', 'daily_return']].tail())
    else:
        print("فایل دیتا پیدا نشد. ابتدا مطمئن شوید گام اول به درستی اجرا شده است.")