import os
import pandas as pd
import yfinance as yf
from config import DATA_START_DATE, DATA_END_DATE

def download_gold_data(start_date=DATA_START_DATE, end_date=DATA_END_DATE):
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    output_path = os.path.join(project_root, "data", "gold_data.csv")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"در حال دانلود دیتای طلا از {start_date} تا {end_date} (exclusive)...")

    gold_ticker = "GC=F"
    data = yf.download(gold_ticker, start=start_date, end=end_date)

    if data.empty:
        raise ValueError("خطا در دانلود دیتا.")

    data.to_csv(output_path)
    print(f"دیتا در مسیر زیر ذخیره شد (آخرین روز: {data.index[-1].date()}):\n{output_path}")
    return data

def load_local_data(force_refresh=True):
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    file_path = os.path.join(project_root, "data", "gold_data.csv")

    if force_refresh or not os.path.exists(file_path):
        download_gold_data()

    df = pd.read_csv(file_path, skiprows=[1, 2], index_col=0, parse_dates=True)
    df.columns = [col.strip() for col in df.columns]
    df = df.apply(pd.to_numeric, errors='coerce')
    return df