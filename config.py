import os
from datetime import datetime, timedelta
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-0AKMLc8WzQaCh4WPyrBZypuqI8d5xMYosyUEpiu8Vc92PW25")
OPENAI_BASE_URL = "https://api.gapgpt.app/v1"


LSTM_SETTINGS = {
    "seq_length": 15,       
    "hidden_size": 64,
    "num_layers": 2,
    "batch_size": 16,       
    "epochs": 25,
    "lr": 0.0005            
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DATA_START_DATE = "2020-01-01"
DATA_END_DATE = datetime.today().strftime("%Y-%m-%d")

NEWS_LOOKBACK_DAYS = 10