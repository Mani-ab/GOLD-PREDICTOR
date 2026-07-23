from config import NEWS_LOOKBACK_DAYS
import numpy as np
import requests
import pandas as pd
import xml.etree.ElementTree as ET




def get_real_live_news(n=NEWS_LOOKBACK_DAYS):
    
    print("🌐 در حال اتصال به وب و جمع‌آوری اخبار زنده اقتصادی...")
    url = "https://news.google.com/rss/search?q=gold+economy+OR+federal+reserve&hl=en-US&gl=US&ceid=US:en"

    real_headlines = []
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            root = ET.fromstring(response.content)
            for item in root.findall('./channel/item'):
                title = item.find('title').text
                real_headlines.append(title)
                if len(real_headlines) >= n:
                    break
            print("✅ اخبار واقعی با موفقیت از وب جمع‌آوری شد.")
        else:
            print("⚠️ خطا در دریافت اخبار وب. استفاده از داده‌های جایگزین.")
    except Exception as e:
        print(f"⚠️ خطای اتصال به اینترنت: {e}")

    return real_headlines


def fetch_economic_news(dates, real_news_days=NEWS_LOOKBACK_DAYS):
    
    bullish_headlines = ["Federal Reserve hints at interest rate cuts.", "Global inflation fears rise.", "Geopolitical tensions escalate."]
    bearish_headlines = ["Federal Reserve hikes interest rates.", "US labor market remains strong.", "US Dollar strengthens significantly."]
    neutral_headlines = ["Gold trading remains flat.", "Economic calendar remains quiet.", "Global markets stabilize."]

    news_data = []
    np.random.seed(42)

    for date in dates:
        news_type = np.random.choice(['bullish', 'bearish', 'neutral'], p=[0.35, 0.35, 0.30])
        headline = np.random.choice({
            'bullish': bullish_headlines, 'bearish': bearish_headlines, 'neutral': neutral_headlines
        }[news_type])
        news_data.append({'Date': date, 'Headline': headline, 'is_real_news': False})

    news_df = pd.DataFrame(news_data)
    news_df.set_index('Date', inplace=True)

    real_news = get_real_live_news(n=real_news_days)

    if real_news:
        real_news_ascending = list(reversed(real_news))
        latest_dates = news_df.index[-len(real_news_ascending):]

        for date, headline in zip(latest_dates, real_news_ascending):
            clean_title = headline.split(" - ")[0]
            news_df.at[date, 'Headline'] = clean_title
            news_df.at[date, 'is_real_news'] = True

    return news_df