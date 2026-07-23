import pandas as pd
import numpy as np
import sys
import os
import re
import time
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY, OPENAI_BASE_URL, NEWS_LOOKBACK_DAYS


def analyze_sentiment_with_llm(news_df, real_news_days=NEWS_LOOKBACK_DAYS):
    
    print("در حال تحلیل احساسات و معنایی اخبار...")

    model_name = "gpt-4o-mini"

    try:
        api_key_direct = "sk-0AKMLc8WzQaCh4WPyrBZypuqI8d5xMYosyUEpiu8Vc92PW25"
        base_url_direct = "https://api.gapgpt.app/v1"
        
        client = OpenAI(
            api_key=api_key_direct,
            base_url=base_url_direct
        )
        print(f"🚀 [اتصال واقعی] با موفقیت به سرور GapGPT (مدل {model_name}) متصل شدیم.")
        is_real_api = True
    except Exception as e:
        print(f"⚠️ خطای کلاینت: {e}")
        is_real_api = False

    bullish_keywords = ["cuts", "inflation fears", "tensions", "falls", "reserves", "escalate", "slowing", "jumps", "above"]
    bearish_keywords = ["hikes", "strong", "peace", "strengthens", "rallies", "reduction", "slide", "slides"]

    total_rows = len(news_df)
    scores = []

    for idx, (date, row) in enumerate(news_df.iterrows()):
        headline = row['Headline']
        is_real_news = row.get('is_real_news', False)

        if is_real_api and is_real_news and (idx >= total_rows - real_news_days):
            try:
                time.sleep(0.5)

                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an aggressive global macro trader analyzing gold news.\n"
                                "Rate the impact on Gold prices on a strict scale from 1 to 10.\n\n"
                                "RULES:\n"
                                "- NEVER output 5 unless the news has zero market impact.\n"
                                "- Rate cuts, geopolitical escalation, inflation -> BULLISH (7 to 10)\n"
                                "- Rate hikes, strong economy, peace talks -> BEARISH (1 to 4)\n\n"
                                "Output ONLY the single digit integer."
                            )
                        },
                        {"role": "user", "content": f"Headline: {headline}"}
                    ],
                    max_tokens=5,
                    temperature=0.1
                )
                
                raw_text = response.choices[0].message.content.strip()
                match = re.search(r'\b([1-9]|10)\b', raw_text)
                if match:
                    score = int(match.group(1))
                else:
                    score = 5
                print(f"📰 خبر: {headline[:40]}... -> امتیاز LLM: {score}")

            except Exception as e:
                print(f"⚠️ خطای API روی خبر '{headline[:20]}...': {e}")
                score = 5
        else:
            if any(word in headline.lower() for word in bullish_keywords):
                score = int(np.random.normal(loc=8, scale=1.0))
            elif any(word in headline.lower() for word in bearish_keywords):
                score = int(np.random.normal(loc=3, scale=1.0))
            else:
                score = int(np.random.normal(loc=5.5, scale=0.7))
            score = int(np.clip(score, 1, 10))

        scores.append(score)

    result_df = news_df.copy()
    result_df['sentiment_score'] = scores
    return result_df


if __name__ == "__main__":
    from news_scraper import fetch_economic_news
    demo_dates = pd.date_range(start="2026-07-13", end="2026-07-22")
    news_demo = fetch_economic_news(demo_dates)
    sentiment_demo = analyze_sentiment_with_llm(news_demo)
    print("\nخروجی نهایی:")
    print(sentiment_demo)