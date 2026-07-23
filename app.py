import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_local_data
from features import build_features
from news_scraper import fetch_economic_news
from sentiment import analyze_sentiment_with_llm
from explainer import generate_natural_language_explanation
from model import train_model, predict_today, FEATURE_COLS
from config import NEWS_LOOKBACK_DAYS

st.set_page_config(page_title="سیستم هوشمند پیش‌بینی قیمت طلا", layout="wide")
st.title("🏆 سامانه هوشمند پیش‌بینی قیمت طلا (LSTM + LLM)")

st.markdown("""
    <style>
    @import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazir-font@v30.1.0/dist/font-face.css');
    html, body, [data-testid="stSidebar"], [data-testid="stSidebarUserContent"], .main, p, h1, h2, h3, h4, h5, h6, span, div, label, li {
        font-family: 'Vazir', sans-serif !important;
        direction: rtl !important;
        text-align: right !important;
    }
    .rtl-container { direction: rtl !important; text-align: right !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {
        text-align: right !important;
        direction: ltr !important;
    }
    .stMarkdown p { line-height: 1.8 !important; }
    [data-testid="stDataFrame"] { direction: ltr !important; }
    [data-testid="stDataFrame"] th {
        font-family: 'Vazir', sans-serif !important;
        font-weight: 900 !important;
        color: #ffffff !important;
        background-color: #2e303e !important;
        text-align: center !important;
    }
    </style>
""", unsafe_allow_html=True)

st.subheader("پروژه پایانی متمایز - ترکیب دیتای سری زمانی قیمتی و تحلیل احساسات متنی اخبار")
st.markdown("---")


# ۱. بارگذاری قیمت + مهندسی ویژگی + اخبار/احساسات تاریخی (کش می‌شود تا هر رفرش صفحه دوباره کرال نکند)
@st.cache_data(ttl=3600)
def get_full_dataframe():
    df_raw = load_local_data(force_refresh=True)   # هر بار تا "دیروز" کرال می‌کند
    df_features = build_features(df_raw)
    news_df = fetch_economic_news(df_features.index, real_news_days=NEWS_LOOKBACK_DAYS)
    sentiment_df = analyze_sentiment_with_llm(news_df, real_news_days=NEWS_LOOKBACK_DAYS)

    full_df = df_features.copy()
    full_df['Headline'] = sentiment_df['Headline']
    full_df['is_real_news'] = sentiment_df['is_real_news']
    full_df['sentiment_score'] = sentiment_df['sentiment_score']
    return full_df


# ۲. آموزش مدل روی دیتای فعلی (کش جدا، چون آموزش سنگین‌تر از خواندن دیتاست)
@st.cache_resource(ttl=3600)
def get_trained_model(full_df):
    model, scaler_x, scaler_y = train_model(full_df)
    return model, scaler_x, scaler_y


# ۳. آخرین خبر واقعی "امروز" برای بخش تفسیر متنی (مستقل از دیتافریم قیمتی که به دیروز ختم می‌شود)


try:
    with st.spinner("در حال کرال کردن دیتا، آموزش مدل و آماده‌سازی تحلیل..."):
        full_df = get_full_dataframe()
        model, scaler_x, scaler_y = get_trained_model(full_df)
        predicted_price, predicted_date = predict_today(model, scaler_x, scaler_y, full_df, feature_cols=FEATURE_COLS)
    latest_row = full_df.iloc[-1]      # آخرین روز موجود = دیروز
    prev_row = full_df.iloc[-2]
    current_price = float(latest_row['Close'])
    today_headline = latest_row['Headline']
    today_sentiment = int(latest_row['sentiment_score'])

    # ۴. سایدبار
    st.sidebar.header("⚙️ وضعیت سیستم و ویژگی‌ها")
    st.sidebar.success("مدل LSTM پایتورچ: آموزش دید")
    st.sidebar.info(f"آخرین قیمت موجود مربوط به: {full_df.index[-1].date()}")
    st.sidebar.info(f"تاریخ پیش‌بینی: {predicted_date.date()}")
    st.sidebar.write("---")
    st.sidebar.markdown("**ویژگی‌های مهندسی شده:**")
    for col in FEATURE_COLS:
        st.sidebar.markdown(f"- `{col}`")

    # ۵. کارت‌های شاخص
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label=f"آخرین قیمت طلا ({full_df.index[-1].date()})",
                   value=f"${current_price:.2f}", delta=f"{latest_row['daily_return']*100:.2f}%")
    with col2:
        st.metric(label=f"قیمت پیش‌بینی‌شده ({predicted_date.date()})",
                   value=f"${predicted_price:.2f}", delta=f"{(predicted_price-current_price):.2f} دلار")
    with col3:
        st.metric(label="امتیاز احساسات خبر امروز", value=f"{today_sentiment} / 10")
    with col4:
        vol_delta = float(latest_row['Volume'] - prev_row['Volume'])
        st.metric(label="حجم معاملات دیروز", value=int(latest_row['Volume']), delta=f"{vol_delta:,.0f}")

    st.markdown("---")

    # ۶. نمودار + تفسیر هوشمند
    main_col1, main_col2 = st.columns([3, 2])

    with main_col1:
        st.subheader("📈 نمودار ارزیابی و ترند قیمت طلا")
        plot_path = os.path.join(os.path.dirname(__file__), 'data', 'prediction_plot.png')
        if os.path.exists(plot_path):
            st.image(plot_path, caption="نمودار ارزیابی مدل LSTM روی داده‌های تست")
        else:
            st.line_chart(full_df[['Close', 'rolling_mean_30']].tail(200))

    with main_col2:
        st.subheader("🤖 مفسر هوشمند به زبان طبیعی (XAI)")
        st.markdown("---")

        explanation = generate_natural_language_explanation(
            predicted_price=predicted_price,
            current_price=current_price,
            latest_news=today_headline,
            sentiment_score=today_sentiment
        )
        st.markdown(explanation, unsafe_allow_html=True)

    # ۷. جدول دیتابیس
    st.markdown("---")
    st.markdown('<div class="rtl-container"><h3>📋 دیتابیس نهایی ترکیب شده (۵ ردیف آخر)</h3></div>', unsafe_allow_html=True)

    latest_df_display = full_df.tail(5).copy().reset_index()
    if 'Date' not in latest_df_display.columns:
        latest_df_display.rename(columns={latest_df_display.columns[0]: 'Date'}, inplace=True)
    latest_df_display['Date'] = latest_df_display['Date'].astype(str)

    st.markdown("#### 📊 بخش اول: داده‌های فنی و قیمتی")
    st.dataframe(
        latest_df_display[['Date', 'Close', 'Open', 'High', 'Low', 'Volume']],
        width="stretch", hide_index=True,
        column_config={
            "Date": st.column_config.TextColumn("تاریخ معاملاتی"),
            "Close": st.column_config.NumberColumn("قیمت پایانی", format="$%.2f"),
            "Open": st.column_config.NumberColumn("قیمت بازشدن", format="$%.2f"),
            "High": st.column_config.NumberColumn("بالاترین قیمت", format="$%.2f"),
            "Low": st.column_config.NumberColumn("پایین‌ترین قیمت", format="$%.2f"),
            "Volume": st.column_config.NumberColumn("حجم معاملات", format="%d"),
        }
    )

    st.markdown("#### 🧠 بخش دوم: داده‌های تحلیلی و احساسات اخبار (تاریخی)")
    st.dataframe(
        latest_df_display[['Headline', 'sentiment_score', 'rolling_mean_30', 'daily_return']],
        width="stretch", hide_index=True,
        column_config={
            "Headline": st.column_config.TextColumn("تیتر خبر"),
            "sentiment_score": st.column_config.ProgressColumn("امتیاز احساسات", min_value=0, max_value=10, format="%d"),
            "rolling_mean_30": st.column_config.NumberColumn("میانگین ۳۰ روزه", format="$%.2f"),
            "daily_return": st.column_config.NumberColumn("بازدهی روزانه", format="%.4f"),
        }
    )

except Exception as e:
    st.error(f"یک خطا در بالا آمدن داشبورد رخ داد: {e}")
    st.info("لطفاً مطمئن شوید گام‌های قبلی را به درستی اجرا کرده‌اید.")