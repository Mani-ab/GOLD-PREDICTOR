import pandas as pd

def generate_natural_language_explanation(predicted_price, current_price, latest_news, sentiment_score):
    
    price_diff = predicted_price - current_price
    direction = "صعودی" if price_diff > 0 else "نزولی"
    percentage = (abs(price_diff) / current_price) * 100
    
    if sentiment_score >= 6:
        fundamental_view = "سیگنال‌های فاندامنتال ناشی از اخبار اقتصادی مثبت و حامی رشد قیمت طلا هستند."
    elif sentiment_score <= 4:
        fundamental_view = "فشار فاندامنتال ناشی از اخبار بر بازار منفی بوده و پتانسیل کاهش قیمت را تقویت می‌کند."
    else:
        fundamental_view = "جو فاندامنتال حاکم بر اخبار، نسبتاً متوازن، خنثی و در انتظار کاتالیزورهای جدید حرکتی ارزیابی می‌شود."
        
    explanation = (
        f"
        f"* **روند پیش‌بینی شده برای روز معاملاتی آینده:** {direction}\n"
        f"* **میزان تغییرات احتمالی:** {percentage:.2f}% (معادل {abs(price_diff):.2f} دلار)\n\n"
        f"**تفسیر معنایی و فاندامنتال:**\n\n"
        f"آخرین خبر کلیدی رصد شده در بازار:\n"
        f'<div style="direction: ltr; text-align: left; background-color: 
        f"این خبر با کسب امتیاز احساسات **{sentiment_score} از ۱۰** نشان می‌دهد که {fundamental_view}\n\n"
        f"**نتیجه‌گیری مدل:**\n"
        f"مدل عمیق LSTM با ترکیب ترندهای تکنیکال ۳۰ روزه گذشته و همگرایی با امتیاز احساسات متنی فوق، "
        f"پیش‌بینی می‌کند که قیمت انس جهانی طلا به سمت محدوده **{predicted_price:.2f} دلار** حرکت کند. "
        f"این پیش‌بینی با توجه به پایداری میانگین متحرک صادر شده است."
    )
    return explanation
if __name__ == "__main__":
    test_report = generate_natural_language_explanation(
        predicted_price=4150.5, 
        current_price=4112.7, 
        latest_news="Geopolitical tensions escalate, driving investors to safe-haven assets.", 
        sentiment_score=9
    )
    print(test_report)