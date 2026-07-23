import os
import re

def read_file_with_fallback(file_path):
    # لیست انکودینگ‌های رایج برای جلوگیری از خطای Decode
    encodings = ['utf-8', 'cp1256', 'utf-8-sig', 'iso-8859-1', 'gbk']
    for enc in encodings:
        try:
            with open(file_path, 'r', encoding=enc) as f:
                return f.read(), enc
        except (UnicodeDecodeError, Exception):
            continue
    return None, None

def remove_comments_from_file(file_path):
    content, used_encoding = read_file_with_fallback(file_path)
    
    if content is None:
        print(f"⚠️ خواندن فایل {file_path} با انکودینگ‌های مختلف ناموفق بود.")
        return

    # ۱. پاک کردن کامنت‌های چندخطی (Docstrings)
    content = re.sub(r'\"\"\"[\s\S]*?\"\"\"|\'\'\'[\s\S]*?\'\'\'', '', content)
    
    # ۲. پاک کردن کامنت‌های تک‌خطی (#)
    lines = content.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('#'):
            continue
        
        if '#' in line:
            line = re.sub(r'#.*$', '', line)
            
        cleaned_lines.append(line)

    # بازنویسی فایل با همان انکودینگی که خوانده شده بود
    with open(file_path, 'w', encoding=used_encoding) as f:
        f.write('\n'.join(cleaned_lines))
        
    print(f"🧹 کامنت‌های فایل {os.path.basename(file_path)} با موفقیت پاک شد.")

# پیمایش تمام پوشه‌ها و فایل‌های پروژه
project_dir = os.path.dirname(os.path.abspath(__file__))

for root, dirs, files in os.walk(project_dir):
    for file in files:
        if file.endswith('.py') and file != 'a.py':
            file_path = os.path.join(root, file)
            remove_comments_from_file(file_path)

print("\n✅ عملیات پاک‌سازی کامنت‌ها به پایان رسید!")