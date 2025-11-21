import os
import torch
from transformers import pipeline, MBart50TokenizerFast
import re
import json

# --- CẤU HÌNH ---
INPUT_JSON_PATH = "data/asr_chunks_04.json"
NOUNS_LIST_PATH = "data/proper_nouns_04.txt"
OUTPUT_JSON_PATH = "data/subtitles_vi_04.json" # <-- Kịch bản cuối

# === CÁC HÀM XỬ LÝ (Copy 1:1 từ Test02.py) ===
def load_proper_nouns(filepath=NOUNS_LIST_PATH):
    if not os.path.exists(filepath):
        print(f"!!! CANH BAO: Khong tim thay file {filepath}. Su dung list trong.")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        nouns = [line.strip() for line in f if line.strip()]
    print(f"Da tai {len(nouns)} ten rieng tu file.")
    return sorted(nouns, key=len, reverse=True)

def protect_proper_nouns(text, nouns_list):
    placeholders = {}
    for idx, noun in enumerate(nouns_list):
        placeholder_key = f"__NOUN_{idx}__"
        regex_pattern = r'\b' + re.escape(noun) + r'\b'
        text = re.sub(regex_pattern, placeholder_key, text, flags=re.IGNORECASE)
        placeholders[placeholder_key] = noun
    return text, placeholders

def unprotect_proper_nouns(text, placeholders):
    for key, value in placeholders.items():
        text = re.sub(f"\\s*{key}\\s*", f" {value} ", text)
    return text.strip()

# === LOGIC DỊCH ===
def run_translation():
    # 1. Tải nguyên liệu
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"!!! LOI: Khong tim thay file {INPUT_JSON_PATH}! Ban phai chay '1_run_asr.py' truoc.")
        return
        
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
        
    PROPER_NOUNS_LIST = load_proper_nouns()

    # 2. Tải model Dịch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Su dung thiet bi {device}")
    print("Bat dau tai model Dich (mBART)...")
    translator_pipeline = pipeline(
        "translation",
        model="facebook/mbart-large-50-many-to-many-mmt",
        tokenizer=MBart50TokenizerFast.from_pretrained("facebook/mbart-large-50-many-to-many-mmt"),
        src_lang="en_XX",
        tgt_lang="vi_VN",
        device=device
    )

    # 3. Lặp và Dịch
    subtitle_data = []
    print("\n=== Bat dau DICH tung chunk (co bao ve NER) ===")
    for i, chunk in enumerate(chunks):
        try:
            start_time = chunk['timestamp'][0]
            end_time = chunk['timestamp'][1]
            text_en = chunk['text'].strip()
            
            if start_time is None or not text_en: 
                continue
            
            print(f"\n[Chunk {i+1}/{len(chunks)} | {start_time:.2f}s -> {end_time:.2f}s]")
            print(f"  > Tieng Anh: {text_en}")

            text_en_protected, placeholders = protect_proper_nouns(text_en, PROPER_NOUNS_LIST)
            translator_result = translator_pipeline(text_en_protected, max_length=1024)
            text_vi_protected = translator_result[0]["translation_text"]
            text_vi = unprotect_proper_nouns(text_vi_protected, placeholders)
            print(f"  > Tieng Viet: {text_vi}")
            
            # Đóng gói "sản phẩm" tiếng Việt + timing
            entry = {"start": start_time, "end": end_time, "text": text_vi}
            subtitle_data.append(entry)

        except Exception as e:
            print(f"*** LOI TAI CHUNK {i}: {e} ***")
            continue
    
    # 4. Lưu "Sản Phẩm"
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(subtitle_data, f, ensure_ascii=False, indent=2)

    print(f"\n==========================================")
    print(f"✅ HOAN THANH DICH! Da luu kich ban vao: {OUTPUT_JSON_PATH}")
    print(f"==========================================")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    run_translation()