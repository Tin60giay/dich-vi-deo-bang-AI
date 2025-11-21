import os
import torch
from transformers import pipeline

# --- CẤU HÌNH ---
INPUT_TEXT_FILE = "data/content_04.txt"     # File text tiếng Anh (đầu vào)
OUTPUT_NOUNS_FILE = "data/proper_nouns_04.txt"  # File tên riêng (đầu ra)

def extract_ner():
    print("Bat dau qua trinh tim ten rieng (NER)...")
    
    if not os.path.exists(INPUT_TEXT_FILE):
        print(f"!!! LOI: Khong tim thay file {INPUT_TEXT_FILE}!")
        print("Ban can chay file '1_run_asr.py' truoc.")
        return

    with open(INPUT_TEXT_FILE, "r", encoding="utf-8") as f:
        full_text = f.read()
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Dang tai model NER (dslim/bert-base-NER) ve {device}...")
    ner_pipeline = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        device=device,
        grouped_entities=True
    )
    
    print("Dang quet van ban...")
    ner_results = ner_pipeline(full_text)
    
    found_nouns = set()
    for entity in ner_results:
        word = entity['word'].strip()
        if len(word) > 1 and "#" not in word:
            found_nouns.add(word)

    if not found_nouns:
        print("Khong tim thay ten rieng nao.")
        return
        
    print(f"\nTim thay {len(found_nouns)} ten rieng (chua loc):")
    with open(OUTPUT_NOUNS_FILE, "w", encoding="utf-8") as f:
        for noun in sorted(list(found_nouns), key=len, reverse=True):
            print(f"  > {noun}")
            f.write(f"{noun}\n")
            
    print(f"\n✅ HOAN THANH NER! Da luu danh sach vao: {OUTPUT_NOUNS_FILE}")
    print("➡️ BUOC TIEP THEO: Mo file do ra, 'duyet' (them/xoa) ten rieng!")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    extract_ner()