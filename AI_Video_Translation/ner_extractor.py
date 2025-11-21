import os
import torch
from transformers import pipeline

# --- CẤU HÌNH ---
INPUT_TEXT_FILE = "data/content_2.txt"     # File text tiếng Anh (đầu vào)
OUTPUT_NOUNS_FILE = "data/proper_nouns.txt"  # File tên riêng (đầu ra)

def extract_ner():
    print("Bat dau qua trinh tim ten rieng (NER)...")
    
    # 1. Kiểm tra file đầu vào
    if not os.path.exists(INPUT_TEXT_FILE):
        print(f"!!! LOI: Khong tim thay file {INPUT_TEXT_FILE}!")
        print("Ban can chay file 'Test02.py' it nhat mot lan de tao file nay.")
        return

    # 2. Đọc file text
    with open(INPUT_TEXT_FILE, "r", encoding="utf-8") as f:
        full_text = f.read()
    
    # 3. Tải "Chiến Binh" NER (dùng GPU nếu có)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Dang tai model NER (dslim/bert-base-NER) ve {device}...")
    ner_pipeline = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        device=device,
        grouped_entities=True # Quan trọng: Gộp ("City", "Skyline") -> ("City Skyline")
    )
    
    # 4. Quét toàn bộ văn bản
    print("Dang quet van ban (co a the mat vai phut)...")
    ner_results = ner_pipeline(full_text)
    
    # 5. Lọc kết quả
    found_nouns = set() # Dùng 'set' để tự động lọc trùng
    for entity in ner_results:
        word = entity['word'].strip()
        # Bỏ qua mấy "từ" rác mà NER hay nhả ra
        if len(word) > 1 and "#" not in word:
            found_nouns.add(word)

    # 6. Lưu ra file txt
    if not found_nouns:
        print("Khong tim thay ten rieng nao.")
        return
        
    print(f"\nTim thay {len(found_nouns)} ten rieng (chua loc):")
    with open(OUTPUT_NOUNS_FILE, "w", encoding="utf-8") as f:
        for noun in sorted(list(found_nouns), key=len, reverse=True):
            print(f"  > {noun}")
            f.write(f"{noun}\n")
            
    print(f"\n✅ HOAN THANH! Da luu danh sach vao: {OUTPUT_NOUNS_FILE}")
    print("➡️ BUOC TIEP THEO: Mo file do ra, xoa bot cac tu rac (nhu 'today') va them cac tu ban muon!")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    extract_ner()