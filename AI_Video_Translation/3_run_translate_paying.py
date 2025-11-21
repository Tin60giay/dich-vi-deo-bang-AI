import os
import json
import time
import vertexai  # <-- THAY ĐỔI: Thư viện mới
from vertexai.generative_models import GenerativeModel # <-- THAY ĐỔI

# --- CẤU HÌNH ---
INPUT_JSON_PATH = "data/asr_chunks_01.json"
NOUNS_LIST_PATH = "data/proper_nouns_01.txt"
OUTPUT_JSON_PATH = "data/subtitles_vi_01_vertex.json" # Đổi tên file output

# --- CẤU HÌNH VERTEX AI (DÙNG 300$ TÍN DỤNG) ---
PROJECT_ID = "fourth-memento-475114-u0"  # Lấy từ Google Cloud Console của bạn
LOCATION = "us-central1"               # Khu vực API, có thể đổi

# ========================================
# !!!!! KHÔNG CẦN API KEY NỮA !!!!!
# ========================================

# Số chunks dịch mỗi lần gọi API (để tránh quá dài)
BATCH_SIZE = 10  # Có thể tăng lên 20-30 nếu muốn

def load_proper_nouns(filepath=NOUNS_LIST_PATH):
    """Tải danh sách tên riêng cần bảo vệ"""
    if not os.path.exists(filepath):
        print(f"!!! CANH BAO: Khong tim thay file {filepath}. Su dung list trong.")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        nouns = [line.strip() for line in f if line.strip()]
    print(f"Da tai {len(nouns)} ten rieng tu file.")
    return nouns

def translate_batch_with_gemini(chunks_batch, proper_nouns, model):
    """
    Dịch 1 batch chunks bằng Gemini API
    (Hàm này giữ nguyên, chỉ thay đổi cách gọi 'model')
    """
    # Chuẩn bị prompt
    nouns_str = ", ".join(proper_nouns) if proper_nouns else "không có"
    
    # Tạo text có đánh số để dễ parse
    numbered_texts = []
    for i, chunk in enumerate(chunks_batch):
        text = chunk['text'].strip()
        if text:
            numbered_texts.append(f"[{i}] {text}")
    
    if not numbered_texts:
        return []
    
    input_text = "\n".join(numbered_texts)
    
    prompt = f"""Bạn là chuyên gia dịch thuật tiếng Anh sang tiếng Việt.

NHIỆM VỤ: Dịch các câu tiếng Anh sau sang tiếng Việt TỰ NHIÊN, TRÔI CHẢY.

CÁC TÊN RIÊNG CẦN GIỮ NGUYÊN: {nouns_str}

YÊU CẦU:
1. Dịch sát nghĩa nhưng tự nhiên, không dịch máy móc
2. Giữ nguyên các tên riêng đã cho (tên người, địa danh, thương hiệu...)
3. Giữ ĐÚNG số thứ tự [0], [1], [2]... ở đầu mỗi dòng
4. MỖI DÒNG chỉ chứa: [số] + bản dịch tiếng Việt
5. KHÔNG thêm giải thích, ghi chú hay văn bản nào khác

VĂN BẢN CẦN DỊCH:
{input_text}

BẢN DỊCH TIẾNG VIỆT:"""

    try:
        # Gọi API
        response = model.generate_content(prompt)
        
        # Parse kết quả
        translated_lines = response.text.strip().split('\n')
        results = []
        
        for line in translated_lines:
            line = line.strip()
            if not line or not line.startswith('['):
                continue
            
            # Parse [số] text
            try:
                idx_end = line.index(']')
                idx = int(line[1:idx_end])
                text_vi = line[idx_end+1:].strip()
                
                if idx < len(chunks_batch):
                    results.append({
                        "start": chunks_batch[idx]['timestamp'][0],
                        "end": chunks_batch[idx]['timestamp'][1],
                        "text": text_vi
                    })
            except (ValueError, IndexError):
                continue
        
        return results
        
    except Exception as e:
        print(f"*** LOI KHI GOI API: {e} ***")
        # Fallback: trả về text gốc nếu lỗi
        return [{
            "start": chunk['timestamp'][0],
            "end": chunk['timestamp'][1],
            "text": chunk['text']  # Giữ nguyên tiếng Anh
        } for chunk in chunks_batch if chunk['text'].strip()]

def run_translation():
    """Logic dịch chính"""
    
    # 1. Tải nguyên liệu
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"!!! LOI: Khong tim thay file {INPUT_JSON_PATH}!")
        print("Ban phai chay '1_run_asr.py' truoc.")
        return
    
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    proper_nouns = load_proper_nouns()
    
    # 3. Khởi tạo Vertex AI API <-- THAY ĐỔI
    print("\nDang ket noi den Vertex AI API...")
    try:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
        # Sử dụng model flash mới nhất của Vertex AI
        model = GenerativeModel("gemini-2.0-flash") 
    except Exception as e:
        print(f"!!! LOI KHI KHOI TAO VERTEX AI: {e}")
        print("Ban da chay 'gcloud auth application-default login' chua?")
        return
    
    # 4. Dịch theo batch
    subtitle_data = []
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"\n=== BAT DAU DICH {len(chunks)} CHUNKS (chia {total_batches} batch) ===")
    
    for i in range(0, len(chunks), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch_chunks = chunks[i:i+BATCH_SIZE]
        
        # Lọc chunks rỗng
        valid_chunks = [c for c in batch_chunks if c.get('text', '').strip()]
        if not valid_chunks:
            continue
        
        print(f"\n[Batch {batch_num}/{total_batches}] Dang dich {len(valid_chunks)} chunks...")
        
        # Gọi API
        results = translate_batch_with_gemini(valid_chunks, proper_nouns, model)
        subtitle_data.extend(results)
        
        # In preview
        if results:
            print(f"  ✓ Vi du: '{results[0]['text'][:60]}...'")
        time.sleep(4)
        
        # Delay để tránh rate limit (Gemini free: 15 requests/phút)
        # <-- XÓA BỎ time.sleep(0.5)
        # Vertex AI có hạn mức cao hơn, không cần sleep
    
    # 5. Lưu kết quả
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(subtitle_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ HOAN THANH DICH!")
    print(f"  > Tong chunks: {len(chunks)}")
    print(f"  > Da dich: {len(subtitle_data)} chunks")
    print(f"  > Luu vao: {OUTPUT_JSON_PATH}")
    print(f"{'='*60}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    run_translation()