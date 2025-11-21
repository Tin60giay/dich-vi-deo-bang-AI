import os
import json
import time
import google.generativeai as genai

# --- CẤU HÌNH ---
INPUT_JSON_PATH = "data/asr_chunks_01.json"
NOUNS_LIST_PATH = "data/proper_nouns_01.txt"
# [CHANGE] Đổi tên file output v2
OUTPUT_JSON_PATH = "data/subtitles_vi_01.json"

# ========================================
# !!!!! DÁN API KEY CỦA BẠN VÀO ĐÂY !!!!!
# ========================================
GEMINI_API_KEY = "AIzaSyAFm9Y0avhjhYsG18qY7m_C2N557l3m23M"
# ========================================

BATCH_SIZE = 10

def load_proper_nouns(filepath=NOUNS_LIST_PATH):
    """Tải danh sách tên riêng cần bảo vệ"""
    if not os.path.exists(filepath):
        print(f"!!! CANH BAO: Khong tim thay file {filepath}. Su dung list trong.")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        nouns = [line.strip() for line in f if line.strip()]
    print(f"Da tai {len(nouns)} ten rieng tu file.")
    return nouns

# [ADD] --- BỘ LỌC LỚP 1 (LỌC BÊN TRONG) ---
def clean_internal_repetitions(text):
    """
    Lọc các câu bị lặp lại LIÊN TIẾP bên trong một chuỗi text.
    Ví dụ: "Câu A. Câu B. Câu B. Câu C." -> "Câu A. Câu B. Câu C."
    """
    # Tách text thành các câu dựa trên dấu chấm.
    # Thêm dấu chấm ở cuối để đảm bảo câu cuối cùng được xử lý
    if not text.endswith('.'):
        text += '.'
        
    sentences = text.split('.')
    
    if len(sentences) <= 1:
        return text.strip() # Không có gì để lọc

    cleaned_sentences = []
    last_sentence_trimmed = None

    for sentence in sentences:
        current_sentence_trimmed = sentence.strip().lower()

        # Bỏ qua nếu câu rỗng (ví dụ: "...")
        if not current_sentence_trimmed:
            continue

        # Chỉ thêm câu này nếu nó KHÁC với câu ngay trước đó
        if current_sentence_trimmed != last_sentence_trimmed:
            cleaned_sentences.append(sentence.strip()) # Thêm câu gốc (chưa lower)
            
        last_sentence_trimmed = current_sentence_trimmed

    # Ghép các câu đã lọc lại, thêm dấu chấm và khoảng trắng
    return ". ".join(cleaned_sentences).strip()
# [ADD] --- KẾT THÚC BỘ LỌC LỚP 1 ---


def translate_batch_with_gemini(chunks_batch, proper_nouns, model):
    """
    Dịch 1 batch chunks bằng Gemini API
    """
    # ... (Hàm này giữ nguyên, không thay đổi) ...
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

# [COPY VÀ THAY THẾ TOÀN BỘ HÀM NÀY]
def run_translation():
    """Logic dịch chính"""
    # 1. Kiểm tra API key
    if GEMINI_API_KEY == "PUTTTTTTTTTTTTTTTTTTTTTTT":
        print("="*60)
        print("!!! LOI: BAN CHUA DAN API KEY VAO FILE !!!")
        print("Vao dong 14, thay 'PUTTTTTTTTTTTTTTTTTTTTTTT' bang API key cua ban")
        print("Lay API key mien phi tai: https://makersuite.google.com/app/apikey")
        print("="*60)
        return
    
    # 2. Tải nguyên liệu
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"!!! LOI: Khong tim thay file {INPUT_JSON_PATH}!")
        print("Ban phai chay '1_run_asr.py' truoc.")
        return
    
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    proper_nouns = load_proper_nouns()
    
    # [UPGRADE v3] --- BƯỚC 2.5: BỘ LỌC 2 LỚP (NÂNG CẤP LOGIC ENDSWITH) ---
    print(f"\nDa tai tong cong {len(chunks)} chunks goc.")
    print("Bat dau chay bo loc 2 lop (loc ben trong & loc lien tiep v3)...")
    cleaned_chunks = []
    last_text_cleaned_lower = None # Dùng để so sánh giữa các chunk
    
    for chunk in chunks:
        current_text = chunk.get('text', '').strip()
        
        # Bỏ qua chunk rỗng
        if not current_text:
            continue
            
        # [LỚP 1] Lọc các câu lặp lại BÊN TRONG chunk này
        current_text_cleaned = clean_internal_repetitions(current_text)
        
        # Bỏ qua nếu sau khi lọc, chunk bị rỗng
        if not current_text_cleaned:
            continue
            
        # [LỚP 2 - NÂNG CẤP v3]
        current_text_cleaned_lower = current_text_cleaned.lower()
        is_duplicate = False

        if last_text_cleaned_lower is not None:
            # Kiểm tra giống hệt (lọc B, B)
            if current_text_cleaned_lower == last_text_cleaned_lower:
                is_duplicate = True
                print(f"  -> [Lop 2 - Giong het] Da loc bo chunk: '{current_text_cleaned[:40]}...'")
            
            # Kiểm tra kết thúc bằng (lọc A+B, B)
            elif last_text_cleaned_lower.endswith(current_text_cleaned_lower):
                is_duplicate = True
                print(f"  -> [Lop 2 - Ket thuc bang] Da loc bo chunk: '{current_text_cleaned[:40]}...'")

        if is_duplicate:
            continue
            
        # Nếu vượt qua cả 2 bộ lọc, cập nhật text của chunk và thêm vào list
        chunk['text'] = current_text_cleaned # Ghi đè text cũ bằng text đã dọn dẹp
        cleaned_chunks.append(chunk)
        last_text_cleaned_lower = current_text_cleaned_lower
    
    print(f"Sau khi loc bo, con lai {len(cleaned_chunks)} chunks de dich.")
    # [UPGRADE v3] --- KẾT THÚC NÂNG CẤP ---

    # 3. Khởi tạo Gemini API
    print("\nDang ket noi den Gemini API...")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-2.0-flash-exp')  # Model mới nhất, nhanh nhất
    
    # 4. Dịch theo batch
    subtitle_data = []
    
    # [CHANGE] Sử dụng list "cleaned_chunks" đã được lọc
    total_batches = (len(cleaned_chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"\n=== BAT DAU DICH {len(cleaned_chunks)} CHUNKS (chia {total_batches} batch) ===")
    
    for i in range(0, len(cleaned_chunks), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch_chunks = cleaned_chunks[i:i+BATCH_SIZE]
        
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
        
        # Delay để tránh rate limit (Gemini free: 15 requests/phút)
        if batch_num < total_batches:
            time.sleep(7)  # Đợi 7s giữa các batch
    
    # 5. Lưu kết quả
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(subtitle_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ HOAN THANH DICH!")
    print(f"  > Tong chunks goc: {len(chunks)}")
    print(f"  > Da dich (sau khi loc): {len(subtitle_data)}")
    print(f"  > Luu vao: {OUTPUT_JSON_PATH}")
    print(f"{'='*60}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    run_translation()