import os
import json
import time
import google.generativeai as genai

INPUT_JSON_PATH = "data/asr_chunks_01.json"
NOUNS_LIST_PATH = "data/proper_nouns_01.txt"
OUTPUT_JSON_PATH = "data/subtitles_vi_01.json"


GEMINI_API_KEY = "DÁN GOOGLE API KEY VÀO ĐÂY"


BATCH_SIZE = 10

def load_proper_nouns(filepath=NOUNS_LIST_PATH):
    if not os.path.exists(filepath):
        print(f"!!! CANH BAO: Khong tim thay file {filepath}. Su dung list trong.")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        nouns = [line.strip() for line in f if line.strip()]
    print(f"Da tai {len(nouns)} ten rieng tu file.")
    return nouns

def clean_internal_repetitions(text):
    """
    Lọc các câu bị lặp lại LIÊN TIẾP bên trong một chuỗi text.
    Ví dụ: "Câu A. Câu B. Câu B. Câu C." -> "Câu A. Câu B. Câu C."
    """

    if not text.endswith('.'):
        text += '.'
        
    sentences = text.split('.')
    
    if len(sentences) <= 1:
        return text.strip() 

    cleaned_sentences = []
    last_sentence_trimmed = None

    for sentence in sentences:
        current_sentence_trimmed = sentence.strip().lower()

        if not current_sentence_trimmed:
            continue

        if current_sentence_trimmed != last_sentence_trimmed:
            cleaned_sentences.append(sentence.strip()) 
        last_sentence_trimmed = current_sentence_trimmed

    return ". ".join(cleaned_sentences).strip()


def translate_batch_with_gemini(chunks_batch, proper_nouns, model):

    nouns_str = ", ".join(proper_nouns) if proper_nouns else "không có"
    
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
                 6. Tự động kiểm tra nếu văn bản trong câu hoặc nhiều câu lặp lại nội dung thì xóa nó đi
                 VĂN BẢN CẦN DỊCH:
                 {input_text}
                 BẢN DỊCH TIẾNG VIỆT:"""

    try:
        response = model.generate_content(prompt) #Goi API
        translated_lines = response.text.strip().split('\n')
        results = []
        for line in translated_lines:
            line = line.strip()
            if not line or not line.startswith('['):
                continue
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
        return [{
            "start": chunk['timestamp'][0],
            "end": chunk['timestamp'][1],
            "text": chunk['text'] 
        } for chunk in chunks_batch if chunk['text'].strip()]

def run_translation():
    if GEMINI_API_KEY == "PUTTTTTTTTTTTTTTTTTTTTTTT":
        print("="*60)
        print("!!! LOI: BAN CHUA DAN API KEY VAO FILE !!!")
        print("Vao dong 14, thay 'PUTTTTTTTTTTTTTTTTTTTTTTT' bang API key cua ban")
        print("Lay API key mien phi tai: https://makersuite.google.com/app/apikey")
        print("="*60)
        return
    
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"!!! LOI: Khong tim thay file {INPUT_JSON_PATH}!")
        print("Ban phai chay '1_run_asr.py' truoc.")
        return
    
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    proper_nouns = load_proper_nouns()
    
    print(f"\nDa tai tong cong {len(chunks)} chunks goc.")
    print("Bat dau chay bo loc 2 lop (loc ben trong & loc lien tiep v3)...")
    cleaned_chunks = []
    last_text_cleaned_lower = None 
    
    for chunk in chunks:
        current_text = chunk.get('text', '').strip()
        
        if not current_text:
            continue
            
        current_text_cleaned = clean_internal_repetitions(current_text)
        
        if not current_text_cleaned:
            continue
            
        current_text_cleaned_lower = current_text_cleaned.lower()
        is_duplicate = False

        if last_text_cleaned_lower is not None:
            if current_text_cleaned_lower == last_text_cleaned_lower:
                is_duplicate = True
                print(f"  -> [Lop 2 - Giong het] Da loc bo chunk: '{current_text_cleaned[:40]}...'")
            
            elif last_text_cleaned_lower.endswith(current_text_cleaned_lower):
                is_duplicate = True
                print(f"  -> [Lop 2 - Ket thuc bang] Da loc bo chunk: '{current_text_cleaned[:40]}...'")

        if is_duplicate:
            continue
            
        chunk['text'] = current_text_cleaned
        cleaned_chunks.append(chunk)
        last_text_cleaned_lower = current_text_cleaned_lower
    
    print(f"Sau khi loc bo, con lai {len(cleaned_chunks)} chunks de dich.")

    print("\nDang ket noi den Gemini API...")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-2.0-flash-exp')  
    
    subtitle_data = []
    
    total_batches = (len(cleaned_chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f"\n=== BAT DAU DICH {len(cleaned_chunks)} CHUNKS (chia {total_batches} batch) ===")
    
    for i in range(0, len(cleaned_chunks), BATCH_SIZE):
        batch_num = i // BATCH_SIZE + 1
        batch_chunks = cleaned_chunks[i:i+BATCH_SIZE]
        
        valid_chunks = [c for c in batch_chunks if c.get('text', '').strip()]
        if not valid_chunks:
            continue
        
        print(f"\n[Batch {batch_num}/{total_batches}] Dang dich {len(valid_chunks)} chunks...")
        
        results = translate_batch_with_gemini(valid_chunks, proper_nouns, model)
        subtitle_data.extend(results)
        
        if results:
            print(f"  ✓ Vi du: '{results[0]['text'][:60]}...'")
        
        if batch_num < total_batches:
            time.sleep(7)  
    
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