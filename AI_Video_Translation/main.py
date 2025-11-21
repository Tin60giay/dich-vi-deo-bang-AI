import os
import torch
import librosa
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip # ✅ NÂNG CẤP
from transformers import pipeline, MBart50TokenizerFast
import soundfile as sf
import edge_tts
import asyncio
import re
import pyrubberband as rb

# --- CÁC HẰNG SỐ (Giữ nguyên) ---
VIDEO_PATH = "videos/Test_2.mp4"
OUT_PATH = "audios/temp_audio_2.wav"
AUDIO_VI_PATH = "audios/audio_vi_2.wav" # (File này giờ không dùng nữa)
FINAL_VIDEO_PATH = "outputs/final_video_2_TIMING.mp4" # Đặt tên mới

# --- DANH SÁCH TÊN RIÊNG (Giữ nguyên) ---


def load_proper_nouns(filepath="data/proper_nouns.txt"):
    """Đọc file proper_nouns.txt và trả về một list"""
    if not os.path.exists(filepath):
        print(f"!!! CANH BAO: Khong tim thay file {filepath}. Su dung list trong.")
        return []
        
    with open(filepath, "r", encoding="utf-8") as f:
        # Đọc file, xóa khoảng trắng, bỏ qua dòng trống
        nouns = [line.strip() for line in f if line.strip()]
    
    print(f"Da tai {len(nouns)} ten rieng tu file.")
    # Sắp xếp để "City Skylines 2" được xử lý trước "City"
    return sorted(nouns, key=len, reverse=True)


PROPER_NOUNS_LIST = load_proper_nouns()



# === HÀM BẢO VỆ TÊN RIÊNG (THÊM MỚI) ===
def protect_proper_nouns(text, nouns_list):
    """Thay thế tên riêng bằng placeholder (Bản "khôn" hơn)"""
    placeholders = {}
    
    # Chúng ta đã sort list lúc load_proper_nouns() rồi
    # nên không cần sort lại ở đây
    
    for idx, noun in enumerate(nouns_list):
        placeholder_key = f"__NOUN_{idx}__"
        
        # ✅ "THẦN CHÚ" SỬA LỖI 'started': \b (Word Boundary)
        # Regex này có nghĩa là: "Tìm 'noun' NẾU nó là MỘT TỪ HOÀN CHỈNH"
        regex_pattern = r'\b' + re.escape(noun) + r'\b'
        
        # Dùng IGNORECASE để bắt cả "TED" và "ted"
        text = re.sub(regex_pattern, placeholder_key, text, flags=re.IGNORECASE)
        placeholders[placeholder_key] = noun
            
    return text, placeholders

def unprotect_proper_nouns(text, placeholders):
    """"Trả" lại tên riêng vào bản dịch"""
    for key, value in placeholders.items():
        # mBART có thể thêm khoảng trắng, ta dùng regex \s* để linh hoạt
        text = re.sub(f"\\s*{key}\\s*", f" {value} ", text)
    return text.strip() # Xóa khoảng trắng thừa


# === LOGIC CHÍNH (ĐƯA VÀO ASYNC) ===
async def main_dubbing_pipeline():
    # --- BƯỚC 1: TÁCH ÂM (Giữ nguyên) ---
    print(f"Bat dau xu ly file: {VIDEO_PATH}")
    if not os.path.exists(OUT_PATH): # ✅ Tối ưu: Chỉ tách nếu file chưa có
        video_clip = VideoFileClip(VIDEO_PATH)
        print(f"Dang tach am thanh, luu vao file: {OUT_PATH}")
        video_clip.audio.write_audiofile(OUT_PATH, codec='pcm_s16le')
        video_clip.close()
        print("---Tach am thanh xong---")
    else:
        print(f"Da tim thay file audio tam: {OUT_PATH}")

    # --- BƯỚC 2: NHẬN DIỆN (ASR) - ✅ NÂNG CẤP LẤY TIMESTAMP ---
    print("\nBat dau nhan dien giong noi...")
    device = "cuda:0" 
    print(f"Su dung thiet bi {device}")

    print("Dang tai model ASR (Whisper)...")
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-base",
        device=device
    )

    print("Dang doc file audio...")
    audio_array, sampling_rate = librosa.load(OUT_PATH, sr=16000)

    print("Model ASR da tai xong. Bat dau phien am (lay timestamp)...")
    transcription_result = asr_pipeline(
        {"array": audio_array, "sampling_rate": sampling_rate},
        chunk_length_s=30,
        batch_size=8,
        return_timestamps=True  # ✅ NÂNG CẤP: Đây là "chân lý" về timing
    )
    
    chunks = transcription_result["chunks"]
    print(f"---Nhan dien giong noi xong. Tim thay {len(chunks)} doan.---")
    
    # Ghi lại nội dung gốc (vẫn hữu ích)
    original_text = " ".join([chunk['text'] for chunk in chunks])
    with open("data/content_2.txt", "w", encoding="utf-8") as f:
        f.write(original_text)

    # --- TẢI TRƯỚC CÁC MODEL DỊCH & TTS ---
    
    # Model Dịch (mBART - Giữ nguyên)
    print("Bat dau tai model Dich (mBART)...")
    tokenizer = MBart50TokenizerFast.from_pretrained("facebook/mbart-large-50-many-to-many-mmt")
    translator_pipeline = pipeline(
        "translation",
        model = "facebook/mbart-large-50-many-to-many-mmt",
        tokenizer = tokenizer,
        src_lang = "en_XX",
        tgt_lang = "vi_VN",
        device = device
    )
    
    # Giọng TTS (edge-tts - Giữ nguyên)
    voice = "vi-VN-HoaiMyNeural" 
    print(f"Da tai xong model. Su dung giong: {voice}")

    # --- BƯỚC 3 & 4: LẶP (DỊCH + BẢO VỆ + TTS) TỪNG CHUNK ---
    
    final_audio_clips = [] # Nơi chứa các clip audio đã "đặt giờ"
    temp_audio_files = [] # Nơi chứa file tạm để dọn rác
    full_vietnamese_text = [] # Nơi lưu lại bản dịch

    print("\n=== Bat dau xu ly tung chunk (Dich > Bao ve > TTS) ===")
    
    for i, chunk in enumerate(chunks):
        try:
            # 1. Lấy thông tin từ ASR
            start_time = chunk['timestamp'][0]
            end_time = chunk['timestamp'][1]
            text_en = chunk['text'].strip()
            
            # Bỏ qua nếu không có thời gian hoặc text rỗng
            if start_time is None or not text_en: 
                continue
            
            print(f"\n[Chunk {i+1}/{len(chunks)} | {start_time:.2f}s -> {end_time:.2f}s]")
            print(f"  > Tieng Anh: {text_en}")

            # 2. BẢO VỆ TÊN RIÊNG
            text_en_protected, placeholders = protect_proper_nouns(text_en, PROPER_NOUNS_LIST)
            # 3. DỊCH (mBART)
            translator_result = translator_pipeline(text_en_protected, max_length=1024)
            text_vi_protected = translator_result[0]["translation_text"]

            # 4. MỞ TÊN RIÊNG
            text_vi = unprotect_proper_nouns(text_vi_protected, placeholders)
            print(f"  > Tieng Viet: {text_vi}")
            full_vietnamese_text.append(text_vi) # Lưu lại text

            # 5. TỔNG HỢP GIỌNG NÓI (edge-tts)
            temp_file = f"audios/temp_chunk_{i}.wav"
            temp_audio_files.append(temp_file) # Thêm vào list dọn rác

            communicate = edge_tts.Communicate(text_vi, voice)
            await communicate.save(temp_file)
            # === BƯỚC 5.1: XỬ LÝ "TRÀN" (BÓP/NÉN) ===
            
            # Tính thời lượng "slot"
            duration_en = end_time - start_time
            
            # Lấy thời lượng audio tiếng Việt
            y, sr = librosa.load(temp_file, sr=None) # Tải audio
            duration_vi = librosa.get_duration(y=y, sr=sr)
            
            y_stretched = y # Mặc định
            
            if duration_vi > duration_en:
                # Nếu tiếng Việt DÀI HƠN -> "Bóp" (tua nhanh)
                print(f"    > [TIMING] Bóp audio: {duration_vi:.2f}s -> {duration_en:.2f}s")
                rate_vi = duration_vi / duration_en # Tỉ lệ tua, vd: 4.5/3 = 1.5x
                y_stretched = rb.time_stretch(y, sr, rate=rate_vi)
            else:
                # (Tùy chọn) Nếu tiếng Việt NGẮN HƠN -> "Giãn" (tua chậm)
                # print(f"    > [TIMING] Giãn audio: {duration_vi:.2f}s -> {duration_en:.2f}s")
                # rate_vi = duration_vi / duration_en # Tỉ lệ tua, vd: 0.5/1.0 = 0.5x
                # y_stretched = rb.time_stretch(y, sr, rate=rate_vi)
                pass # Bỏ qua, cứ để im lặng (nghe tự nhiên hơn)

            # Lưu đè file temp đã "bóp/giãn"
            sf.write(temp_file, y_stretched, samplerate=sr)

            # 6. TẢI AUDIO CHUNK VÀ "ĐẶT GIỜ"
            audio_clip = AudioFileClip(temp_file)
            
            # ✅ "MA THUẬT" TIMING NẰM Ở ĐÂY
            # Đặt audio này BẮT ĐẦU tại đúng 'start_time' của chunk
            audio_clip = audio_clip.set_start(start_time)
            
            final_audio_clips.append(audio_clip)

        except Exception as e:
            print(f"*** LOI TAI CHUNK {i}: {e} ***")
            continue # Bỏ qua chunk này nếu lỗi

    # Lưu lại toàn bộ bản dịch (như cũ)
    print("\nDang luu file tieng Viet hoan chinh...")
    with open("data/content_vi_2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(full_vietnamese_text))

    # --- BƯỚC 5: GHÉP VIDEO (✅ NÂNG CẤP) ---
    print("\nBat dau ghep audio moi vao video...")

    # Tải lại video gốc
    video_clip = VideoFileClip(VIDEO_PATH)

    # ✅ "CHỒNG" TẤT CẢ CÁC AUDIO CHUNK LÊN NHAU
    # CompositeAudioClip sẽ "dán" các clip vào đúng vị trí set_start()
    if final_audio_clips:
        final_audio = CompositeAudioClip(final_audio_clips)
        
        # Đảm bảo audio có độ dài bằng video
        final_audio.duration = video_clip.duration 
        
        final_video = video_clip.set_audio(final_audio)
    else:
        print("!!! Khong co audio clip nao hop le de ghep !!!")
        final_video = video_clip # Xuất video không tiếng
        
    # Xuất ra file thành phẩm
    print(f"Dang xuat file video thanh pham: {FINAL_VIDEO_PATH}")
    final_video.write_videofile(FINAL_VIDEO_PATH, codec="libx264")

    # --- BƯỚC 6: DỌN RÁC (Giữ nguyên) ---
    print("Dang don rac cac file audio tam...")
    video_clip.close()
    if 'final_audio' in locals():
        final_audio.close()
    for clip in final_audio_clips:
        clip.close()
    for temp_file in temp_audio_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)
    if os.path.exists(OUT_PATH):
        os.remove(OUT_PATH)

    print(f"\n==========================================")
    print(f"✅ HOAN THANH (DA CANH GIO)! Video da duoc luu tai: {FINAL_VIDEO_PATH}")
    print(f"==========================================")


# --- CHẠY LOGIC ASYNC ---
if __name__ == "__main__":
    # Tạo các thư mục nếu chưa có (theo phong cách của bạn)
    os.makedirs("audios", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    asyncio.run(main_dubbing_pipeline())