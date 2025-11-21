import os
import librosa
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip
import soundfile as sf
import edge_tts
import asyncio
import re
import pyrubberband as rb
import json

# --- CẤU HÌNH ---
VIDEO_PATH = "videos/Test_04.mp4"
INPUT_JSON_PATH = "data/subtitles_vi_04.json" # <-- NGUYÊN LIỆU KỊCH BẢN
FINAL_VIDEO_PATH = "outputs/final_video_04_DUBBED.mp4" 

# === LOGIC CHÍNH (VẪN CẦN ASYNC VÌ EDGE-TTS) ===
async def run_dubbing():
    # --- BƯỚC 1: TẢI "NGUYÊN LIỆU" KỊCH BẢN ---
    print(f"Bat dau qua trinh long tieng...")
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"!!! LOI: Khong tim thay file {INPUT_JSON_PATH}!")
        print("Ban can chay file '3_run_translate.py' truoc.")
        return

    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        subtitle_data = json.load(f)
        
    print(f"Da tai {len(subtitle_data)} dong kich ban tu file JSON.")

    # --- BƯỚC 2: CHỌN GIỌNG NÓI ---
    # voice = "vi-VN-HoaiMyNeural" 
    voice = "vi-VN-NamMinhNeural" # <-- Bạn đổi ở đây CỰC NHANH
    print(f"Su dung giong: {voice}")

    # --- BƯỚC 3: LẶP (TTS + BÓP/NÉN) TỪNG CHUNK ---
    final_audio_clips = []
    temp_audio_files = []

    print("\n=== Bat dau xu ly tung chunk (TTS > Bop/Nen) ===")
    
    for i, entry in enumerate(subtitle_data):
        try:
            start_time = entry['start']
            end_time = entry['end']
            text_vi = entry['text']
            
            if not text_vi: continue

            print(f"\n[Chunk {i+1}/{len(subtitle_data)} | {start_time:.2f}s -> {end_time:.2f}s]")
            print(f"  > Tieng Viet: {text_vi}")

            # 2. TTS (edge-tts)
            temp_file = f"audios/temp_chunk_{i}.wav"
            temp_audio_files.append(temp_file)

            communicate = edge_tts.Communicate(text_vi, voice)
            await communicate.save(temp_file)
            
            # 3. XỬ LÝ "TRÀN" (BÓP/NÉN) (Logic 1:1 từ Test02.py)
            duration_en = end_time - start_time
            if duration_en <= 0.1: # Tránh lỗi "bóp" quá đà
                print("    > [TIMING] Slot qua ngan, bo qua bop nen.")
                duration_en = 0.1 # Đặt 1 giá trị an toàn
                
            y, sr = librosa.load(temp_file, sr=None)
            duration_vi = librosa.get_duration(y=y, sr=sr)
            
            y_stretched = y
            
            if duration_vi > duration_en:
                print(f"    > [TIMING] Bóp audio: {duration_vi:.2f}s -> {duration_en:.2f}s")
                rate_vi = duration_vi / duration_en
                y_stretched = rb.time_stretch(y, sr, rate=rate_vi)
            else:
                pass 

            sf.write(temp_file, y_stretched, samplerate=sr)

            # 4. TẢI AUDIO CHUNK VÀ "ĐẶT GIỜ"
            audio_clip = AudioFileClip(temp_file)
            audio_clip = audio_clip.set_start(start_time)
            final_audio_clips.append(audio_clip)

        except Exception as e:
            print(f"*** LOI TAI CHUNK {i}: {e} ***")
            continue

    # --- BƯỚC 4: GHÉP VIDEO (Logic 1:1 từ Test02.py) ---
    print("\nBat dau ghep audio moi vao video...")
    video_clip = VideoFileClip(VIDEO_PATH)

    if final_audio_clips:
        final_audio = CompositeAudioClip(final_audio_clips)
        final_audio.duration = video_clip.duration 
        final_video = video_clip.set_audio(final_audio)
    else:
        print("!!! Khong co audio clip nao hop le !!!")
        final_video = video_clip
        
    print(f"Dang xuat file video thanh pham: {FINAL_VIDEO_PATH}")
    final_video.write_videofile(FINAL_VIDEO_PATH, codec="libx264")

    # --- BƯỚC 5: DỌN RÁC (Logic 1:1 từ Test02.py) ---
    print("Dang don rac cac file audio tam...")
    video_clip.close()
    if 'final_audio' in locals():
        final_audio.close()
    for clip in final_audio_clips:
        clip.close()
    for temp_file in temp_audio_files:
        if os.path.exists(temp_file):
            os.remove(temp_file)

    print(f"\n==========================================")
    print(f"✅ HOAN THANH! Video long tieng da duoc luu tai: {FINAL_VIDEO_PATH}")
    print(f"==========================================")


# --- CHẠY LOGIC ASYNC ---
if __name__ == "__main__":
    os.makedirs("audios", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    asyncio.run(run_dubbing())