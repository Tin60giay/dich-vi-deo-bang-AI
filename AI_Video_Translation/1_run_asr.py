import os
import torch
import librosa
from moviepy.editor import VideoFileClip
from transformers import pipeline
import json

# --- CẤU HÌNH ---
VIDEO_PATH = "videos/Test_01.mp4"
AUDIO_TEMP_PATH = "audios/temp_audio_01.wav"
OUTPUT_TEXT_PATH = "data/content_01.txt"
OUTPUT_JSON_PATH = "data/asr_chunks_01.json" # <-- Cầu nối "timing"

def run_asr():  
    # --- BƯỚC 1: TÁCH ÂM ---
    print(f"Bat dau xu ly file: {VIDEO_PATH}")
    if not os.path.exists(AUDIO_TEMP_PATH):
        video_clip = VideoFileClip(VIDEO_PATH)
        print(f"Dang tach am thanh, luu vao file: {AUDIO_TEMP_PATH}")
        video_clip.audio.write_audiofile(AUDIO_TEMP_PATH, codec='pcm_s16le')
        video_clip.close()
        print("---Tach am thanh xong---")
    else:
        print(f"Da tim thay file audio tam: {AUDIO_TEMP_PATH}")

    # --- BƯỚC 2: NHẬN DIỆN (ASR) VỚI TIMESTAMP ---
    print("\nBat dau nhan dien giong noi (ASR)...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Su dung thiet bi {device}")

    print("Dang tai model ASR (Whisper)...")
    asr_pipeline = pipeline(
        "automatic-speech-recognition", model="openai/whisper-base", device=device
    )

    print("Dang doc file audio...")
    audio_array, sampling_rate = librosa.load(AUDIO_TEMP_PATH, sr=16000)

    print("Model ASR da tai xong. Bat dau phien am...")
    transcription_result = asr_pipeline(
        {"array": audio_array, "sampling_rate": sampling_rate},
        chunk_length_s=30,
        batch_size=8,
        return_timestamps=True
    )
    chunks = transcription_result["chunks"]
    print(f"---ASR xong. Tim thay {len(chunks)} doan.---")
    
    # Xuất file .txt (cho File 02)
    original_text = " ".join([chunk['text'] for chunk in chunks])
    with open(OUTPUT_TEXT_PATH, "w", encoding="utf-8") as f:
        f.write(original_text)

    # Xuất file .json (cho File 03)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"\n==========================================")
    print(f"✅ HOAN THANH ASR!")
    print(f"  > Da luu file text thô: {OUTPUT_TEXT_PATH}")
    print(f"  > Da luu file timing: {OUTPUT_JSON_PATH}")
    print(f"==========================================")
    
if __name__ == "__main__":
    os.makedirs("audios", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    run_asr()