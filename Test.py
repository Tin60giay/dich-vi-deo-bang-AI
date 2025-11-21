from moviepy.editor import VideoFileClip

IN_FILE = "videos/Test_03.mp4"
OUT_FILE = "videos/Test_03_FIXED.mp4" # File "sạch"

print(f"Dang 'lau rua' file {IN_FILE}...")
try:
    clip = VideoFileClip(IN_FILE)
    # Ghi lại file với codec 'libx264' (codec video "quốc dân")
    clip.write_videofile(OUT_FILE, codec="libx264")
    clip.close()
    print(f"✅ HOAN THANH! Da luu file 'sach' tai: {OUT_FILE}")
    print("➡️ BUOC TIEP THEO: Mo file '0_run_separator.py' va sua VIDEO_PATH thanh file '_FIXED' nay roi chay lai.")

except Exception as e:
    print(f"!!! LOI KHI CO GANG 'LAU RUA': {e}")
    print("Neu ban van thay loi 'DllMain' o day, moi truong cua ban bi hong nang.")