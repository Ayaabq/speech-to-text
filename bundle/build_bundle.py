# import os
# import json
# import pandas as pd
# import numpy as np
# import librosa
# import torch
# from pathlib import Path
# from transformers import Wav2Vec2Model, Wav2Vec2Processor

# # 1) قائمة الحروف المتشابهة (Confusions) - أساسية لمنطق التقييم لاحقاً
# STAGE1_CONFUSIONS = {
#     "ا": ["ا", "ع", "ه"], "ب": ["ب", "ف", "ه"], "ت": ["ت", "ث", "ط"],
#     "ث": ["ث", "س", "ف"], "ج": ["ج", "ز", "ش"], "ح": ["ح", "ه", "خ"],
#     "خ": ["خ", "ح", "ه"], "د": ["د", "ذ", "ض"], "ذ": ["ذ", "ز", "ظ"],
#     "ر": ["ر", "ز", "ل"], "ز": ["ز", "ذ", "ظ"], "س": ["س", "ص", "ث"],
#     "ش": ["ش", "س", "ج"], "ص": ["ص", "س", "ض"], "ض": ["ض", "ظ", "د"],
#     "ط": ["ط", "ت", "ظ"], "ظ": ["ظ", "ض", "ذ"], "ع": ["ع", "ا", "ه"],
#     "غ": ["غ", "خ", "ع"], "ف": ["ف", "ب", "ث"], "ق": ["ق", "ك", "غ"],
#     "ك": ["ك", "ق", "خ"], "ل": ["ل", "ر", "ن"], "م": ["م", "ن", "و"],
#     "ن": ["ن", "ل", "م"], "ه": ["ه", "ح", "ا"], "و": ["و", "م", "ب"], "ي": ["ي", "ا", "ل"]
# }

# # 2) إعدادات المسارات الديناميكية
# BASE_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = BASE_DIR / "data"
# SOUNDS_DIR = DATA_DIR / "sounds"
# CSV_PATH = DATA_DIR / "final_labels.csv"
# # CSV_PATH = DATA_DIR / "take_labels_stage12_safe.csv"
# OUT_DIR = BASE_DIR / "bundle" / "output"

# # إنشاء مجلد المخرجات إذا لم يكن موجوداً
# OUT_DIR.mkdir(parents=True, exist_ok=True)

# MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
# def build():
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"🚀 Starting Build on: {device}")

#     # تحميل الموديل والبروسيسور
#     print("⏳ Loading Model & Processor...")
#     processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
#     model = Wav2Vec2Model.from_pretrained(MODEL_NAME, use_safetensors=True).to(device)
#     # model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(device)
#     model.eval()

#     # قراءة الـ CSV باستخدام Pandas
#     print(f"📄 Reading CSV from: {CSV_PATH}")
#     df = pd.read_csv(CSV_PATH)
    
#     # تنظيف أسماء الملفات من أي مسافات زائدة
#     df['audio_path'] = df['audio_path'].astype(str).str.strip()
#     df['label'] = df['label'].astype(str).str.strip()
#     # df['filename'] = df['filename'].str.strip()

#     embeddings = []
#     metadata = []
#     missing_files = []

#     print(f"📦 Processing {len(df)} records...")

#     for index, row in df.iterrows():
#             fname = row['audio_path']
            
#             # 1. المسار صار جاهز ومباشر (بدون rglob)
#             target_path = BASE_DIR / fname
            
#             if not target_path.exists():
#                 missing_files.append(fname)
#                 continue

#             try:
#                 # تحميل الصوت ومعالجته
#                 speech, _ = librosa.load(target_path, sr=16000)
#                 inputs = processor(speech, sampling_rate=16000, return_tensors="pt").to(device)
                
#                 with torch.no_grad():
#                     outputs = model(**inputs)
                
#                 # استخراج البصمة
#                 emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
                
#                 # 2. حل مشكلة الـ stage للملفات الجديدة
#                 stage_val = row.get('stage', 1) # إذا مو موجود اعتبره المرحلة 1
#                 stage_val = 1 if pd.isna(stage_val) else int(stage_val)

#                 embeddings.append(emb)
#                 metadata.append({
#                     "audio_path": fname,
#                     "label": str(row['label']),
#                     "stage": stage_val,
#                     "speaker": str(row.get('speaker', 'unknown')), # حفظ اسم المتحدث للتوثيق
#                     "path": str(target_path.relative_to(BASE_DIR))
#                 })
                
#                 if len(embeddings) % 10 == 0:
#                     print(f"✅ Processed {len(embeddings)} files...")
            
#             except Exception as e:
#                 print(f"❌ Error in file {fname}: {e}")

#             # 3) حفظ النتائج النهائية (Bundle Generation)
#             if embeddings:
#                 E = np.stack(embeddings, axis=0)
#                 np.savez_compressed(OUT_DIR / "ref_embeddings.npz", E=E)
                
#                 with open(OUT_DIR / "ref_meta.json", "w", encoding="utf-8") as f:
#                     json.dump(metadata, f, ensure_ascii=False, indent=2)
                    
#                 print(f"\n✨ Done! Bundle created successfully in: {OUT_DIR}")
            
#             if missing_files:
#                 print(f"⚠️ Warning: {len(missing_files)} files were listed in CSV but not found in {BASE_DIR}")

# if __name__ == "__main__":
#     build()
import os
import json
import torch
import librosa
import numpy as np
import pandas as pd
import subprocess
import tempfile
import imageio_ffmpeg
from pathlib import Path
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# المسارات
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SOUNDS_DIR = DATA_DIR / "sounds"
CSV_PATH = DATA_DIR / "final_labels.csv"
OUT_DIR = BASE_DIR / "bundle" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"

def load_audio_safely(file_path, sr=16000):
    """دالة قتالية لفك تشفير أي ملف صوتي (m4a, mp4) وإجبار بايثون على قراءته"""
    temp_wav_name = tempfile.mktemp(suffix=".wav")
    try:
        # جلب مسار محرك فك التشفير المضمون
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        # تحويل الملف الصوتي بصمت إلى wav نقي
        subprocess.run([
            ffmpeg_exe, "-y", "-i", str(file_path), 
            "-ar", str(sr), "-ac", "1", temp_wav_name
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        # قراءة الملف النظيف بـ librosa
        speech, _ = librosa.load(temp_wav_name, sr=sr)
        return speech
    finally:
        # مسح الملف المؤقت
        if os.path.exists(temp_wav_name):
            os.remove(temp_wav_name)

def build():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Starting Build on: {device}")

    print("⏳ Loading Model & Processor...")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME, use_safetensors=True).to(device)
    model.eval()

    print(f"📄 Reading CSV from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    
    df['audio_path'] = df['audio_path'].astype(str).str.strip()
    df['label'] = df['label'].astype(str).str.strip()

    embeddings = []
    metadata = []
    missing_files = []

    print(f"📦 Processing {len(df)} records...")

    for index, row in df.iterrows():
        fname = row['audio_path']
        target_path = BASE_DIR / fname
        
        if not target_path.exists():
            missing_files.append(fname)
            continue

        try:
            # هنا السحر: نستخدم دالتنا المضمونة بدلاً من الاعتماد على librosa المباشر
            speech = load_audio_safely(target_path, sr=16000)
            inputs = processor(speech, sampling_rate=16000, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
            
            stage_val = row.get('stage', 1)
            stage_val = 1 if pd.isna(stage_val) else int(stage_val)

            embeddings.append(emb)
            metadata.append({
                "audio_path": fname,
                "label": str(row['label']),
                "stage": stage_val,
                "speaker": str(row.get('speaker', 'unknown')),
                "path": str(target_path.relative_to(BASE_DIR))
            })
            
            if len(embeddings) % 10 == 0:
                print(f"✅ Processed {len(embeddings)} files...")

        except Exception as e:
            print(f"❌ Error in file {fname}: {e}")

    # الحفظ يتم مرة واحدة فقط في النهاية
    if embeddings:
        E = np.stack(embeddings, axis=0)
        np.savez_compressed(OUT_DIR / "ref_embeddings.npz", E=E)
        
        with open(OUT_DIR / "ref_meta.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            
        print(f"\n✨ Done! Bundle created successfully in: {OUT_DIR}")
    
    if missing_files:
        print(f"⚠️ Warning: {len(missing_files)} files were listed in CSV but not found.")

if __name__ == "__main__":
    build()
