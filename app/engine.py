# # # # # app/engine.py
# # # # import torch
# # # # import numpy as np
# # # # import librosa
# # # # import json
# # # # from pathlib import Path
# # # # from transformers import Wav2Vec2Model, Wav2Vec2Processor
# # # # from .utils import normalize_ar

# # # # class ASREngine:
# # # #     def __init__(self, bundle_dir="bundle/output"):
# # # #         self.device = "cuda" if torch.cuda.is_available() else "cpu"
# # # #         self.bundle_dir = Path(bundle_dir)
        
# # # #         # 1. تحميل الموديل (سيتم تحميله مرة واحدة عند تشغيل السيرفر)
# # # #         print(f"Loading model on {self.device}...")
# # # #         self.processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-xlsr-53-arabic")
# # # #         self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53-arabic").to(self.device)
# # # #         self.model.eval()

# # # #         # 2. تحميل البيانات المرجعية (الـ Bundle)
# # # #         self.load_bundle()

# # # #     def load_bundle(self):
# # # #         """تحميل ملفات الـ Embeddings والميتا داتا التي تم إنشاؤها مسبقاً"""
# # # #         print("Loading reference bundle...")
# # # #         self.ref_embs = np.load(self.bundle_dir / "ref_embeddings.npz")["E"]
# # # #         with open(self.bundle_dir / "ref_meta.json", "r", encoding="utf-8") as f:
# # # #             self.ref_meta = json.load(f)
# # # #         with open(self.bundle_dir / "thresholds.json", "r", encoding="utf-8") as f:
# # # #             self.thresholds = json.load(f)

# # # #     def get_audio_embedding(self, audio_path):
# # # #         """تحويل ملف صوتي إلى Vector (Embedding)"""
# # # #         speech, sr = librosa.load(audio_path, sr=16000)
# # # #         inputs = self.processor(speech, sampling_rate=16000, return_tensors="pt").to(self.device)
# # # #         with torch.no_grad():
# # # #             outputs = self.model(**inputs)
# # # #         # استخدام Mean Pooling للحصول على Vector واحد للصوت
# # # #         return outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]

# # # #     def assess(self, audio_path, target_label, stage):
# # # #         """تقييم نطق الطفل بناءً على المستهدف"""
# # # #         user_emb = self.get_audio_embedding(audio_path)
        
# # # #         # حساب التشابه (Cosine Similarity) مع كل المراجع
# # # #         # نستخدم dot product لأن الـ vectors عادة تكون normalized
# # # #         scores = np.dot(self.ref_embs, user_emb) / (
# # # #             np.linalg.norm(self.ref_embs, axis=1) * np.linalg.norm(user_emb)
# # # #         )

# # # #         # البحث عن أفضل تطابق ضمن نفس المرحلة (Stage)
# # # #         results = []
# # # #         for i, meta in enumerate(self.ref_meta):
# # # #             if int(meta['stage']) == int(stage):
# # # #                 results.append({
# # # #                     "label": meta['label'],
# # # #                     "score": float(scores[i])
# # # #                 })

# # # #         # ترتيب النتائج من الأعلى للأقل
# # # #         results = sorted(results, key=lambda x: x['score'], reverse=True)
        
# # # #         # منطق التقييم (Top-1)
# # # #         best = results[0]
# # # #         is_correct = (normalize_ar(best['label']) == normalize_ar(target_label))
        
# # # #         status = "correct" if (is_correct and best['score'] >= self.thresholds['MIN_BEST']) else "incorrect"
        
# # # #         return {
# # # #             "status": status,
# # # #             "best_match": best['label'],
# # # #             "score": round(best['score'], 4),
# # # #             "target": target_label,
# # # #             "message": "أحسنت!" if status == "correct" else f"حاول مرة أخرى، يبدو أنك قلت: {best['label']}"
# # # #         }
# # # import os
# # # import json
# # # import torch
# # # import librosa
# # # import numpy as np
# # # import subprocess
# # # import tempfile
# # # import imageio_ffmpeg
# # # from pathlib import Path
# # # from transformers import Wav2Vec2Processor, Wav2Vec2Model

# # # class ASREngine:
# # #     def __init__(self):
# # #         self.device = "cuda" if torch.cuda.is_available() else "cpu"
# # #         print(f"⚙️ Initializing ASR Engine on: {self.device}")
        
# # #         # تحميل الموديل
# # #         model_name = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
# # #         self.processor = Wav2Vec2Processor.from_pretrained(model_name)
# # #         self.model = Wav2Vec2Model.from_pretrained(model_name, use_safetensors=True).to(self.device)
# # #         self.model.eval()
        
# # #         # تحميل البصمات المرجعية (Ingest Data)
# # #         bundle_dir = Path(__file__).resolve().parent.parent / "bundle" / "output"
        
# # #         with open(bundle_dir / "ref_meta.json", "r", encoding="utf-8") as f:
# # #             self.ref_meta = json.load(f)
            
# # #         npz_data = np.load(bundle_dir / "ref_embeddings.npz")
# # #         # تحويل البصمات لـ Tensors عشان سرعة المقارنة
# # #         self.ref_embeddings = torch.tensor(npz_data['E']).to(self.device)
# # #         print(f"✅ Loaded {len(self.ref_meta)} reference embeddings successfully.")

# # #     def load_audio_safely(self, file_path, sr=16000):
# # #         """دالة فك التشفير الآمنة لأي صيغة صوتية"""
# # #         temp_wav_name = tempfile.mktemp(suffix=".wav")
# # #         try:
# # #             ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
# # #             subprocess.run([
# # #                 ffmpeg_exe, "-y", "-i", str(file_path), 
# # #                 "-ar", str(sr), "-ac", "1", temp_wav_name
# # #             ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
# # #             speech, _ = librosa.load(temp_wav_name, sr=sr)
# # #             return speech
# # #         finally:
# # #             if os.path.exists(temp_wav_name):
# # #                 os.remove(temp_wav_name)

# # #     def get_embedding(self, audio_path):
# # #         """استخراج البصمة من الصوت الجديد"""
# # #         speech = self.load_audio_safely(audio_path)
# # #         inputs = self.processor(speech, sampling_rate=16000, return_tensors="pt").to(self.device)
        
# # #         with torch.no_grad():
# # #             outputs = self.model(**inputs)
# # #             emb = outputs.last_hidden_state.mean(dim=1).squeeze()
# # #         return emb

# # #     def evaluate_pronunciation(self, target_label, child_audio_path):
# # #         """مقارنة صوت الطفل بالأصوات المرجعية لنفس الحرف المستهدف (Ranking)"""
# # #         print(f"🔍 Evaluating audio for target: '{target_label}'...")
        
# # #         # 1. استخراج بصمة الطفل
# # #         child_emb = self.get_embedding(child_audio_path)
        
# # #         # 2. فلترة الأصوات المرجعية اللي بتطابق الحرف المطلوب
# # #         target_indices = [i for i, meta in enumerate(self.ref_meta) if meta["label"] == target_label]
        
# # #         if not target_indices:
# # #             return {"error": f"لا توجد أصوات مرجعية للحرف/المقطع: {target_label}"}
            
# # #         # 3. جلب بصمات هدول الأصوات بس
# # #         target_ref_embs = self.ref_embeddings[target_indices]
        
# # #         # 4. حساب التشابه (Cosine Similarity) مع كل المراجع بضربة وحدة (Matrix Operation)
# # #         cos = torch.nn.CosineSimilarity(dim=1)
# # #         # توسيع بصمة الطفل لتطابق عدد المراجع
# # #         child_emb_expanded = child_emb.unsqueeze(0).expand(target_ref_embs.size(0), -1)
# # #         scores = cos(child_emb_expanded, target_ref_embs).cpu().numpy()
        
# # #         # 5. الترتيب (Ranking) وإيجاد أفضل تطابق
# # #         best_idx_local = np.argmax(scores)
# # #         best_score = float(scores[best_idx_local])
# # #         best_match_global_idx = target_indices[best_idx_local]
# # #         best_match_meta = self.ref_meta[best_match_global_idx]
        
# # #         # عتبة النجاح (فيكي تغيريها لاحقاً حسب دقة الموديل، غالباً بين 0.70 لـ 0.85)
# # #         threshold = 0.75
# # #         is_correct = best_score >= threshold
        
# # #         return {
# # #             "target": target_label,
# # #             "is_correct": is_correct,
# # #             "score": round(best_score, 3), # النسبة من 1.0
# # #             "best_match_speaker": best_match_meta["speaker"],
# # #             "best_match_audio": best_match_meta["audio_path"]
# # #         }

# # # # ==========================================
# # # # قسم الاختبار المحلي (Local Testing)
# # # # ==========================================
# # # if __name__ == "__main__":
# # #     # 1. تشغيل المحرك
# # #     engine = ASREngine()
    
# # #     # 2. تحديد ملف صوت للتجربة (اختاري أي ملف من داتك للتيست)
# # #     # مثلاً رح نجرب نعطيه صوت "با" لأكرم، ونقله إنو الحرف المستهدف هو "با"
# # #     # (طبعاً فيكي تغيري المسار لأي صوت خارجي جديد بدك ياه)
# # #     test_audio = "data/أكرم/با.mp4" 
# # #     target_letter = "با"
    
# # #     print("\n" + "="*50)
# # #     print(f"🎤 Testing File: {test_audio}")
# # #     print(f"🎯 Target Label: {target_letter}")
# # #     print("="*50)
    
# # #     # 3. فحص النطق
# # #     result = engine.evaluate_pronunciation(target_letter, test_audio)
    
# # #     # 4. طباعة النتيجة
# # #     print("\n📊 Result:")
# # #     print(json.dumps(result, indent=4, ensure_ascii=False))
# # import json
# # import os
# # import subprocess
# # import tempfile
# # from collections import defaultdict
# # from pathlib import Path
# # from typing import Any, Dict, List, Optional, Tuple, Union

# # import imageio_ffmpeg
# # import librosa
# # import numpy as np
# # import soundfile as sf
# # import torch
# # from transformers import Wav2Vec2Model, Wav2Vec2Processor

# # try:
# #     from .utils import normalize_ar, base_letter, get_candidate_labels
# # except ImportError:
# #     from utils import normalize_ar, base_letter, get_candidate_labels


# # PathLike = Union[str, Path]


# # class ASREngine:
# #     def __init__(
# #         self,
# #         bundle_dir: Optional[PathLike] = None,
# #         model_name: str = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
# #     ):
# #         self.device = "cuda" if torch.cuda.is_available() else "cpu"
# #         self.model_name = model_name
# #         self.bundle_dir = Path(bundle_dir) if bundle_dir else self._default_bundle_dir()

# #         print(f"⚙️ Initializing ASR Engine on: {self.device}")
# #         self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
# #         self.model = Wav2Vec2Model.from_pretrained(
# #             self.model_name, use_safetensors=True
# #         ).to(self.device)
# #         self.model.eval()

# #         self.load_bundle()

# #     def _default_bundle_dir(self) -> Path:
# #         here = Path(__file__).resolve()
# #         candidates = [
# #             here.parent.parent / "bundle" / "output",
# #             here.parent / "bundle" / "output",
# #             here.parent / "bundle",
# #         ]
# #         for cand in candidates:
# #             if cand.exists():
# #                 return cand
# #         return candidates[0]

# #     def _resolve_bundle_files(self) -> Tuple[Path, Path]:
# #         pairs = [
# #             (
# #                 self.bundle_dir / "ref_embeddings_stage12.npz",
# #                 self.bundle_dir / "ref_embeddings_stage12_meta.json",
# #             ),
# #             (
# #                 self.bundle_dir / "ref_embeddings.npz",
# #                 self.bundle_dir / "ref_meta.json",
# #             ),
# #         ]
# #         for npz_path, meta_path in pairs:
# #             if npz_path.exists() and meta_path.exists():
# #                 return npz_path, meta_path
# #         checked = "\n".join(str(p) for pair in pairs for p in pair)
# #         raise FileNotFoundError(
# #             "Could not find reference bundle files. Checked:\n" + checked
# #         )

# #     def load_bundle(self) -> None:
# #         npz_path, meta_path = self._resolve_bundle_files()

# #         with open(meta_path, "r", encoding="utf-8") as f:
# #             self.ref_meta: List[Dict[str, Any]] = json.load(f)

# #         npz_data = np.load(npz_path)
# #         if "E" not in npz_data:
# #             raise KeyError(f"Expected key 'E' in {npz_path.name}")

# #         emb = np.asarray(npz_data["E"], dtype=np.float32)
# #         norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
# #         self.ref_emb_n = emb / norms

# #         self.idx_by_stage: Dict[int, List[int]] = defaultdict(list)
# #         self.idx_by_stage_label: Dict[Tuple[int, str], List[int]] = defaultdict(list)

# #         for i, meta in enumerate(self.ref_meta):
# #             stage = int(meta.get("stage", 0))
# #             label = normalize_ar(meta.get("label", ""))
# #             meta["label"] = label
# #             self.idx_by_stage[stage].append(i)
# #             self.idx_by_stage_label[(stage, label)].append(i)

# #         print(f"✅ Loaded {len(self.ref_meta)} reference embeddings successfully.")

# #     def _decode_to_wav_if_needed(self, file_path: PathLike, sr: int = 16000) -> Tuple[str, Optional[str]]:
# #         src = Path(file_path)
# #         needs_ffmpeg_exts = {".m4a", ".aac", ".mp3", ".mp4", ".m4v", ".mov", ".webm"}
# #         if src.suffix.lower() not in needs_ffmpeg_exts:
# #             return str(src), None

# #         fd, temp_wav_name = tempfile.mkstemp(suffix=".wav", prefix="tmp_assess_")
# #         os.close(fd)
# #         ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
# #         subprocess.run(
# #             [ffmpeg_exe, "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), temp_wav_name],
# #             stdout=subprocess.DEVNULL,
# #             stderr=subprocess.DEVNULL,
# #             check=True,
# #         )
# #         return temp_wav_name, temp_wav_name

# #     def _load_audio_16k_norm(self, path_or_array: Union[PathLike, np.ndarray], target_sr: int = 16000):
# #         if isinstance(path_or_array, (str, Path)):
# #             y, sr = sf.read(str(path_or_array), dtype="float32")
# #         else:
# #             y = np.asarray(path_or_array, dtype=np.float32)
# #             sr = target_sr

# #         if y.ndim > 1:
# #             y = y.mean(axis=1)

# #         if sr != target_sr:
# #             y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
# #             sr = target_sr

# #         protect_ms = 120
# #         protect_n = int(sr * protect_ms / 1000)

# #         onset = y[:protect_n] if len(y) > protect_n else y
# #         rest = y[protect_n:] if len(y) > protect_n else np.array([], dtype=np.float32)

# #         top_db = 20
# #         if len(rest) > int(0.05 * sr):
# #             rest_trimmed, _ = librosa.effects.trim(rest, top_db=top_db)
# #         else:
# #             rest_trimmed = rest

# #         y = np.concatenate([onset, rest_trimmed], axis=0)

# #         mx = float(np.max(np.abs(y))) if len(y) else 0.0
# #         if mx > 1e-8:
# #             y = y * (0.98 / mx)

# #         return y.astype(np.float32), sr

# #     def _split_windows(self, y: np.ndarray, sr: int, win_ms: int = 400, hop_ms: int = 150, rms_min: float = 0.01):
# #         win = int(sr * win_ms / 1000)
# #         hop = int(sr * hop_ms / 1000)

# #         if len(y) <= win:
# #             return [y]

# #         windows = []
# #         for s in range(0, len(y) - win + 1, hop):
# #             w = y[s:s + win]
# #             rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
# #             if rms > rms_min:
# #                 windows.append(w)

# #         return windows if windows else [y]

# #     def embed_waveform(self, y_16k: np.ndarray) -> np.ndarray:
# #         inputs = self.processor(
# #             y_16k, sampling_rate=16000, return_tensors="pt", padding=True
# #         )
# #         input_values = inputs.input_values.to(self.device)
# #         attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None

# #         with torch.no_grad():
# #             out = self.model(input_values=input_values, attention_mask=attention_mask)
# #             hs = out.last_hidden_state
# #             emb = hs.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

# #         emb = emb / (np.linalg.norm(emb) + 1e-12)
# #         return emb

# #     def score_audio_stage12(
# #         self,
# #         audio_path_or_array: Union[PathLike, np.ndarray],
# #         stage: int,
# #         target_label: Optional[str] = None,
# #         candidate_labels: Optional[List[str]] = None,
# #         topk: int = 5,
# #     ) -> Dict[str, Any]:
# #         assert stage in (1, 2), "stage must be 1 or 2"

# #         temp_path = None
# #         scoring_input = audio_path_or_array
# #         if isinstance(audio_path_or_array, (str, Path)):
# #             scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

# #         try:
# #             y, sr = self._load_audio_16k_norm(scoring_input, 16000)
# #             q = self.embed_waveform(y)
# #         finally:
# #             if temp_path and os.path.exists(temp_path):
# #                 os.remove(temp_path)

# #         cand_idx: List[int] = []
# #         normalized_candidates = None
# #         normalized_target = normalize_ar(target_label) if target_label is not None else None

# #         if candidate_labels:
# #             normalized_candidates = [normalize_ar(x) for x in candidate_labels if normalize_ar(x)]
# #             for lab in normalized_candidates:
# #                 cand_idx.extend(self.idx_by_stage_label.get((stage, lab), []))
# #             cand_idx = sorted(set(cand_idx))
# #         else:
# #             cand_idx = self.idx_by_stage[stage][:]

# #         if len(cand_idx) == 0:
# #             return {
# #                 "error": "No reference candidates found for the requested stage/candidate_labels",
# #                 "stage": stage,
# #                 "target_label": normalized_target,
# #                 "candidate_labels": normalized_candidates or [],
# #             }

# #         sims = self.ref_emb_n[cand_idx] @ q
# #         order = np.argsort(-sims)

# #         best_by_label: Dict[str, Dict[str, Any]] = {}
# #         for rank_local in order:
# #             idx_ref = cand_idx[int(rank_local)]
# #             score = float(sims[int(rank_local)])
# #             meta = self.ref_meta[idx_ref]
# #             lab = meta["label"]
# #             if lab not in best_by_label or score > best_by_label[lab]["score"]:
# #                 best_by_label[lab] = {
# #                     "label": lab,
# #                     "score": score,
# #                     "ref_index": idx_ref,
# #                     "ref_file": meta.get("filename") or meta.get("audio_path") or meta.get("path"),
# #                     "ref_path": meta.get("path") or meta.get("audio_path"),
# #                     "stage": int(meta.get("stage", stage)),
# #                 }

# #         top_labels = sorted(best_by_label.values(), key=lambda x: x["score"], reverse=True)[:topk]
# #         best_label = top_labels[0]["label"] if top_labels else None
# #         best_score = top_labels[0]["score"] if top_labels else None

# #         return {
# #             "stage": stage,
# #             "target_label": normalized_target,
# #             "candidate_labels": normalized_candidates if normalized_candidates is not None else "ALL_STAGE_LABELS",
# #             "best_label": best_label,
# #             "best_score": best_score,
# #             "is_correct": (best_label == normalized_target) if normalized_target is not None else None,
# #             "topk_labels": top_labels,
# #             "audio_duration_sec": round(len(y) / sr, 3),
# #         }

# #     def assess_audio_stage12(
# #         self,
# #         audio_path_or_array: Union[PathLike, np.ndarray],
# #         stage: int,
# #         target_label: str,
# #         candidate_labels: List[str],
# #         topk: int = 5,
# #         min_best_score: Optional[float] = None,
# #         min_margin: Optional[float] = None,
# #     ) -> Dict[str, Any]:
# #         target_label = normalize_ar(target_label)

# #         if min_best_score is None:
# #             min_best_score = 0.90 if stage == 1 else 0.92
# #         if min_margin is None:
# #             min_margin = 0.015 if stage == 1 else 0.010

# #         res = self.score_audio_stage12(
# #             audio_path_or_array=audio_path_or_array,
# #             stage=stage,
# #             target_label=target_label,
# #             candidate_labels=candidate_labels,
# #             topk=topk,
# #         )

# #         if "error" in res:
# #             return {"status": "error", "message": res["error"], **res}

# #         topk_labels = res.get("topk_labels", [])
# #         best_label = res.get("best_label")
# #         best_score = float(res.get("best_score") or 0.0)

# #         second_score = float(topk_labels[1]["score"]) if len(topk_labels) > 1 else None
# #         margin = (best_score - second_score) if second_score is not None else None

# #         if best_score < min_best_score:
# #             status, reason = "unclear", "low_confidence"
# #         elif margin is not None and margin < min_margin:
# #             status, reason = "unclear", "low_margin"
# #         elif best_label == target_label:
# #             status, reason = "correct", "matched_target"
# #         else:
# #             status, reason = "incorrect", "substitution"

# #         if status == "correct":
# #             message_ar = "صحيح ✅"
# #         elif status == "incorrect":
# #             message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
# #         elif status == "unclear":
# #             message_ar = "غير واضح 🔁 أعد التسجيل"
# #         else:
# #             message_ar = "حدث خطأ"

# #         return {
# #             "status": status,
# #             "reason": reason,
# #             "message_ar": message_ar,
# #             "stage": stage,
# #             "target_label": target_label,
# #             "predicted_label": best_label,
# #             "best_score": best_score,
# #             "second_score": second_score,
# #             "margin": margin,
# #             "min_best_score": min_best_score,
# #             "min_margin": min_margin,
# #             "audio_duration_sec": res.get("audio_duration_sec"),
# #             "topk_labels": topk_labels,
# #         }

# #     def apply_lenient_policy(
# #         self,
# #         result: Dict[str, Any],
# #         target_label: str,
# #         T_high: float = 0.92,
# #         M_high: float = 0.015,
# #         T_mid: float = 0.82,
# #         G_close: float = 0.02,
# #         G_accept: float = 0.06,
# #         topk_considered: int = 3,
# #     ) -> Dict[str, Any]:
# #         target_label = normalize_ar(target_label)
# #         topk = result.get("topk_labels", [])
# #         if not topk:
# #             return result

# #         best_label = result.get("predicted_label") or result.get("best_label")
# #         best_score = float(result.get("best_score", 0.0))
# #         margin = result.get("margin", None)
# #         margin = float(margin) if margin is not None else None

# #         if best_label == target_label and best_score >= T_high and (margin is None or margin >= M_high):
# #             result["status"] = "correct"
# #             result["reason"] = "matched_target_strict"
# #             result["message_ar"] = "صحيح ✅"
# #             return result

# #         target_score = None
# #         for item in topk[:topk_considered]:
# #             if normalize_ar(item.get("label", "")) == target_label:
# #                 target_score = float(item.get("score"))
# #                 break

# #         if target_score is None:
# #             return result

# #         gap = best_score - target_score
# #         result["target_score"] = target_score
# #         result["gap"] = gap

# #         if best_label != target_label and target_score >= T_mid and gap <= G_accept:
# #             result["status"] = "lenient_correct"
# #             result["reason"] = "target_in_topk_lenient_accept"
# #             result["message_ar"] = "قريب جدًا ✅ (مقبول)" if gap <= G_close else "قريب ✅ (مقبول)"

# #         return result

# #     def assess_stage1_sliding(
# #         self,
# #         audio_path_or_array: Union[PathLike, np.ndarray],
# #         target_label: str,
# #         candidate_labels: List[str],
# #         topk: int = 5,
# #         win_ms: int = 400,
# #         hop_ms: int = 150,
# #         min_best_score: float = 0.45,
# #         min_margin: float = 0.01,
# #         accept_if_target_top1_score: float = 0.90,
# #     ) -> Dict[str, Any]:
# #         target_label = normalize_ar(target_label)
# #         bl = base_letter(target_label)
# #         plosives = {"ب", "ت", "د", "ك", "ق"}
# #         if bl in plosives:
# #             win_ms = 280
# #             hop_ms = 120
# #         else:
# #             win_ms = 400
# #             hop_ms = 150

# #         temp_path = None
# #         scoring_input = audio_path_or_array
# #         if isinstance(audio_path_or_array, (str, Path)):
# #             scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

# #         try:
# #             y, sr = self._load_audio_16k_norm(scoring_input, 16000)
# #         finally:
# #             if temp_path and os.path.exists(temp_path):
# #                 os.remove(temp_path)

# #         windows = self._split_windows(y, sr, win_ms=win_ms, hop_ms=hop_ms, rms_min=0.01)

# #         best_per_label: Dict[str, Dict[str, Any]] = {}
# #         per_window_preds = []

# #         for wi, w in enumerate(windows, start=1):
# #             res = self.score_audio_stage12(
# #                 audio_path_or_array=w,
# #                 stage=1,
# #                 target_label=target_label,
# #                 candidate_labels=candidate_labels,
# #                 topk=topk,
# #             )

# #             if "error" in res:
# #                 return {
# #                     "status": "error",
# #                     "reason": "scoring_error",
# #                     "message_ar": res["error"],
# #                     "stage": 1,
# #                     "target_label": target_label,
# #                     "candidate_labels": candidate_labels,
# #                 }

# #             per_window_preds.append(
# #                 {
# #                     "window_idx": wi,
# #                     "best_label": res["best_label"],
# #                     "best_score": res["best_score"],
# #                     "topk_labels": res["topk_labels"],
# #                 }
# #             )

# #             for item in res["topk_labels"]:
# #                 lab = item["label"]
# #                 sc = float(item["score"])
# #                 if lab not in best_per_label or sc > best_per_label[lab]["score"]:
# #                     best_per_label[lab] = {
# #                         "label": lab,
# #                         "score": sc,
# #                         "window_idx": wi,
# #                         "ref_file": item.get("ref_file"),
# #                         "ref_path": item.get("ref_path"),
# #                     }

# #         ranked = sorted(best_per_label.values(), key=lambda x: x["score"], reverse=True)[:topk]

# #         best_label = ranked[0]["label"] if ranked else None
# #         best_score = float(ranked[0]["score"]) if ranked else 0.0
# #         second_score = float(ranked[1]["score"]) if len(ranked) > 1 else None
# #         margin = (best_score - second_score) if second_score is not None else None

# #         if best_label == target_label and best_score >= accept_if_target_top1_score:
# #             status, reason = "correct", "matched_target_high_score"
# #         elif best_score < min_best_score:
# #             status, reason = "unclear", "low_confidence"
# #         elif margin is not None and margin < min_margin:
# #             status, reason = "unclear", "low_margin"
# #         elif best_label == target_label:
# #             status, reason = "correct", "matched_target"
# #         else:
# #             status, reason = "incorrect", "substitution"

# #         if status == "correct":
# #             message_ar = "صحيح ✅"
# #         elif status == "incorrect":
# #             message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
# #         else:
# #             message_ar = "غير واضح 🔁 أعد التسجيل"

# #         return {
# #             "status": status,
# #             "reason": reason,
# #             "message_ar": message_ar,
# #             "stage": 1,
# #             "target_label": target_label,
# #             "predicted_label": best_label,
# #             "best_score": best_score,
# #             "second_score": second_score,
# #             "margin": margin,
# #             "candidate_labels": [normalize_ar(x) for x in candidate_labels],
# #             "audio_duration_sec": round(len(y) / sr, 3),
# #             "windows_count": len(windows),
# #             "window_params": {"win_ms": win_ms, "hop_ms": hop_ms},
# #             "topk_labels": ranked,
# #             "debug_per_window_preds": per_window_preds,
# #             "thresholds": {
# #                 "min_best_score": min_best_score,
# #                 "min_margin": min_margin,
# #                 "accept_if_target_top1_score": accept_if_target_top1_score,
# #             },
# #         }

# #     def assess_stage12_api_like(
# #         self,
# #         audio_path_or_array: Union[PathLike, np.ndarray],
# #         stage: int,
# #         target_label: str,
# #         candidate_labels: List[str],
# #         topk: int = 5,
# #         stage1_win_ms: int = 400,
# #         stage1_hop_ms: int = 150,
# #         stage1_min_best_score: float = 0.45,
# #         stage1_min_margin: float = 0.01,
# #         stage1_accept_if_target_top1_score: float = 0.90,
# #         stage2_min_best_score: float = 0.92,
# #         stage2_min_margin: float = 0.01,
# #     ) -> Dict[str, Any]:
# #         assert stage in (1, 2), "Only stage 1 and 2 are supported"
# #         assert isinstance(candidate_labels, list) and len(candidate_labels) > 0, "candidate_labels must be a non-empty list"

# #         target_label = normalize_ar(target_label)
# #         candidate_labels = [normalize_ar(x) for x in candidate_labels]

# #         if stage == 1:
# #             return self.assess_stage1_sliding(
# #                 audio_path_or_array=audio_path_or_array,
# #                 target_label=target_label,
# #                 candidate_labels=candidate_labels,
# #                 topk=topk,
# #                 win_ms=stage1_win_ms,
# #                 hop_ms=stage1_hop_ms,
# #                 min_best_score=stage1_min_best_score,
# #                 min_margin=stage1_min_margin,
# #                 accept_if_target_top1_score=stage1_accept_if_target_top1_score,
# #             )

# #         return self.assess_audio_stage12(
# #             audio_path_or_array=audio_path_or_array,
# #             stage=2,
# #             target_label=target_label,
# #             candidate_labels=candidate_labels,
# #             topk=topk,
# #             min_best_score=stage2_min_best_score,
# #             min_margin=stage2_min_margin,
# #         )

# #     def assess_easy(
# #         self,
# #         audio_path_or_array: Union[PathLike, np.ndarray],
# #         stage: int,
# #         target_label: str,
# #         topk: int = 5,
# #         stage1_min_best_score: Optional[float] = None,
# #         stage1_min_margin: Optional[float] = None,
# #         stage1_accept_if_target_top1_score: Optional[float] = None,
# #         stage2_min_best_score: Optional[float] = None,
# #         stage2_min_margin: Optional[float] = None,
# #     ) -> Dict[str, Any]:
# #         target_label = normalize_ar(target_label)
# #         candidate_labels = get_candidate_labels(stage, target_label)

# #         if stage1_min_best_score is None:
# #             stage1_min_best_score = 0.45
# #         if stage1_min_margin is None:
# #             stage1_min_margin = 0.01
# #         if stage1_accept_if_target_top1_score is None:
# #             stage1_accept_if_target_top1_score = 0.90
# #         if stage2_min_best_score is None:
# #             stage2_min_best_score = 0.92
# #         if stage2_min_margin is None:
# #             stage2_min_margin = 0.01

# #         res = self.assess_stage12_api_like(
# #             audio_path_or_array=audio_path_or_array,
# #             stage=stage,
# #             target_label=target_label,
# #             candidate_labels=candidate_labels,
# #             topk=topk,
# #             stage1_min_best_score=stage1_min_best_score,
# #             stage1_min_margin=stage1_min_margin,
# #             stage1_accept_if_target_top1_score=stage1_accept_if_target_top1_score,
# #             stage2_min_best_score=stage2_min_best_score,
# #             stage2_min_margin=stage2_min_margin,
# #         )

# #         res["auto_candidate_labels"] = candidate_labels
# #         res["input_stage"] = stage
# #         res["input_target_label"] = target_label

# #         return self.apply_lenient_policy(res, target_label)

# #     def evaluate_pronunciation(
# #         self,
# #         target_label: str,
# #         child_audio_path: PathLike,
# #         stage: Optional[int] = None,
# #         topk: int = 5,
# #     ) -> Dict[str, Any]:
# #         normalized_target = normalize_ar(target_label)
# #         if stage is None:
# #             stage = 1 if len(normalized_target) <= 1 else 2

# #         res = self.assess_easy(
# #             audio_path_or_array=child_audio_path,
# #             stage=stage,
# #             target_label=normalized_target,
# #             topk=topk,
# #         )

# #         return {
# #             "target": normalized_target,
# #             "stage": stage,
# #             "is_correct": res.get("status") in {"correct", "lenient_correct"},
# #             "status": res.get("status"),
# #             "reason": res.get("reason"),
# #             "message_ar": res.get("message_ar"),
# #             "score": round(float(res.get("best_score") or 0.0), 4),
# #             "predicted_label": res.get("predicted_label"),
# #             "auto_candidate_labels": res.get("auto_candidate_labels"),
# #             "topk_labels": res.get("topk_labels", []),
# #             "raw_result": res,
# #         }


# # if __name__ == "__main__":


# #     engine = ASREngine()
# #     audio_path = "ض.mp3"   # غيريه سم ملفك
# #     stage = 1              # 1 أو 2
# #     target_label = "س"        # الحرف أو المقطع المطلوت

# #     result = engine.assess_easy(
# #         audio_path_or_array=audio_path,
# #         stage=stage,
# #         target_label=target_label,
# #     )

# #     print("\n========== نتيجة التقييم ==========")
# #     print(f"المرحلة           : {result['stage']}")
# #     print(f"الحرف المطلوب     : {result['target_label']}")
# #     print(f"الحرف المتوقع     : {result['predicted_label']}")
# #     print(f"الحالة            : {result['status']}")
# #     print(f"السبب             : {result['reason']}")
# #     print(f"الرسالة           : {result['message_ar']}")
# #     print(f"أفضل درجة         : {result['best_score']:.4f}")
# #     print(f"ثاني أفضل درجة    : {result['second_score']:.4f}" if result.get("second_score") is not None else "ثاني أفضل درجة    : -")
# #     print(f"الفارق            : {result['margin']:.4f}" if result.get("margin") is not None else "الفارق            : -")

# #     print("\nأفضل 3 نتائج:")
# #     print("-" * 45)
# #     for i, item in enumerate(result.get("topk_labels", [])[:3], start=1):
# #         print(
# #             f"{i}) الحرف: {item['label']} | "
# #             f"الثقة: {item['score']:.4f} | "
# #             f"النافذة: {item.get('window_idx', '-')}"
# #         )
# #     print("-" * 45)

# #     print("هل صحيح؟", result["status"] in ["correct", "lenient_correct"])
# import json
# import os
# import subprocess
# import tempfile
# from collections import defaultdict
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Tuple, Union

# import imageio_ffmpeg
# import librosa
# import numpy as np
# import soundfile as sf
# import torch
# from transformers import Wav2Vec2Model, Wav2Vec2Processor

# try:
#     from .utils import normalize_ar, base_letter, get_candidate_labels
# except ImportError:
#     from utils import normalize_ar, base_letter, get_candidate_labels


# PathLike = Union[str, Path]


# class ASREngine:
#     def __init__(
#         self,
#         bundle_dir: Optional[PathLike] = None,
#         model_name: str = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
#     ):
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"
#         self.model_name = model_name
#         self.bundle_dir = Path(bundle_dir) if bundle_dir else self._default_bundle_dir()

#         print(f"⚙️ Initializing ASR Engine on: {self.device}")
#         self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
#         self.model = Wav2Vec2Model.from_pretrained(
#             self.model_name, use_safetensors=True
#         ).to(self.device)
#         self.model.eval()

#         self.load_bundle()

#     def _default_bundle_dir(self) -> Path:
#         here = Path(__file__).resolve()
#         candidates = [
#             here.parent.parent / "bundle" / "output",
#             here.parent / "bundle" / "output",
#             here.parent / "bundle",
#         ]
#         for cand in candidates:
#             if cand.exists():
#                 return cand
#         return candidates[0]

#     def _resolve_bundle_files(self) -> Tuple[Path, Path]:
#         pairs = [
#             (
#                 self.bundle_dir / "ref_embeddings_stage12.npz",
#                 self.bundle_dir / "ref_embeddings_stage12_meta.json",
#             ),
#             (
#                 self.bundle_dir / "ref_embeddings.npz",
#                 self.bundle_dir / "ref_meta.json",
#             ),
#         ]
#         for npz_path, meta_path in pairs:
#             if npz_path.exists() and meta_path.exists():
#                 return npz_path, meta_path
#         checked = "\n".join(str(p) for pair in pairs for p in pair)
#         raise FileNotFoundError(
#             "Could not find reference bundle files. Checked:\n" + checked
#         )

#     def load_bundle(self) -> None:
#         npz_path, meta_path = self._resolve_bundle_files()

#         with open(meta_path, "r", encoding="utf-8") as f:
#             self.ref_meta: List[Dict[str, Any]] = json.load(f)

#         npz_data = np.load(npz_path)
#         if "E" not in npz_data:
#             raise KeyError(f"Expected key 'E' in {npz_path.name}")

#         emb = np.asarray(npz_data["E"], dtype=np.float32)
#         norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
#         self.ref_emb_n = emb / norms

#         self.idx_by_stage: Dict[int, List[int]] = defaultdict(list)
#         self.idx_by_stage_label: Dict[Tuple[int, str], List[int]] = defaultdict(list)

#         for i, meta in enumerate(self.ref_meta):
#             stage = int(meta.get("stage", 0))
#             label = normalize_ar(meta.get("label", ""))
#             meta["label"] = label
#             self.idx_by_stage[stage].append(i)
#             self.idx_by_stage_label[(stage, label)].append(i)

#         print(f"✅ Loaded {len(self.ref_meta)} reference embeddings successfully.")

#     def _decode_to_wav_if_needed(self, file_path: PathLike, sr: int = 16000) -> Tuple[str, Optional[str]]:
#         src = Path(file_path)
#         needs_ffmpeg_exts = {".m4a", ".aac", ".mp3", ".mp4", ".m4v", ".mov", ".webm"}
#         if src.suffix.lower() not in needs_ffmpeg_exts:
#             return str(src), None

#         fd, temp_wav_name = tempfile.mkstemp(suffix=".wav", prefix="tmp_assess_")
#         os.close(fd)
#         ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
#         subprocess.run(
#             [ffmpeg_exe, "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), temp_wav_name],
#             stdout=subprocess.DEVNULL,
#             stderr=subprocess.DEVNULL,
#             check=True,
#         )
#         return temp_wav_name, temp_wav_name

#     def _load_audio_16k_norm(self, path_or_array: Union[PathLike, np.ndarray], target_sr: int = 16000):
#         if isinstance(path_or_array, (str, Path)):
#             y, sr = sf.read(str(path_or_array), dtype="float32")
#         else:
#             y = np.asarray(path_or_array, dtype=np.float32)
#             sr = target_sr

#         if y.ndim > 1:
#             y = y.mean(axis=1)

#         if sr != target_sr:
#             y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
#             sr = target_sr

#         protect_ms = 120
#         protect_n = int(sr * protect_ms / 1000)

#         onset = y[:protect_n] if len(y) > protect_n else y
#         rest = y[protect_n:] if len(y) > protect_n else np.array([], dtype=np.float32)

#         top_db = 20
#         if len(rest) > int(0.05 * sr):
#             rest_trimmed, _ = librosa.effects.trim(rest, top_db=top_db)
#         else:
#             rest_trimmed = rest

#         y = np.concatenate([onset, rest_trimmed], axis=0)

#         mx = float(np.max(np.abs(y))) if len(y) else 0.0
#         if mx > 1e-8:
#             y = y * (0.98 / mx)

#         return y.astype(np.float32), sr

#     def _split_windows(self, y: np.ndarray, sr: int, win_ms: int = 400, hop_ms: int = 150, rms_min: float = 0.01):
#         win = int(sr * win_ms / 1000)
#         hop = int(sr * hop_ms / 1000)

#         if len(y) <= win:
#             return [y]

#         windows = []
#         for s in range(0, len(y) - win + 1, hop):
#             w = y[s:s + win]
#             rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
#             if rms > rms_min:
#                 windows.append(w)

#         return windows if windows else [y]

#     def embed_waveform(self, y_16k: np.ndarray) -> np.ndarray:
#         inputs = self.processor(
#             y_16k, sampling_rate=16000, return_tensors="pt", padding=True
#         )
#         input_values = inputs.input_values.to(self.device)
#         attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None

#         with torch.no_grad():
#             out = self.model(input_values=input_values, attention_mask=attention_mask)
#             hs = out.last_hidden_state
#             emb = hs.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

#         emb = emb / (np.linalg.norm(emb) + 1e-12)
#         return emb

#     def score_audio_stage12(
#         self,
#         audio_path_or_array: Union[PathLike, np.ndarray],
#         stage: int,
#         target_label: Optional[str] = None,
#         candidate_labels: Optional[List[str]] = None,
#         topk: int = 5,
#     ) -> Dict[str, Any]:
#         assert stage in (1, 2), "stage must be 1 or 2"

#         temp_path = None
#         scoring_input = audio_path_or_array
#         if isinstance(audio_path_or_array, (str, Path)):
#             scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

#         try:
#             y, sr = self._load_audio_16k_norm(scoring_input, 16000)
#             q = self.embed_waveform(y)
#         finally:
#             if temp_path and os.path.exists(temp_path):
#                 os.remove(temp_path)

#         cand_idx: List[int] = []
#         normalized_candidates = None
#         normalized_target = normalize_ar(target_label) if target_label is not None else None

#         if candidate_labels:
#             normalized_candidates = [normalize_ar(x) for x in candidate_labels if normalize_ar(x)]
#             for lab in normalized_candidates:
#                 cand_idx.extend(self.idx_by_stage_label.get((stage, lab), []))
#             cand_idx = sorted(set(cand_idx))
#         else:
#             cand_idx = self.idx_by_stage[stage][:]

#         if len(cand_idx) == 0:
#             return {
#                 "error": "No reference candidates found for the requested stage/candidate_labels",
#                 "stage": stage,
#                 "target_label": normalized_target,
#                 "candidate_labels": normalized_candidates or [],
#             }

#         sims = self.ref_emb_n[cand_idx] @ q
#         order = np.argsort(-sims)

#         best_by_label: Dict[str, Dict[str, Any]] = {}
#         for rank_local in order:
#             idx_ref = cand_idx[int(rank_local)]
#             score = float(sims[int(rank_local)])
#             meta = self.ref_meta[idx_ref]
#             lab = meta["label"]
#             if lab not in best_by_label or score > best_by_label[lab]["score"]:
#                 best_by_label[lab] = {
#                     "label": lab,
#                     "score": score,
#                     "ref_index": idx_ref,
#                     "ref_file": meta.get("filename") or meta.get("audio_path") or meta.get("path"),
#                     "ref_path": meta.get("path") or meta.get("audio_path"),
#                     "stage": int(meta.get("stage", stage)),
#                 }

#         top_labels = sorted(best_by_label.values(), key=lambda x: x["score"], reverse=True)[:topk]
#         best_label = top_labels[0]["label"] if top_labels else None
#         best_score = top_labels[0]["score"] if top_labels else None

#         return {
#             "stage": stage,
#             "target_label": normalized_target,
#             "candidate_labels": normalized_candidates if normalized_candidates is not None else "ALL_STAGE_LABELS",
#             "best_label": best_label,
#             "best_score": best_score,
#             "is_correct": (best_label == normalized_target) if normalized_target is not None else None,
#             "topk_labels": top_labels,
#             "audio_duration_sec": round(len(y) / sr, 3),
#         }

#     def _split_stage2_label(self, label: str):
#         label = normalize_ar(label)
#         if len(label) != 2:
#             return None, None
#         return label[0], label[1]

#     def _all_stage2_labels(self) -> List[str]:
#         labels = sorted({
#             meta["label"]
#             for meta in self.ref_meta
#             if int(meta.get("stage", 0)) == 2 and len(str(meta.get("label", "")).strip()) == 2
#         })
#         return labels

#     def _same_vowel_stage2_labels(self, vowel: str) -> List[str]:
#         return [lab for lab in self._all_stage2_labels() if len(lab) == 2 and lab[1] == vowel]

#     def _same_consonant_stage2_labels(self, consonant: str) -> List[str]:
#         return [consonant + "ا", consonant + "و", consonant + "ي"]

#     def _score_stage2_consonants_across_all_vowels(
#         self,
#         audio_path_or_array,
#         topk: int = 5,
#     ) -> Dict[str, Any]:
#         """
#         Score consonants by taking the best score across:
#           با / بو / بي
#           دا / دو / دي
#           ...
#         """
#         all_stage2 = self._all_stage2_labels()
#         consonant_groups: Dict[str, List[str]] = defaultdict(list)

#         for lab in all_stage2:
#             c, v = self._split_stage2_label(lab)
#             if c and v:
#                 consonant_groups[c].append(lab)

#         scored = []

#         for consonant, labels in consonant_groups.items():
#             res = self.score_audio_stage12(
#                 audio_path_or_array=audio_path_or_array,
#                 stage=2,
#                 target_label=None,
#                 candidate_labels=labels,
#                 topk=3,
#             )

#             if "error" in res:
#                 continue

#             best_label = res.get("best_label")
#             best_score = float(res.get("best_score") or 0.0)

#             scored.append({
#                 "consonant": consonant,
#                 "best_label": best_label,
#                 "score": best_score,
#                 "topk_labels": res.get("topk_labels", []),
#             })

#         scored = sorted(scored, key=lambda x: x["score"], reverse=True)

#         return {
#             "topk_consonants": scored[:topk],
#             "best_consonant": scored[0]["consonant"] if scored else None,
#             "best_score": scored[0]["score"] if scored else None,
#             "best_label": scored[0]["best_label"] if scored else None,
#         }

#     def _hard_stage2_consonant_groups(self) -> Dict[str, List[str]]:
#         return {
#             "ث": ["ث", "س", "ص", "ف"],
#             "س": ["س", "ث", "ص"],
#             "ص": ["ص", "س", "ث"],

#             "ذ": ["ذ", "ز", "ظ", "د"],
#             "ز": ["ز", "ذ", "ظ"],
#             "ظ": ["ظ", "ذ", "ز", "ض"],

#             "ت": ["ت", "ط", "ث"],
#             "ط": ["ط", "ت", "ظ"],

#             "د": ["د", "ض", "ذ"],
#             "ض": ["ض", "د", "ظ"],

#             "ح": ["ح", "ه", "خ"],
#             "ه": ["ه", "ح", "خ"],
#             "خ": ["خ", "ح", "ه"],

#             "ع": ["ع", "ا", "ه", "غ"],
#             "غ": ["غ", "ع", "خ"],

#             "ر": ["ر", "ل", "ز"],
#             "ل": ["ل", "ر", "ن"],
#             "ن": ["ن", "ل", "م"],
#             "م": ["م", "ن", "و"],

#             "ب": ["ب", "ف", "م"],
#             "ف": ["ف", "ب", "ث"],

#             "ق": ["ق", "ك", "غ"],
#             "ك": ["ك", "ق", "ت"],
#         }

#     def _resolve_stage2_hard_consonant_group(
#         self,
#         audio_path_or_array,
#         target_consonant: str,
#         target_vowel: str,
#         topk: int = 5,
#     ) -> Optional[Dict[str, Any]]:
#         """
#         Re-score inside a small hard consonant group with the SAME vowel only.
#         Example:
#           target = ثا
#           group  = [ثا, سا, صا, فا]
#         """
#         groups = self._hard_stage2_consonant_groups()
#         group = groups.get(target_consonant)

#         if not group:
#             return None

#         candidate_labels = []
#         for c in group:
#             lab = c + target_vowel
#             if (2, lab) in self.idx_by_stage_label:
#                 candidate_labels.append(lab)

#         if len(candidate_labels) < 2:
#             return None

#         res = self.score_audio_stage12(
#             audio_path_or_array=audio_path_or_array,
#             stage=2,
#             target_label=target_consonant + target_vowel,
#             candidate_labels=candidate_labels,
#             topk=min(topk, len(candidate_labels)),
#         )

#         if "error" in res:
#             return None

#         topk_labels = res.get("topk_labels", [])
#         best_label = res.get("best_label")
#         best_score = float(res.get("best_score") or 0.0)
#         second_score = float(topk_labels[1]["score"]) if len(topk_labels) > 1 else None
#         margin = (best_score - second_score) if second_score is not None else None

#         return {
#             "best_label": best_label,
#             "best_score": best_score,
#             "second_score": second_score,
#             "margin": margin,
#             "topk_labels": topk_labels,
#             "candidate_labels": candidate_labels,
#         }

#     def assess_stage2_dual(
#         self,
#         audio_path_or_array,
#         target_label: str,
#         topk: int = 5,
#         min_vowel_score: float = 0.90,
#         min_consonant_score: float = 0.92,
#         hard_group_min_margin: float = 0.01,
#     ):
#         target_label = normalize_ar(target_label)
#         tc, tv = self._split_stage2_label(target_label)

#         if not tc or not tv:
#             return {
#                 "status": "error",
#                 "reason": "invalid_stage2_label",
#                 "message_ar": "الهدف في المرحلة الثانية يجب أن يكون مقطعًا من حرفين",
#                 "stage": 2,
#                 "target_label": target_label,
#             }

#         # 1) vowel scoring
#         vowel_candidates = self._same_consonant_stage2_labels(tc)
#         res_vowel = self.score_audio_stage12(
#             audio_path_or_array=audio_path_or_array,
#             stage=2,
#             target_label=target_label,
#             candidate_labels=vowel_candidates,
#             topk=3,
#         )

#         # 2) consonant scoring across all vowels
#         res_consonant = self._score_stage2_consonants_across_all_vowels(
#             audio_path_or_array=audio_path_or_array,
#             topk=topk,
#         )

#         if "error" in res_vowel:
#             return {"status": "error", "reason": "vowel_scoring_error", "message_ar": res_vowel["error"], **res_vowel}

#         pred_vowel_label = res_vowel.get("best_label", "")
#         _, pred_vowel = self._split_stage2_label(pred_vowel_label)

#         pred_consonant_label = res_consonant.get("best_label", "")
#         pred_consonant = res_consonant.get("best_consonant", "")

#         vowel_score = float(res_vowel.get("best_score") or 0.0)
#         consonant_score = float(res_consonant.get("best_score") or 0.0)

#         # 3) hard resolver
#         hard_res = self._resolve_stage2_hard_consonant_group(
#             audio_path_or_array=audio_path_or_array,
#             target_consonant=tc,
#             target_vowel=tv,
#             topk=topk,
#         )

#         if hard_res is not None:
#             hard_best_label = hard_res.get("best_label", "")
#             hard_c, _ = self._split_stage2_label(hard_best_label)

#             if hard_c:
#                 pred_consonant = hard_c
#                 pred_consonant_label = hard_best_label
#                 consonant_score = float(hard_res.get("best_score") or 0.0)
#                 hard_second = hard_res.get("second_score")
#                 hard_margin = hard_res.get("margin")
#                 hard_topk_labels = hard_res.get("topk_labels", [])
#             else:
#                 hard_second = None
#                 hard_margin = None
#                 hard_topk_labels = []
#         else:
#             hard_second = None
#             hard_margin = None
#             hard_topk_labels = []

#         if vowel_score < min_vowel_score or consonant_score < min_consonant_score:
#             status = "unclear"
#             reason = "low_confidence"
#             message_ar = "غير واضح 🔁 أعد التسجيل"
#         else:
#             # إذا داخل hard group والفرق صغير، لا نقبلها كصح
#             if hard_res is not None and pred_consonant == tc and pred_vowel == tv:
#                 if hard_margin is not None and hard_margin < hard_group_min_margin:
#                     status = "unclear"
#                     reason = "hard_group_low_margin"
#                     message_ar = "غير واضح 🔁 الحرف قريب من حرف مشابه"
#                 else:
#                     status = "correct"
#                     reason = "matched_target_stage2_dual"
#                     message_ar = "صحيح ✅"

#             elif pred_consonant == tc and pred_vowel == tv:
#                 status = "correct"
#                 reason = "matched_target_stage2_dual"
#                 message_ar = "صحيح ✅"

#             elif pred_consonant != tc and pred_vowel == tv:
#                 status = "wrong_consonant"
#                 reason = "wrong_consonant"
#                 message_ar = f"خطأ ❌ الحركة صحيحة لكن الحرف مختلف ({pred_consonant_label})"

#             elif pred_consonant == tc and pred_vowel != tv:
#                 status = "wrong_vowel"
#                 reason = "wrong_vowel"
#                 message_ar = f"خطأ ❌ الحرف صحيح لكن الحركة مختلفة ({pred_vowel_label})"

#             else:
#                 status = "wrong_both"
#                 reason = "wrong_both"
#                 combined_pred = (pred_consonant or "?") + (pred_vowel or "?")
#                 message_ar = f"خطأ ❌ الحرف والحركة مختلفان ({combined_pred})"

#         combined_prediction = (pred_consonant or "") + (pred_vowel or "")

#         return {
#             "status": status,
#             "reason": reason,
#             "message_ar": message_ar,
#             "stage": 2,
#             "target_label": target_label,
#             "predicted_label": combined_prediction,
#             "predicted_consonant_label": pred_consonant_label,
#             "predicted_vowel_label": pred_vowel_label,
#             "target_consonant": tc,
#             "target_vowel": tv,
#             "predicted_consonant": pred_consonant,
#             "predicted_vowel": pred_vowel,
#             "vowel_score": vowel_score,
#             "consonant_score": consonant_score,
#             "best_score": consonant_score,
#             "second_score": (
#                 float(hard_second) if hard_second is not None
#                 else float(res_consonant["topk_consonants"][1]["score"]) if len(res_consonant.get("topk_consonants", [])) > 1
#                 else None
#             ),
#             "margin": (
#                 float(hard_margin) if hard_margin is not None
#                 else (
#                     float(res_consonant["topk_consonants"][0]["score"]) - float(res_consonant["topk_consonants"][1]["score"])
#                     if len(res_consonant.get("topk_consonants", [])) > 1 else None
#                 )
#             ),
#             "vowel_topk": res_vowel.get("topk_labels", []),
#             "topk_labels": (
#                 hard_topk_labels if hard_topk_labels
#                 else [
#                     {
#                         "label": item["consonant"],
#                         "score": item["score"],
#                         "ref_file": None,
#                         "ref_path": None,
#                     }
#                     for item in res_consonant.get("topk_consonants", [])
#                 ]
#             ),
#             "audio_duration_sec": res_vowel.get("audio_duration_sec"),
#         }

#     # =========================
#     # Stage 1 logic (unchanged)
#     # =========================
#     def assess_audio_stage12(
#         self,
#         audio_path_or_array,
#         stage: int,
#         target_label: str,
#         candidate_labels,
#         topk: int = 5,
#         min_best_score: Optional[float] = None,
#         min_margin: Optional[float] = None,
#     ):
#         target_label = normalize_ar(target_label)

#         if min_best_score is None:
#             min_best_score = 0.90 if stage == 1 else 0.92
#         if min_margin is None:
#             min_margin = 0.015 if stage == 1 else 0.010

#         res = self.score_audio_stage12(
#             audio_path_or_array=audio_path_or_array,
#             stage=stage,
#             target_label=target_label,
#             candidate_labels=candidate_labels,
#             topk=topk,
#         )

#         if "error" in res:
#             return {"status": "error", "message": res["error"], **res}

#         topk_labels = res.get("topk_labels", [])
#         best_label = res.get("best_label")
#         best_score = float(res.get("best_score") or 0.0)

#         second_score = float(topk_labels[1]["score"]) if len(topk_labels) > 1 else None
#         margin = (best_score - second_score) if second_score is not None else None

#         target_score = None
#         target_rank = None
#         for i, item in enumerate(topk_labels, start=1):
#             if normalize_ar(item.get("label", "")) == target_label:
#                 target_score = float(item.get("score"))
#                 target_rank = i
#                 break

#         if stage == 2:
#             if best_score < min_best_score:
#                 status = "unclear"
#                 reason = "low_confidence"
#                 message_ar = "غير واضح 🔁 أعد التسجيل"
#             elif best_label == target_label:
#                 status = "correct"
#                 reason = "matched_target_stage2"
#                 message_ar = "صحيح ✅"
#             else:
#                 status = "incorrect"
#                 reason = "substitution"
#                 message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"

#             return {
#                 "status": status,
#                 "reason": reason,
#                 "message_ar": message_ar,
#                 "stage": stage,
#                 "target_label": target_label,
#                 "predicted_label": best_label,
#                 "best_score": best_score,
#                 "second_score": second_score,
#                 "margin": margin,
#                 "min_best_score": min_best_score,
#                 "min_margin": min_margin,
#                 "target_score": target_score,
#                 "target_rank": target_rank,
#                 "audio_duration_sec": res.get("audio_duration_sec"),
#                 "topk_labels": topk_labels,
#             }

#         if best_score < min_best_score:
#             status, reason = "unclear", "low_confidence"
#         elif margin is not None and margin < min_margin:
#             status, reason = "unclear", "low_margin"
#         elif best_label == target_label:
#             status, reason = "correct", "matched_target"
#         else:
#             status, reason = "incorrect", "substitution"

#         if status == "correct":
#             message_ar = "صحيح ✅"
#         elif status == "incorrect":
#             message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
#         else:
#             message_ar = "غير واضح 🔁 أعد التسجيل"

#         return {
#             "status": status,
#             "reason": reason,
#             "message_ar": message_ar,
#             "stage": 1,
#             "target_label": target_label,
#             "predicted_label": best_label,
#             "best_score": best_score,
#             "second_score": second_score,
#             "margin": margin,
#             "min_best_score": min_best_score,
#             "min_margin": min_margin,
#             "target_score": target_score,
#             "target_rank": target_rank,
#             "audio_duration_sec": res.get("audio_duration_sec"),
#             "topk_labels": topk_labels,
#         }

#     def apply_lenient_policy(
#         self,
#         result: Dict[str, Any],
#         target_label: str,
#         T_high: float = 0.92,
#         M_high: float = 0.015,
#         T_mid: float = 0.82,
#         G_close: float = 0.02,
#         G_accept: float = 0.06,
#         topk_considered: int = 3,
#     ) -> Dict[str, Any]:
#         if int(result.get("stage", 0)) == 2:
#             return result

#         target_label = normalize_ar(target_label)
#         topk = result.get("topk_labels", [])
#         if not topk:
#             return result

#         best_label = result.get("predicted_label") or result.get("best_label")
#         best_score = float(result.get("best_score", 0.0))
#         margin = result.get("margin", None)
#         margin = float(margin) if margin is not None else None

#         if best_label == target_label and best_score >= T_high and (margin is None or margin >= M_high):
#             result["status"] = "correct"
#             result["reason"] = "matched_target_strict"
#             result["message_ar"] = "صحيح ✅"
#             return result

#         target_score = None
#         for item in topk[:topk_considered]:
#             if normalize_ar(item.get("label", "")) == target_label:
#                 target_score = float(item.get("score"))
#                 break

#         if target_score is None:
#             return result

#         gap = best_score - target_score
#         result["target_score"] = target_score
#         result["gap"] = gap

#         if best_label != target_label and target_score >= T_mid and gap <= G_accept:
#             result["status"] = "lenient_correct"
#             result["reason"] = "target_in_topk_lenient_accept"
#             result["message_ar"] = "قريب جدًا ✅ (مقبول)" if gap <= G_close else "قريب ✅ (مقبول)"

#         return result

#     def assess_stage1_sliding(
#         self,
#         audio_path_or_array: Union[PathLike, np.ndarray],
#         target_label: str,
#         candidate_labels: List[str],
#         topk: int = 5,
#         win_ms: int = 400,
#         hop_ms: int = 150,
#         min_best_score: float = 0.45,
#         min_margin: float = 0.01,
#         accept_if_target_top1_score: float = 0.90,
#     ) -> Dict[str, Any]:
#         target_label = normalize_ar(target_label)
#         bl = base_letter(target_label)
#         plosives = {"ب", "ت", "د", "ك", "ق"}
#         if bl in plosives:
#             win_ms = 280
#             hop_ms = 120
#         else:
#             win_ms = 400
#             hop_ms = 150

#         temp_path = None
#         scoring_input = audio_path_or_array
#         if isinstance(audio_path_or_array, (str, Path)):
#             scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

#         try:
#             y, sr = self._load_audio_16k_norm(scoring_input, 16000)
#         finally:
#             if temp_path and os.path.exists(temp_path):
#                 os.remove(temp_path)

#         windows = self._split_windows(y, sr, win_ms=win_ms, hop_ms=hop_ms, rms_min=0.01)

#         best_per_label: Dict[str, Dict[str, Any]] = {}
#         per_window_preds = []

#         for wi, w in enumerate(windows, start=1):
#             res = self.score_audio_stage12(
#                 audio_path_or_array=w,
#                 stage=1,
#                 target_label=target_label,
#                 candidate_labels=candidate_labels,
#                 topk=topk,
#             )

#             if "error" in res:
#                 return {
#                     "status": "error",
#                     "reason": "scoring_error",
#                     "message_ar": res["error"],
#                     "stage": 1,
#                     "target_label": target_label,
#                     "candidate_labels": candidate_labels,
#                 }

#             per_window_preds.append(
#                 {
#                     "window_idx": wi,
#                     "best_label": res["best_label"],
#                     "best_score": res["best_score"],
#                     "topk_labels": res["topk_labels"],
#                 }
#             )

#             for item in res["topk_labels"]:
#                 lab = item["label"]
#                 sc = float(item["score"])
#                 if lab not in best_per_label or sc > best_per_label[lab]["score"]:
#                     best_per_label[lab] = {
#                         "label": lab,
#                         "score": sc,
#                         "window_idx": wi,
#                         "ref_file": item.get("ref_file"),
#                         "ref_path": item.get("ref_path"),
#                     }

#         ranked = sorted(best_per_label.values(), key=lambda x: x["score"], reverse=True)[:topk]

#         best_label = ranked[0]["label"] if ranked else None
#         best_score = float(ranked[0]["score"]) if ranked else 0.0
#         second_score = float(ranked[1]["score"]) if len(ranked) > 1 else None
#         margin = (best_score - second_score) if second_score is not None else None

#         if best_label == target_label and best_score >= accept_if_target_top1_score:
#             status, reason = "correct", "matched_target_high_score"
#         elif best_score < min_best_score:
#             status, reason = "unclear", "low_confidence"
#         elif margin is not None and margin < min_margin:
#             status, reason = "unclear", "low_margin"
#         elif best_label == target_label:
#             status, reason = "correct", "matched_target"
#         else:
#             status, reason = "incorrect", "substitution"

#         if status == "correct":
#             message_ar = "صحيح ✅"
#         elif status == "incorrect":
#             message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
#         else:
#             message_ar = "غير واضح 🔁 أعد التسجيل"

#         return {
#             "status": status,
#             "reason": reason,
#             "message_ar": message_ar,
#             "stage": 1,
#             "target_label": target_label,
#             "predicted_label": best_label,
#             "best_score": best_score,
#             "second_score": second_score,
#             "margin": margin,
#             "candidate_labels": [normalize_ar(x) for x in candidate_labels],
#             "audio_duration_sec": round(len(y) / sr, 3),
#             "windows_count": len(windows),
#             "window_params": {"win_ms": win_ms, "hop_ms": hop_ms},
#             "topk_labels": ranked,
#             "debug_per_window_preds": per_window_preds,
#             "thresholds": {
#                 "min_best_score": min_best_score,
#                 "min_margin": min_margin,
#                 "accept_if_target_top1_score": accept_if_target_top1_score,
#             },
#         }

#     def assess_stage12_api_like(
#         self,
#         audio_path_or_array: Union[PathLike, np.ndarray],
#         stage: int,
#         target_label: str,
#         candidate_labels: List[str],
#         topk: int = 5,
#         stage1_win_ms: int = 400,
#         stage1_hop_ms: int = 150,
#         stage1_min_best_score: float = 0.45,
#         stage1_min_margin: float = 0.01,
#         stage1_accept_if_target_top1_score: float = 0.90,
#         stage2_min_best_score: float = 0.92,
#         stage2_min_margin: float = 0.001,
#     ) -> Dict[str, Any]:
#         assert stage in (1, 2), "Only stage 1 and 2 are supported"
#         assert isinstance(candidate_labels, list) and len(candidate_labels) > 0, "candidate_labels must be a non-empty list"

#         target_label = normalize_ar(target_label)
#         candidate_labels = [normalize_ar(x) for x in candidate_labels]

#         if stage == 1:
#             return self.assess_stage1_sliding(
#                 audio_path_or_array=audio_path_or_array,
#                 target_label=target_label,
#                 candidate_labels=candidate_labels,
#                 topk=topk,
#                 win_ms=stage1_win_ms,
#                 hop_ms=stage1_hop_ms,
#                 min_best_score=stage1_min_best_score,
#                 min_margin=stage1_min_margin,
#                 accept_if_target_top1_score=stage1_accept_if_target_top1_score,
#             )

#         return self.assess_audio_stage12(
#             audio_path_or_array=audio_path_or_array,
#             stage=2,
#             target_label=target_label,
#             candidate_labels=candidate_labels,
#             topk=topk,
#             min_best_score=stage2_min_best_score,
#             min_margin=stage2_min_margin,
#         )

#     def assess_easy(
#         self,
#         audio_path_or_array: Union[PathLike, np.ndarray],
#         stage: int,
#         target_label: str,
#         topk: int = 5,
#         stage1_min_best_score: Optional[float] = None,
#         stage1_min_margin: Optional[float] = None,
#         stage1_accept_if_target_top1_score: Optional[float] = None,
#         stage2_min_best_score: Optional[float] = None,
#         stage2_min_margin: Optional[float] = None,
#     ) -> Dict[str, Any]:
#         target_label = normalize_ar(target_label)
#         candidate_labels = get_candidate_labels(stage, target_label)

#         if stage1_min_best_score is None:
#             stage1_min_best_score = 0.45
#         if stage1_min_margin is None:
#             stage1_min_margin = 0.01
#         if stage1_accept_if_target_top1_score is None:
#             stage1_accept_if_target_top1_score = 0.90
#         if stage2_min_best_score is None:
#             stage2_min_best_score = 0.92
#         if stage2_min_margin is None:
#             stage2_min_margin = 0.01

#         if stage == 2:
#             res = self.assess_stage2_dual(
#                 audio_path_or_array=audio_path_or_array,
#                 target_label=target_label,
#                 topk=topk,
#             )
#         else:
#             res = self.assess_stage12_api_like(
#                 audio_path_or_array=audio_path_or_array,
#                 stage=stage,
#                 target_label=target_label,
#                 candidate_labels=candidate_labels,
#                 topk=topk,
#                 stage1_min_best_score=stage1_min_best_score,
#                 stage1_min_margin=stage1_min_margin,
#                 stage1_accept_if_target_top1_score=stage1_accept_if_target_top1_score,
#                 stage2_min_best_score=stage2_min_best_score,
#                 stage2_min_margin=stage2_min_margin,
#             )

#         res["auto_candidate_labels"] = candidate_labels
#         res["input_stage"] = stage
#         res["input_target_label"] = target_label

#         return self.apply_lenient_policy(res, target_label)

#     def evaluate_pronunciation(
#         self,
#         target_label: str,
#         child_audio_path: PathLike,
#         stage: Optional[int] = None,
#         topk: int = 5,
#     ) -> Dict[str, Any]:
#         normalized_target = normalize_ar(target_label)
#         if stage is None:
#             stage = 1 if len(normalized_target) <= 1 else 2

#         res = self.assess_easy(
#             audio_path_or_array=child_audio_path,
#             stage=stage,
#             target_label=normalized_target,
#             topk=topk,
#         )

#         return {
#             "target": normalized_target,
#             "stage": stage,
#             "is_correct": res.get("status") in {"correct", "lenient_correct"},
#             "status": res.get("status"),
#             "reason": res.get("reason"),
#             "message_ar": res.get("message_ar"),
#             "score": round(float(res.get("best_score") or 0.0), 4),
#             "predicted_label": res.get("predicted_label"),
#             "auto_candidate_labels": res.get("auto_candidate_labels"),
#             "topk_labels": res.get("topk_labels", []),
#             "raw_result": res,
#         }


# if __name__ == "__main__":
#     engine = ASREngine()
#     audio_path = "ثو.m4a.mp4"   # غيريه
#     stage = 2
#     target_label = "ثو"

#     result = engine.assess_easy(
#         audio_path_or_array=audio_path,
#         stage=stage,
#         target_label=target_label,
#     )

#     print("\n========== نتيجة التقييم ==========")
#     print(f"المرحلة           : {result.get('stage', '-')}")
#     print(f"الحرف المطلوب     : {result.get('target_label', '-')}")
#     print(f"الحرف المتوقع     : {result.get('predicted_label', '-')}")
#     print(f"الحالة            : {result.get('status', '-')}")
#     print(f"السبب             : {result.get('reason', '-')}")
#     print(f"الرسالة           : {result.get('message_ar', result.get('message', '-'))}")

#     best_score = result.get("best_score")
#     second_score = result.get("second_score")
#     margin = result.get("margin")

#     print(f"أفضل درجة         : {best_score:.4f}" if isinstance(best_score, (int, float)) else "أفضل درجة         : -")
#     print(f"ثاني أفضل درجة    : {second_score:.4f}" if isinstance(second_score, (int, float)) else "ثاني أفضل درجة    : -")
#     print(f"الفارق            : {margin:.4f}" if isinstance(margin, (int, float)) else "الفارق            : -")

#     if "predicted_vowel_label" in result:
#         print(f"توقع الحركة        : {result.get('predicted_vowel_label', '-')}")
#     if "predicted_consonant_label" in result:
#         print(f"توقع الحرف         : {result.get('predicted_consonant_label', '-')}")

#     print("\nأفضل 3 نتائج:")
#     print("-" * 45)
#     for i, item in enumerate(result.get("topk_labels", [])[:3], start=1):
#         print(
#             f"{i}) الحرف: {item.get('label', '-')} | "
#             f"الثقة: {item.get('score', 0):.4f} | "
#             f"النافذة: {item.get('window_idx', '-')}"
#         )
#     print("-" * 45)

#     print("هل صحيح؟", result.get("status") in ["correct", "lenient_correct"])
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model, Wav2Vec2Processor

try:
    from .utils import normalize_ar, base_letter, get_candidate_labels
except ImportError:
    from utils import normalize_ar, base_letter, get_candidate_labels


PathLike = Union[str, Path]


class ASREngine:
    def __init__(
        self,
        bundle_dir: Optional[PathLike] = None,
        model_name: str = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.bundle_dir = Path(bundle_dir) if bundle_dir else self._default_bundle_dir()

        print(f"⚙️ Initializing ASR Engine on: {self.device}")
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self.model = Wav2Vec2Model.from_pretrained(
            self.model_name, use_safetensors=True
        ).to(self.device)
        self.model.eval()

        self.load_bundle()

    def _default_bundle_dir(self) -> Path:
        here = Path(__file__).resolve()
        candidates = [
            here.parent.parent / "bundle" / "output",
            here.parent / "bundle" / "output",
            here.parent / "bundle",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return candidates[0]

    def _resolve_bundle_files(self) -> Tuple[Path, Path]:
        pairs = [
            (
                self.bundle_dir / "ref_embeddings_stage12.npz",
                self.bundle_dir / "ref_embeddings_stage12_meta.json",
            ),
            (
                self.bundle_dir / "ref_embeddings.npz",
                self.bundle_dir / "ref_meta.json",
            ),
        ]
        for npz_path, meta_path in pairs:
            if npz_path.exists() and meta_path.exists():
                return npz_path, meta_path
        checked = "\n".join(str(p) for pair in pairs for p in pair)
        raise FileNotFoundError(
            "Could not find reference bundle files. Checked:\n" + checked
        )

    def load_bundle(self) -> None:
        npz_path, meta_path = self._resolve_bundle_files()

        with open(meta_path, "r", encoding="utf-8") as f:
            self.ref_meta: List[Dict[str, Any]] = json.load(f)

        npz_data = np.load(npz_path)
        if "E" not in npz_data:
            raise KeyError(f"Expected key 'E' in {npz_path.name}")

        emb = np.asarray(npz_data["E"], dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        self.ref_emb_n = emb / norms

        self.idx_by_stage: Dict[int, List[int]] = defaultdict(list)
        self.idx_by_stage_label: Dict[Tuple[int, str], List[int]] = defaultdict(list)

        for i, meta in enumerate(self.ref_meta):
            stage = int(meta.get("stage", 0))
            label = normalize_ar(meta.get("label", ""))
            meta["label"] = label
            self.idx_by_stage[stage].append(i)
            self.idx_by_stage_label[(stage, label)].append(i)

        print(f"✅ Loaded {len(self.ref_meta)} reference embeddings successfully.")

    def _decode_to_wav_if_needed(self, file_path: PathLike, sr: int = 16000) -> Tuple[str, Optional[str]]:
        src = Path(file_path)
        needs_ffmpeg_exts = {".m4a", ".aac", ".mp3", ".mp4", ".m4v", ".mov", ".webm"}
        if src.suffix.lower() not in needs_ffmpeg_exts:
            return str(src), None

        fd, temp_wav_name = tempfile.mkstemp(suffix=".wav", prefix="tmp_assess_")
        os.close(fd)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), temp_wav_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return temp_wav_name, temp_wav_name

    def _load_audio_16k_norm(self, path_or_array: Union[PathLike, np.ndarray], target_sr: int = 16000):
        if isinstance(path_or_array, (str, Path)):
            y, sr = sf.read(str(path_or_array), dtype="float32")
        else:
            y = np.asarray(path_or_array, dtype=np.float32)
            sr = target_sr

        if y.ndim > 1:
            y = y.mean(axis=1)

        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        protect_ms = 120
        protect_n = int(sr * protect_ms / 1000)

        onset = y[:protect_n] if len(y) > protect_n else y
        rest = y[protect_n:] if len(y) > protect_n else np.array([], dtype=np.float32)

        top_db = 20
        if len(rest) > int(0.05 * sr):
            rest_trimmed, _ = librosa.effects.trim(rest, top_db=top_db)
        else:
            rest_trimmed = rest

        y = np.concatenate([onset, rest_trimmed], axis=0)

        mx = float(np.max(np.abs(y))) if len(y) else 0.0
        if mx > 1e-8:
            y = y * (0.98 / mx)

        return y.astype(np.float32), sr

    def _split_windows(self, y: np.ndarray, sr: int, win_ms: int = 400, hop_ms: int = 150, rms_min: float = 0.01):
        win = int(sr * win_ms / 1000)
        hop = int(sr * hop_ms / 1000)

        if len(y) <= win:
            return [y]

        windows = []
        for s in range(0, len(y) - win + 1, hop):
            w = y[s:s + win]
            rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
            if rms > rms_min:
                windows.append(w)

        return windows if windows else [y]

    def embed_waveform(self, y_16k: np.ndarray) -> np.ndarray:
        inputs = self.processor(
            y_16k, sampling_rate=16000, return_tensors="pt", padding=True
        )
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None

        with torch.no_grad():
            out = self.model(input_values=input_values, attention_mask=attention_mask)
            hs = out.last_hidden_state
            emb = hs.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb

    def score_audio_stage12(
        self,
        audio_path_or_array: Union[PathLike, np.ndarray],
        stage: int,
        target_label: Optional[str] = None,
        candidate_labels: Optional[List[str]] = None,
        topk: int = 5,
    ) -> Dict[str, Any]:
        assert stage in (1, 2), "stage must be 1 or 2"

        temp_path = None
        scoring_input = audio_path_or_array
        if isinstance(audio_path_or_array, (str, Path)):
            scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

        try:
            y, sr = self._load_audio_16k_norm(scoring_input, 16000)
            q = self.embed_waveform(y)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        cand_idx: List[int] = []
        normalized_candidates = None
        normalized_target = normalize_ar(target_label) if target_label is not None else None

        if candidate_labels:
            normalized_candidates = [normalize_ar(x) for x in candidate_labels if normalize_ar(x)]
            for lab in normalized_candidates:
                cand_idx.extend(self.idx_by_stage_label.get((stage, lab), []))
            cand_idx = sorted(set(cand_idx))
        else:
            cand_idx = self.idx_by_stage[stage][:]

        if len(cand_idx) == 0:
            return {
                "error": "No reference candidates found for the requested stage/candidate_labels",
                "stage": stage,
                "target_label": normalized_target,
                "candidate_labels": normalized_candidates or [],
            }

        sims = self.ref_emb_n[cand_idx] @ q
        order = np.argsort(-sims)

        best_by_label: Dict[str, Dict[str, Any]] = {}
        for rank_local in order:
            idx_ref = cand_idx[int(rank_local)]
            score = float(sims[int(rank_local)])
            meta = self.ref_meta[idx_ref]
            lab = meta["label"]
            if lab not in best_by_label or score > best_by_label[lab]["score"]:
                best_by_label[lab] = {
                    "label": lab,
                    "score": score,
                    "ref_index": idx_ref,
                    "ref_file": meta.get("filename") or meta.get("audio_path") or meta.get("path"),
                    "ref_path": meta.get("path") or meta.get("audio_path"),
                    "stage": int(meta.get("stage", stage)),
                }

        top_labels = sorted(best_by_label.values(), key=lambda x: x["score"], reverse=True)[:topk]
        best_label = top_labels[0]["label"] if top_labels else None
        best_score = top_labels[0]["score"] if top_labels else None

        return {
            "stage": stage,
            "target_label": normalized_target,
            "candidate_labels": normalized_candidates if normalized_candidates is not None else "ALL_STAGE_LABELS",
            "best_label": best_label,
            "best_score": best_score,
            "is_correct": (best_label == normalized_target) if normalized_target is not None else None,
            "topk_labels": top_labels,
            "audio_duration_sec": round(len(y) / sr, 3),
        }

    def _split_stage2_label(self, label: str):
        label = normalize_ar(label)
        if len(label) != 2:
            return None, None
        return label[0], label[1]

    def _all_stage2_labels(self) -> List[str]:
        labels = sorted({
            meta["label"]
            for meta in self.ref_meta
            if int(meta.get("stage", 0)) == 2 and len(str(meta.get("label", "")).strip()) == 2
        })
        return labels

    def _same_vowel_stage2_labels(self, vowel: str) -> List[str]:
        return [lab for lab in self._all_stage2_labels() if len(lab) == 2 and lab[1] == vowel]

    def _same_consonant_stage2_labels(self, consonant: str) -> List[str]:
        return [consonant + "ا", consonant + "و", consonant + "ي"]

    def _score_stage2_consonants_across_all_vowels(
        self,
        audio_path_or_array,
        topk: int = 5,
    ) -> Dict[str, Any]:
        """
        Score consonants by taking the best score across:
          با / بو / بي
          دا / دو / دي
          ...
        """
        all_stage2 = self._all_stage2_labels()
        consonant_groups: Dict[str, List[str]] = defaultdict(list)

        for lab in all_stage2:
            c, v = self._split_stage2_label(lab)
            if c and v:
                consonant_groups[c].append(lab)

        scored = []

        for consonant, labels in consonant_groups.items():
            res = self.score_audio_stage12(
                audio_path_or_array=audio_path_or_array,
                stage=2,
                target_label=None,
                candidate_labels=labels,
                topk=3,
            )

            if "error" in res:
                continue

            best_label = res.get("best_label")
            best_score = float(res.get("best_score") or 0.0)

            scored.append({
                "consonant": consonant,
                "best_label": best_label,
                "score": best_score,
                "topk_labels": res.get("topk_labels", []),
            })

        scored = sorted(scored, key=lambda x: x["score"], reverse=True)

        return {
            "topk_consonants": scored[:topk],
            "best_consonant": scored[0]["consonant"] if scored else None,
            "best_score": scored[0]["score"] if scored else None,
            "best_label": scored[0]["best_label"] if scored else None,
        }

    def _hard_stage2_consonant_groups(self) -> Dict[str, List[str]]:
        return {
            "ث": ["ث", "س"],
            "س": ["س", "ث", "ص"],
            "ص": ["ص", "س"],

            "ذ": ["ذ", "ز", "ظ", "د"],
            "ز": ["ز", "ذ", "ظ"],
            "ظ": ["ظ", "ذ", "ز", "ض"],

            "ت": ["ت", "ط", "ث"],
            "ط": ["ط", "ت", "ظ"],

            "د": ["د", "ض", "ذ"],
            "ض": ["ض", "د", "ظ"],

            "ح": ["ح", "ه", "خ"],
            "ه": ["ه", "ح", "خ"],
            "خ": ["خ", "ح", "ه"],

            "ع": ["ع", "ا", "ه", "غ"],
            "غ": ["غ", "ع", "خ"],

            "ر": ["ر", "ل", "ز"],
            "ل": ["ل", "ر", "ن"],
            "ن": ["ن", "ل", "م"],
            "م": ["م", "ن", "و"],

            "ب": ["ب", "ف", "م"],
            "ف": ["ف", "ب", "ث"],

            "ق": ["ق", "ك", "غ"],
            "ك": ["ك", "ق", "ت"],
        }

    def _resolve_stage2_hard_consonant_group(
        self,
        audio_path_or_array,
        target_consonant: str,
        target_vowel: str,
        topk: int = 5,
    ) -> Optional[Dict[str, Any]]:
        """
        Re-score inside a small hard consonant group with the SAME vowel only.
        Example:
          target = ثا
          group  = [ثا, سا, صا, فا]
        """
        groups = self._hard_stage2_consonant_groups()
        group = groups.get(target_consonant)

        if not group:
            return None

        candidate_labels = []
        for c in group:
            lab = c + target_vowel
            if (2, lab) in self.idx_by_stage_label:
                candidate_labels.append(lab)

        if len(candidate_labels) < 2:
            return None

        res = self.score_audio_stage12(
            audio_path_or_array=audio_path_or_array,
            stage=2,
            target_label=target_consonant + target_vowel,
            candidate_labels=candidate_labels,
            topk=min(topk, len(candidate_labels)),
        )

        if "error" in res:
            return None

        topk_labels = res.get("topk_labels", [])
        best_label = res.get("best_label")
        best_score = float(res.get("best_score") or 0.0)
        second_score = float(topk_labels[1]["score"]) if len(topk_labels) > 1 else None
        margin = (best_score - second_score) if second_score is not None else None

        return {
            "best_label": best_label,
            "best_score": best_score,
            "second_score": second_score,
            "margin": margin,
            "topk_labels": topk_labels,
            "candidate_labels": candidate_labels,
        }

    def assess_stage2_dual(
        self,
        audio_path_or_array,
        target_label: str,
        topk: int = 5,
        min_vowel_score: float = 0.90,
        min_consonant_score: float = 0.92,
        hard_group_min_margin: float = 0.015,
    ):
        target_label = normalize_ar(target_label)
        tc, tv = self._split_stage2_label(target_label)

        if not tc or not tv:
            return {
                "status": "error",
                "reason": "invalid_stage2_label",
                "message_ar": "الهدف في المرحلة الثانية يجب أن يكون مقطعًا من حرفين",
                "stage": 2,
                "target_label": target_label,
            }

        # 1) vowel scoring
        vowel_candidates = self._same_consonant_stage2_labels(tc)
        res_vowel = self.score_audio_stage12(
            audio_path_or_array=audio_path_or_array,
            stage=2,
            target_label=target_label,
            candidate_labels=vowel_candidates,
            topk=3,
        )

        # 2) consonant scoring across all vowels
        res_consonant = self._score_stage2_consonants_across_all_vowels(
            audio_path_or_array=audio_path_or_array,
            topk=topk,
        )

        if "error" in res_vowel:
            return {"status": "error", "reason": "vowel_scoring_error", "message_ar": res_vowel["error"], **res_vowel}

        pred_vowel_label = res_vowel.get("best_label", "")
        _, pred_vowel = self._split_stage2_label(pred_vowel_label)

        pred_consonant_label = res_consonant.get("best_label", "")
        pred_consonant = res_consonant.get("best_consonant", "")

        vowel_score = float(res_vowel.get("best_score") or 0.0)
        consonant_score = float(res_consonant.get("best_score") or 0.0)

        # 3) hard resolver
        hard_res = self._resolve_stage2_hard_consonant_group(
            audio_path_or_array=audio_path_or_array,
            target_consonant=tc,
            target_vowel=tv,
            topk=topk,
        )

        if hard_res is not None:
            hard_best_label = hard_res.get("best_label", "")
            hard_c, _ = self._split_stage2_label(hard_best_label)

            if hard_c:
                pred_consonant = hard_c
                pred_consonant_label = hard_best_label
                consonant_score = float(hard_res.get("best_score") or 0.0)
                hard_second = hard_res.get("second_score")
                hard_margin = hard_res.get("margin")
                hard_topk_labels = hard_res.get("topk_labels", [])
            else:
                hard_second = None
                hard_margin = None
                hard_topk_labels = []
        else:
            hard_second = None
            hard_margin = None
            hard_topk_labels = []

        if vowel_score < min_vowel_score or consonant_score < min_consonant_score:
            status = "unclear"
            reason = "low_confidence"
            message_ar = "غير واضح 🔁 أعد التسجيل"
        else:
            # إذا داخل hard group والفرق صغير، لا نقبلها كصح
            if hard_res is not None and pred_consonant == tc and pred_vowel == tv:
                if hard_margin is not None and hard_margin < hard_group_min_margin:
                    status = "unclear"
                    reason = "hard_group_low_margin"
                    message_ar = "غير واضح 🔁 الحرف قريب من حرف مشابه"
                else:
                    status = "correct"
                    reason = "matched_target_stage2_dual"
                    message_ar = "صحيح ✅"

            elif pred_consonant == tc and pred_vowel == tv:
                status = "correct"
                reason = "matched_target_stage2_dual"
                message_ar = "صحيح ✅"

            elif pred_consonant != tc and pred_vowel == tv:
                status = "wrong_consonant"
                reason = "wrong_consonant"
                message_ar = f"خطأ ❌ الحركة صحيحة لكن الحرف مختلف ({pred_consonant_label})"

            elif pred_consonant == tc and pred_vowel != tv:
                status = "wrong_vowel"
                reason = "wrong_vowel"
                message_ar = f"خطأ ❌ الحرف صحيح لكن الحركة مختلفة ({pred_vowel_label})"

            else:
                status = "wrong_both"
                reason = "wrong_both"
                combined_pred = (pred_consonant or "?") + (pred_vowel or "?")
                message_ar = f"خطأ ❌ الحرف والحركة مختلفان ({combined_pred})"

        combined_prediction = (pred_consonant or "") + (pred_vowel or "")

        return {
            "status": status,
            "reason": reason,
            "message_ar": message_ar,
            "stage": 2,
            "target_label": target_label,
            "predicted_label": combined_prediction,
            "predicted_consonant_label": pred_consonant_label,
            "predicted_vowel_label": pred_vowel_label,
            "target_consonant": tc,
            "target_vowel": tv,
            "predicted_consonant": pred_consonant,
            "predicted_vowel": pred_vowel,
            "vowel_score": vowel_score,
            "consonant_score": consonant_score,
            "best_score": consonant_score,
            "second_score": (
                float(hard_second) if hard_second is not None
                else float(res_consonant["topk_consonants"][1]["score"]) if len(res_consonant.get("topk_consonants", [])) > 1
                else None
            ),
            "margin": (
                float(hard_margin) if hard_margin is not None
                else (
                    float(res_consonant["topk_consonants"][0]["score"]) - float(res_consonant["topk_consonants"][1]["score"])
                    if len(res_consonant.get("topk_consonants", [])) > 1 else None
                )
            ),
            "vowel_topk": res_vowel.get("topk_labels", []),
            "topk_labels": (
                hard_topk_labels if hard_topk_labels
                else [
                    {
                        "label": item["consonant"],
                        "score": item["score"],
                        "ref_file": None,
                        "ref_path": None,
                    }
                    for item in res_consonant.get("topk_consonants", [])
                ]
            ),
            "audio_duration_sec": res_vowel.get("audio_duration_sec"),
        }

    # =========================
    # Stage 1 logic (unchanged)
    # =========================
    def assess_audio_stage12(
        self,
        audio_path_or_array,
        stage: int,
        target_label: str,
        candidate_labels,
        topk: int = 5,
        min_best_score: Optional[float] = None,
        min_margin: Optional[float] = None,
    ):
        target_label = normalize_ar(target_label)

        if min_best_score is None:
            min_best_score = 0.90 if stage == 1 else 0.92
        if min_margin is None:
            min_margin = 0.015 if stage == 1 else 0.010

        res = self.score_audio_stage12(
            audio_path_or_array=audio_path_or_array,
            stage=stage,
            target_label=target_label,
            candidate_labels=candidate_labels,
            topk=topk,
        )

        if "error" in res:
            return {"status": "error", "message": res["error"], **res}

        topk_labels = res.get("topk_labels", [])
        best_label = res.get("best_label")
        best_score = float(res.get("best_score") or 0.0)

        second_score = float(topk_labels[1]["score"]) if len(topk_labels) > 1 else None
        margin = (best_score - second_score) if second_score is not None else None

        target_score = None
        target_rank = None
        for i, item in enumerate(topk_labels, start=1):
            if normalize_ar(item.get("label", "")) == target_label:
                target_score = float(item.get("score"))
                target_rank = i
                break

        if stage == 2:
            if best_score < min_best_score:
                status = "unclear"
                reason = "low_confidence"
                message_ar = "غير واضح 🔁 أعد التسجيل"
            elif best_label == target_label:
                status = "correct"
                reason = "matched_target_stage2"
                message_ar = "صحيح ✅"
            else:
                status = "incorrect"
                reason = "substitution"
                message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"

            return {
                "status": status,
                "reason": reason,
                "message_ar": message_ar,
                "stage": stage,
                "target_label": target_label,
                "predicted_label": best_label,
                "best_score": best_score,
                "second_score": second_score,
                "margin": margin,
                "min_best_score": min_best_score,
                "min_margin": min_margin,
                "target_score": target_score,
                "target_rank": target_rank,
                "audio_duration_sec": res.get("audio_duration_sec"),
                "topk_labels": topk_labels,
            }

        if best_score < min_best_score:
            status, reason = "unclear", "low_confidence"
        elif margin is not None and margin < min_margin:
            status, reason = "unclear", "low_margin"
        elif best_label == target_label:
            status, reason = "correct", "matched_target"
        else:
            status, reason = "incorrect", "substitution"

        if status == "correct":
            message_ar = "صحيح ✅"
        elif status == "incorrect":
            message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
        else:
            message_ar = "غير واضح 🔁 أعد التسجيل"

        return {
            "status": status,
            "reason": reason,
            "message_ar": message_ar,
            "stage": 1,
            "target_label": target_label,
            "predicted_label": best_label,
            "best_score": best_score,
            "second_score": second_score,
            "margin": margin,
            "min_best_score": min_best_score,
            "min_margin": min_margin,
            "target_score": target_score,
            "target_rank": target_rank,
            "audio_duration_sec": res.get("audio_duration_sec"),
            "topk_labels": topk_labels,
        }

    def apply_lenient_policy(
        self,
        result: Dict[str, Any],
        target_label: str,
        T_high: float = 0.92,
        M_high: float = 0.015,
        T_mid: float = 0.82,
        G_close: float = 0.02,
        G_accept: float = 0.06,
        topk_considered: int = 3,
    ) -> Dict[str, Any]:
        if int(result.get("stage", 0)) == 2:
            return result

        target_label = normalize_ar(target_label)
        topk = result.get("topk_labels", [])
        if not topk:
            return result

        best_label = result.get("predicted_label") or result.get("best_label")
        best_score = float(result.get("best_score", 0.0))
        margin = result.get("margin", None)
        margin = float(margin) if margin is not None else None

        if best_label == target_label and best_score >= T_high and (margin is None or margin >= M_high):
            result["status"] = "correct"
            result["reason"] = "matched_target_strict"
            result["message_ar"] = "صحيح ✅"
            return result

        target_score = None
        for item in topk[:topk_considered]:
            if normalize_ar(item.get("label", "")) == target_label:
                target_score = float(item.get("score"))
                break

        if target_score is None:
            return result

        gap = best_score - target_score
        result["target_score"] = target_score
        result["gap"] = gap

        if best_label != target_label and target_score >= T_mid and gap <= G_accept:
            result["status"] = "lenient_correct"
            result["reason"] = "target_in_topk_lenient_accept"
            result["message_ar"] = "قريب جدًا ✅ (مقبول)" if gap <= G_close else "قريب ✅ (مقبول)"

        return result

    def assess_stage1_sliding(
        self,
        audio_path_or_array: Union[PathLike, np.ndarray],
        target_label: str,
        candidate_labels: List[str],
        topk: int = 5,
        win_ms: int = 400,
        hop_ms: int = 150,
        min_best_score: float = 0.45,
        min_margin: float = 0.01,
        accept_if_target_top1_score: float = 0.90,
    ) -> Dict[str, Any]:
        target_label = normalize_ar(target_label)
        bl = base_letter(target_label)
        plosives = {"ب", "ت", "د", "ك", "ق"}
        if bl in plosives:
            win_ms = 280
            hop_ms = 120
        else:
            win_ms = 400
            hop_ms = 150

        temp_path = None
        scoring_input = audio_path_or_array
        if isinstance(audio_path_or_array, (str, Path)):
            scoring_input, temp_path = self._decode_to_wav_if_needed(audio_path_or_array)

        try:
            y, sr = self._load_audio_16k_norm(scoring_input, 16000)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        windows = self._split_windows(y, sr, win_ms=win_ms, hop_ms=hop_ms, rms_min=0.01)

        best_per_label: Dict[str, Dict[str, Any]] = {}
        per_window_preds = []

        for wi, w in enumerate(windows, start=1):
            res = self.score_audio_stage12(
                audio_path_or_array=w,
                stage=1,
                target_label=target_label,
                candidate_labels=candidate_labels,
                topk=topk,
            )

            if "error" in res:
                return {
                    "status": "error",
                    "reason": "scoring_error",
                    "message_ar": res["error"],
                    "stage": 1,
                    "target_label": target_label,
                    "candidate_labels": candidate_labels,
                }

            per_window_preds.append(
                {
                    "window_idx": wi,
                    "best_label": res["best_label"],
                    "best_score": res["best_score"],
                    "topk_labels": res["topk_labels"],
                }
            )

            for item in res["topk_labels"]:
                lab = item["label"]
                sc = float(item["score"])
                if lab not in best_per_label or sc > best_per_label[lab]["score"]:
                    best_per_label[lab] = {
                        "label": lab,
                        "score": sc,
                        "window_idx": wi,
                        "ref_file": item.get("ref_file"),
                        "ref_path": item.get("ref_path"),
                    }

        ranked = sorted(best_per_label.values(), key=lambda x: x["score"], reverse=True)[:topk]

        best_label = ranked[0]["label"] if ranked else None
        best_score = float(ranked[0]["score"]) if ranked else 0.0
        second_score = float(ranked[1]["score"]) if len(ranked) > 1 else None
        margin = (best_score - second_score) if second_score is not None else None

        if best_label == target_label and best_score >= accept_if_target_top1_score:
            status, reason = "correct", "matched_target_high_score"
        elif best_score < min_best_score:
            status, reason = "unclear", "low_confidence"
        elif margin is not None and margin < min_margin:
            status, reason = "unclear", "low_margin"
        elif best_label == target_label:
            status, reason = "correct", "matched_target"
        else:
            status, reason = "incorrect", "substitution"

        if status == "correct":
            message_ar = "صحيح ✅"
        elif status == "incorrect":
            message_ar = f"خطأ ❌ (الأقرب أنك قلت: {best_label})"
        else:
            message_ar = "غير واضح 🔁 أعد التسجيل"

        return {
            "status": status,
            "reason": reason,
            "message_ar": message_ar,
            "stage": 1,
            "target_label": target_label,
            "predicted_label": best_label,
            "best_score": best_score,
            "second_score": second_score,
            "margin": margin,
            "candidate_labels": [normalize_ar(x) for x in candidate_labels],
            "audio_duration_sec": round(len(y) / sr, 3),
            "windows_count": len(windows),
            "window_params": {"win_ms": win_ms, "hop_ms": hop_ms},
            "topk_labels": ranked,
            "debug_per_window_preds": per_window_preds,
            "thresholds": {
                "min_best_score": min_best_score,
                "min_margin": min_margin,
                "accept_if_target_top1_score": accept_if_target_top1_score,
            },
        }

    def assess_stage12_api_like(
        self,
        audio_path_or_array: Union[PathLike, np.ndarray],
        stage: int,
        target_label: str,
        candidate_labels: List[str],
        topk: int = 5,
        stage1_win_ms: int = 400,
        stage1_hop_ms: int = 150,
        stage1_min_best_score: float = 0.45,
        stage1_min_margin: float = 0.01,
        stage1_accept_if_target_top1_score: float = 0.90,
        stage2_min_best_score: float = 0.92,
        stage2_min_margin: float = 0.001,
    ) -> Dict[str, Any]:
        assert stage in (1, 2), "Only stage 1 and 2 are supported"
        assert isinstance(candidate_labels, list) and len(candidate_labels) > 0, "candidate_labels must be a non-empty list"

        target_label = normalize_ar(target_label)
        candidate_labels = [normalize_ar(x) for x in candidate_labels]

        if stage == 1:
            return self.assess_stage1_sliding(
                audio_path_or_array=audio_path_or_array,
                target_label=target_label,
                candidate_labels=candidate_labels,
                topk=topk,
                win_ms=stage1_win_ms,
                hop_ms=stage1_hop_ms,
                min_best_score=stage1_min_best_score,
                min_margin=stage1_min_margin,
                accept_if_target_top1_score=stage1_accept_if_target_top1_score,
            )

        return self.assess_audio_stage12(
            audio_path_or_array=audio_path_or_array,
            stage=2,
            target_label=target_label,
            candidate_labels=candidate_labels,
            topk=topk,
            min_best_score=stage2_min_best_score,
            min_margin=stage2_min_margin,
        )

    def assess_easy(
        self,
        audio_path_or_array: Union[PathLike, np.ndarray],
        stage: int,
        target_label: str,
        topk: int = 5,
        stage1_min_best_score: Optional[float] = None,
        stage1_min_margin: Optional[float] = None,
        stage1_accept_if_target_top1_score: Optional[float] = None,
        stage2_min_best_score: Optional[float] = None,
        stage2_min_margin: Optional[float] = None,
    ) -> Dict[str, Any]:
        target_label = normalize_ar(target_label)
        candidate_labels = get_candidate_labels(stage, target_label)

        if stage1_min_best_score is None:
            stage1_min_best_score = 0.45
        if stage1_min_margin is None:
            stage1_min_margin = 0.01
        if stage1_accept_if_target_top1_score is None:
            stage1_accept_if_target_top1_score = 0.90
        if stage2_min_best_score is None:
            stage2_min_best_score = 0.92
        if stage2_min_margin is None:
            stage2_min_margin = 0.01

        if stage == 2:
            res = self.assess_stage2_dual(
                audio_path_or_array=audio_path_or_array,
                target_label=target_label,
                topk=topk,
            )
        else:
            res = self.assess_stage12_api_like(
                audio_path_or_array=audio_path_or_array,
                stage=stage,
                target_label=target_label,
                candidate_labels=candidate_labels,
                topk=topk,
                stage1_min_best_score=stage1_min_best_score,
                stage1_min_margin=stage1_min_margin,
                stage1_accept_if_target_top1_score=stage1_accept_if_target_top1_score,
                stage2_min_best_score=stage2_min_best_score,
                stage2_min_margin=stage2_min_margin,
            )

        res["auto_candidate_labels"] = candidate_labels
        res["input_stage"] = stage
        res["input_target_label"] = target_label

        return self.apply_lenient_policy(res, target_label)

    def evaluate_pronunciation(
        self,
        target_label: str,
        child_audio_path: PathLike,
        stage: Optional[int] = None,
        topk: int = 5,
    ) -> Dict[str, Any]:
        normalized_target = normalize_ar(target_label)
        if stage is None:
            stage = 1 if len(normalized_target) <= 1 else 2

        res = self.assess_easy(
            audio_path_or_array=child_audio_path,
            stage=stage,
            target_label=normalized_target,
            topk=topk,
        )

        return {
            "target": normalized_target,
            "stage": stage,
            "is_correct": res.get("status") in {"correct", "lenient_correct"},
            "status": res.get("status"),
            "reason": res.get("reason"),
            "message_ar": res.get("message_ar"),
            "score": round(float(res.get("best_score") or 0.0), 4),
            "predicted_label": res.get("predicted_label"),
            "auto_candidate_labels": res.get("auto_candidate_labels"),
            "topk_labels": res.get("topk_labels", []),
            "raw_result": res,
        }


if __name__ == "__main__":
    engine = ASREngine()
    audio_path = "ثو.mp3"  
    stage = 2
    target_label ="ثو"

    result = engine.assess_easy(
                                
        audio_path_or_array=audio_path,
        stage=stage,
        target_label=target_label,
    )

    print("\n========== نتيجة التقييم ==========")
    print(f"المرحلة           : {result.get('stage', '-')}")
    print(f"الحرف المطلوب     : {result.get('target_label', '-')}")
    print(f"الحرف المتوقع     : {result.get('predicted_label', '-')}")
    print(f"الحالة            : {result.get('status', '-')}")
    print(f"السبب             : {result.get('reason', '-')}")
    print(f"الرسالة           : {result.get('message_ar', result.get('message', '-'))}")

    best_score = result.get("best_score")
    second_score = result.get("second_score")
    margin = result.get("margin")

    print(f"أفضل درجة         : {best_score:.4f}" if isinstance(best_score, (int, float)) else "أفضل درجة         : -")
    print(f"ثاني أفضل درجة    : {second_score:.4f}" if isinstance(second_score, (int, float)) else "ثاني أفضل درجة    : -")
    print(f"الفارق            : {margin:.4f}" if isinstance(margin, (int, float)) else "الفارق            : -")

    if "predicted_vowel_label" in result:
        print(f"توقع الحركة        : {result.get('predicted_vowel_label', '-')}")
    if "predicted_consonant_label" in result:
        print(f"توقع الحرف         : {result.get('predicted_consonant_label', '-')}")

    print("\nأفضل 3 نتائج:")
    print("-" * 45)
    for i, item in enumerate(result.get("topk_labels", [])[:3], start=1):
        print(
            f"{i}) الحرف: {item.get('label', '-')} | "
            f"الثقة: {item.get('score', 0):.4f} | "
            f"النافذة: {item.get('window_idx', '-')}"
        )
    print("-" * 45)

    print("هل صحيح؟", result.get("status") in ["correct", "lenient_correct"])
