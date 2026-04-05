from engine import ASREngine

engine = ASREngine()

def split_stage2(label):
    label = str(label).strip()
    if len(label) != 2:
        return "", ""
    return label[0], label[1]

def all_same_vowel_labels(engine, vowel):
    labels = sorted({
        m["label"]
        for m in engine.ref_meta
        if int(m.get("stage", 0)) == 2 and str(m.get("label", "")).endswith(vowel)
    })
    return labels

audio_path = "test_tho.mp4"  # غيريه
target_label = "ثو"

tc, tv = split_stage2(target_label)

same_consonant_labels = [tc + "ا", tc + "و", tc + "ي"]
same_vowel_labels = all_same_vowel_labels(engine, tv)

print("same_consonant_labels:", same_consonant_labels)
print("same_vowel_labels:", same_vowel_labels)

res_vowel = engine.score_audio_stage12(
    audio_path_or_array=audio_path,
    stage=2,
    target_label=target_label,
    candidate_labels=same_consonant_labels,
    topk=3,
)

res_consonant = engine.score_audio_stage12(
    audio_path_or_array=audio_path,
    stage=2,
    target_label=target_label,
    candidate_labels=same_vowel_labels,
    topk=5,
)

print("\n=== VOWEL SCORING ===")
print(res_vowel)

print("\n=== CONSONANT SCORING ===")
print(res_consonant)
