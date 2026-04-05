# # # app/utils.py
# # import re

# # def normalize_ar(text):
# #     """تنظيف النص العربي من التشكيل وتوحيد الألف"""
# #     if not text: return ""
# #     text = text.strip()
# #     # إزالة التشكيل
# #     text = re.sub(r"[\u064B-\u0652\u0670]", "", text)
# #     # توحيد الألف
# #     text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
# #     # إزالة المسافات الزائدة
# #     text = re.sub(r"\s+", " ", text)
# #     return text
# import re
# from typing import List

# _AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")  # ً ٌ ٍ َ ُ ِ ّ ْ ٰ

# def strip_diacritics(text: str) -> str:
#     """Remove Arabic diacritics."""
#     return _AR_DIACRITICS.sub("", text or "")

# def normalize_ar(text: str) -> str:
#     """Normalize Arabic text by stripping diacritics and unifying alef variants."""
#     if not text:
#         return ""
#     text = strip_diacritics(text.strip())
#     text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
#     text = re.sub(r"\s+", " ", text)
#     return text

# def base_letter(target_label: str) -> str:
#     """
#     Extract the base consonant/letter from:
#     - stage1 labels like "ب"
#     - repeated letters like "ببب"
#     - labels with diacritics like "بَ" / "بُ" / "بِ"
#     - stage2 syllables like "با" / "حو" / "حي"
#     """
#     s = normalize_ar(target_label)
#     return s[0] if s else ""

# STAGE1_CONFUSIONS = {
#     "ا": ["ا", "ع", "ه"],
#     "ب": ["ب", "ف", "ه"],
#     "ت": ["ت", "ث", "ط"],
#     "ث": ["ث", "س", "ف"],
#     "ج": ["ج", "ز", "ش"],
#     "ح": ["ح", "ه", "خ"],
#     "خ": ["خ", "ح", "ه"],
#     "د": ["د", "ذ", "ض"],
#     "ذ": ["ذ", "ز", "ظ"],
#     "ر": ["ر", "ز", "ل"],
#     "ز": ["ز", "ذ", "ظ"],
#     "س": ["س", "ص", "ث"],
#     "ش": ["ش", "س", "ج"],
#     "ص": ["ص", "س", "ض"],
#     "ض": ["ض", "ظ", "د"],
#     "ط": ["ط", "ت", "ظ"],
#     "ظ": ["ظ", "ض", "ذ"],
#     "ع": ["ع", "ا", "ه"],
#     "غ": ["غ", "خ", "ع"],
#     "ف": ["ف", "ث", "ب"],
#     "ق": ["ق", "ك", "ت"],
#     "ك": ["ك", "ق", "ت"],
#     "ل": ["ل", "ر", "ن"],
#     "م": ["م", "ن", "و"],
#     "ن": ["ن", "م", "ل"],
#     "ه": ["ه", "ح", "خ"],
#     "و": ["و", "م", "ه"],
#     "ي": ["ي", "ج", "ل"],
# }

# def _same_vowel_candidates_for_stage2(target_label: str) -> List[str]:
#     """
#     For stage2 labels like حا / حو / حي:
#     keep the same vowel and substitute only the consonant using stage1 confusions.
#     """
#     t = normalize_ar(target_label)
#     if len(t) != 2:
#         return [t] if t else []
#     consonant, vowel = t[0], t[1]
#     cands = [t]
#     for c in STAGE1_CONFUSIONS.get(consonant, [consonant]):
#         cand = c + vowel
#         if cand not in cands:
#             cands.append(cand)
#     return cands

# def get_candidate_labels(stage: int, target_label: str) -> List[str]:
#     """Generate candidate labels automatically for stage 1 or stage 2."""
#     t = normalize_ar(target_label)
#     if stage == 1:
#         return STAGE1_CONFUSIONS.get(base_letter(t), [base_letter(t)]) if t else []
#     if stage == 2:
#         return _same_vowel_candidates_for_stage2(t)
#     raise ValueError("Only stage 1 and 2 are supported")
import re
from typing import List, Tuple

_AR_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")  # ً ٌ ٍ َ ُ ِ ّ ْ ٰ


def strip_diacritics(text: str) -> str:
    """Remove Arabic diacritics."""
    return _AR_DIACRITICS.sub("", text or "")


def normalize_ar(text: str) -> str:
    """Normalize Arabic text by stripping diacritics and unifying alef variants."""
    if not text:
        return ""
    text = strip_diacritics(text.strip())
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = re.sub(r"\s+", " ", text)
    return text


def base_letter(target_label: str) -> str:
    """
    Extract the base consonant/letter from:
    - stage1 labels like "ب"
    - repeated letters like "ببب"
    - labels with diacritics like "بَ" / "بُ" / "بِ"
    - stage2 syllables like "با" / "حو" / "حي"
    """
    s = normalize_ar(target_label)
    return s[0] if s else ""


def split_stage2_label(label: str) -> Tuple[str, str]:
    """
    Split stage2 labels like:
      بو -> (ب, و)
      ثي -> (ث, ي)

    Returns ("", "") if label is not exactly 2 chars after normalization.
    """
    t = normalize_ar(label)
    if len(t) != 2:
        return "", ""
    return t[0], t[1]


STAGE1_CONFUSIONS = {
    "ا": ["ا", "ع", "ه"],
    "ب": ["ب", "ف", "ه"],
    "ت": ["ت", "ث", "ط"],
    "ث": ["ث", "س", "ف"],
    "ج": ["ج", "ز", "ش"],
    "ح": ["ح", "ه", "خ"],
    "خ": ["خ", "ح", "ه"],
    "د": ["د", "ذ", "ض"],
    "ذ": ["ذ", "ز", "ظ"],
    "ر": ["ر", "ز", "ل"],
    "ز": ["ز", "ذ", "ظ"],
    "س": ["س", "ص", "ث"],
    "ش": ["ش", "س", "ج"],
    "ص": ["ص", "س", "ض"],
    "ض": ["ض", "ظ", "د"],
    "ط": ["ط", "ت", "ظ"],
    "ظ": ["ظ", "ض", "ذ"],
    "ع": ["ع", "ا", "ه"],
    "غ": ["غ", "خ", "ع"],
    "ف": ["ف", "ث", "ب"],
    "ق": ["ق", "ك", "ت"],
    "ك": ["ك", "ق", "ت"],
    "ل": ["ل", "ر", "ن"],
    "م": ["م", "ن", "و"],
    "ن": ["ن", "م", "ل"],
    "ه": ["ه", "ح", "خ"],
    "و": ["و", "م", "ه"],
    "ي": ["ي", "ج", "ل"],
}


def _same_vowel_candidates_for_stage2(target_label: str) -> List[str]:
    """
    Keep the same vowel and vary the consonant using stage1 confusions.

    Example:
      بو -> [بو, فو, هو]
      ثي -> [ثي, سي, في]
    """
    t = normalize_ar(target_label)
    consonant, vowel = split_stage2_label(t)
    if not consonant or not vowel:
        return [t] if t else []

    cands = []
    for c in STAGE1_CONFUSIONS.get(consonant, [consonant]):
        cand = c + vowel
        if cand not in cands:
            cands.append(cand)
    return cands


def _same_consonant_all_vowels_for_stage2(target_label: str) -> List[str]:
    """
    Keep the same consonant and vary the vowel across:
      ا / و / ي

    Example:
      بو -> [با, بو, بي]
      ثي -> [ثا, ثو, ثي]
    """
    t = normalize_ar(target_label)
    consonant, _ = split_stage2_label(t)
    if not consonant:
        return [t] if t else []

    cands = []
    for v in ["ا", "و", "ي"]:
        cand = consonant + v
        if cand not in cands:
            cands.append(cand)
    return cands


def get_candidate_labels(stage: int, target_label: str) -> List[str]:
    """
    Generate candidate labels automatically.

    Stage 1:
      use confusion set of the base letter

    Stage 2:
      combine:
      - same consonant with all vowels
      - same vowel with confusion consonants

    Example:
      target = بو
      same consonant all vowels -> [با, بو, بي]
      same vowel confusions     -> [بو, فو, هو]
      final                     -> [با, بو, بي, فو, هو]
    """
    t = normalize_ar(target_label)

    if stage == 1:
        return STAGE1_CONFUSIONS.get(base_letter(t), [base_letter(t)]) if t else []

    if stage == 2:
        cands = []

        for x in _same_consonant_all_vowels_for_stage2(t):
            if x and x not in cands:
                cands.append(x)

        for x in _same_vowel_candidates_for_stage2(t):
            if x and x not in cands:
                cands.append(x)

        return cands

    raise ValueError("Only stage 1 and 2 are supported")
