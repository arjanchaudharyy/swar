"""Unit tests for the pure-Python frontend helpers that test_frontend.py does not cover:
romanize, pron, english (Latin -> Devanagari), and the g2p token encoders. No model, no GPU."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frontend import encode_for_f5, g2p, pron
from frontend.english import (arpabet_to_devanagari, candidates, english_to_devanagari,
                              google_phones_to_devanagari, joins, word_to_devanagari)
from frontend.g2p import F5_SYMBOLS, _split_suffix, context_keys, google_to_tokens, respell
from frontend.normalize import ordinal_to_words, split_codeswitch
from frontend.romanize import romanize


# ---------- romanize ----------

def test_romanize_docstring_example():
    assert romanize("आज काठमाडौँमा मौसम धेरै राम्रो छ") == "Aaja Kathmandu-ma mausam dherai ramro chha"


@pytest.mark.parametrize("dev, rom", [
    ("राम", "Ram"),          # final a silent after a single consonant
    ("हुन्छ", "Hunchha"),     # kept after a cluster
    ("गरेर", "Garera"),       # -एर participle keeps it
    ("जान्छौँ", "Janchhau"),  # word-final nasal dropped
    ("विकास", "Bikas"),       # word-initial व is b
    ("शिक्षा", "Shichhya"),   # क्ष -> chhy
    ("सिंह", "Singh"),
    ("जङ्गल", "Jangal"),
])
def test_romanize_rules(dev, rom):
    assert romanize(dev) == rom


def test_romanize_digits_and_danda():
    assert romanize("२०८१ साल") == "2081 sal"
    assert romanize("राम्रो छ। ठिक छ।") == "Ramro chha. Thik chha."


# ---------- pron ----------

def test_nepal_accent_respellings():
    assert pron.nepal_accent("दशचोटि विशेष शिक्षा सर्वोच्च") == "दसचोटि बिसेस सिछ्या सर्बोच्च"
    assert pron.nepal_accent("श्री ज्ञान") == "श्री ग्यान"  # श्र kept, ज्ञ -> ग्य


def test_hold_final_schwa_only_listed_words():
    assert pron.hold_final_schwa("आज खान गरेर छैन") == "आज्अ खान्अ गरेर्अ छैन्अ"
    assert pron.hold_final_schwa("आजको") == "आज्अको"  # stem keeps it before a case ending
    assert pron.hold_final_schwa("घर बार") == "घर बार"  # nouns are left alone


def test_apply_fixes_stem_plus_case_ending(monkeypatch):
    monkeypatch.setattr(pron, "_FIXES", {"सुझाव": "सुझाब"})
    assert pron.apply_fixes("सुझाव सुझावमा") == "सुझाब सुझाबमा"
    assert pron.apply_fixes("Latin text stays") == "Latin text stays"


def test_apply_fixes_no_table_is_identity(monkeypatch):
    monkeypatch.setattr(pron, "_FIXES", {})
    assert pron.apply_fixes("सुझाव") == "सुझाव"


def test_shipped_fix_table_loads():
    f = pron.fixes()
    assert isinstance(f, dict) and f  # data/pron_fixes.json is in the repo
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in f.items())


# ---------- english ----------

def test_google_phones_to_devanagari():
    assert google_phones_to_devanagari("m aa r . k e tx") == "मार्केट"


def test_arpabet_default_mapping():
    assert arpabet_to_devanagari(["L", "AE1", "P", "T", "AA2", "P"]) == "ल्याप्टाप"


def test_joins_keeps_stop_coda_apart():
    # feedback: no halanta between the d coda and the b onset
    assert joins(["F", "IY1", "D", "B", "AE2", "K"]) == [False] * 6
    # word-final cluster is joined (next -> नेक्स्ट)
    assert joins(["N", "EH1", "K", "S", "T"])[2:4] == [True, True]


def test_candidates_start_with_default_spelling():
    c = list(candidates(["K", "AE1", "T"]))
    assert c[0] == "क्याट"
    assert len(c) == len(set(c)) and "केट" in c


def test_word_to_devanagari_paths():
    assert word_to_devanagari("ATM") == "एटीएम"      # acronym spelled
    assert word_to_devanagari("feedback") == "फिडब्याक"
    assert word_to_devanagari("needed") == "नीडेड"   # -ed keeps its vowel
    assert word_to_devanagari("changes") == "चेन्जेज"


def test_english_to_devanagari_keeps_punctuation():
    assert english_to_devanagari("my laptop, OTP!") == "माइ ल्याप्टप, ओटीपी!"


# ---------- normalize helpers ----------

def test_ordinals():
    assert [ordinal_to_words(n) for n in (1, 3, 11, 20)] == ["पहिलो", "तेस्रो", "एघारौँ", "बीसौँ"]


def test_split_codeswitch_round_trips():
    text = "मेरो laptop को battery"
    parts = list(split_codeswitch(text))
    assert parts == [("मेरो ", False), ("laptop", True), (" को ", False), ("battery", True)]
    assert "".join(p for p, _ in parts) == text


# ---------- g2p encoders ----------

def test_google_to_tokens_maps_and_nasalizes():
    assert google_to_tokens("tsh axn") == ["ch", "a", "n~"]
    assert google_to_tokens("k aa . m") == ["k", "aa", "m"]  # syllable dots dropped


def test_split_suffix():
    assert _split_suffix("नेपालको") == ("नेपाल", "को")
    assert _split_suffix("को") is None  # stem too short


def test_encode_for_f5_one_symbol_per_token():
    toks = g2p("नमस्ते, संसार।")
    enc = encode_for_f5(toks)
    assert enc.endswith(".") and ", " in enc
    phonemes = [t for t in toks if t not in ("|", ",", ".")]
    assert [c for c in enc if c not in " ,."] == [F5_SYMBOLS[t] for t in phonemes]


def test_respell_writes_halanta_on_bare_consonant():
    assert respell(g2p("नमस्ते, संसार।")) == "नमस्ते, सँसार्।"


def test_context_keys_widest_first_and_word_final():
    keys = list(context_keys("schwa", list("घर"), 1))
    assert keys[0] == "schwaF|3|3|^घ|र|$"
    assert keys[-1] == "schwaF|0|0||र|"
