"""Pure-text helpers of pipeline/clone.py: chunking, pace, and the text the model reads.
The audio and model functions import torch/f5-tts lazily and are not exercised here."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))

import clone  # noqa: E402
from make_recording_script import POOL  # noqa: E402


@pytest.fixture
def plain_env(monkeypatch):
    for k in ("NEPAL_ACCENT", "SCHWA_HOLD", "ENGLISH_LATIN"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_chunks_split_at_sentence_ends():
    out = clone.nepali_chunks("पहिलो वाक्य। दोस्रो वाक्य? तेस्रो!", chars_per_sec=1)
    assert out == ["पहिलो वाक्य।", "दोस्रो वाक्य?", "तेस्रो!"]


def test_chunks_pack_short_sentences_together():
    text = "पहिलो वाक्य। दोस्रो वाक्य? तेस्रो!"
    assert clone.nepali_chunks(text, chars_per_sec=10) == [text]


def test_long_sentence_splits_at_commas_and_respects_limit():
    long = "क" * 30 + ", " + "ख" * 30 + "। ग"
    out = clone.nepali_chunks(long, chars_per_sec=3)  # limit = max(20, 30) = 30 chars
    assert out == ["क" * 30 + ",", "ख" * 30 + "।", "ग"]
    assert "".join(out).replace(" ", "") == long.replace(" ", "")


def test_speed_for_slows_only_short_text():
    assert clone.speed_for("छोटो", 1.2) == pytest.approx(clone.SHORT_SPEED * 1.2)
    assert clone.speed_for("यो वाक्य अलि लामो छ है।", 1.2) == 1.2


def test_model_text_defaults(plain_env):
    # defaults: Nepal accent on, final schwa held, English converted to Devanagari
    assert clone.to_model_text("आज शिक्षा laptop", "chars") == "आज्अ सिछ्या ल्याप्टप"


def test_model_text_switches(plain_env):
    plain_env.setenv("NEPAL_ACCENT", "0")
    plain_env.setenv("SCHWA_HOLD", "0")
    assert clone.to_model_text("आज २५ वटा", "chars") == "आज पच्चिस वटा"
    plain_env.setenv("NEPAL_ACCENT", "1")
    plain_env.setenv("ENGLISH_LATIN", "1")  # bilingual checkpoints: English stays Latin, hard words respelled
    assert clone.to_model_text("शिक्षा laptop is tough", "chars") == "सिछ्या laptop is tuff"


def test_model_text_respell_mode(plain_env):
    assert clone.to_model_text("नमस्ते", "respell") == "नमस्ते"


def test_enroll_sentence_is_seeded_and_from_pool():
    s = clone.enroll_sentence(0)
    assert s == clone.enroll_sentence(0)
    assert s in POOL and 25 <= len(s) <= 80
