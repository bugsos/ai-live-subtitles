import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import zhconv
from faster_whisper import WhisperModel

from glossary import ScenarioGlossary


@dataclass
class TimedWord:
    text: str
    raw: str
    start: float
    end: float


HALLUCINATION_EXACT = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "thank you for watching.",
    "thank you for watching!",
    "thanks for watching!",
    "please subscribe",
    "please subscribe.",
    "subscribe",
    "subtitles by",
    "you",
    "you.",
    "bye",
    "bye.",
    "bye-bye.",
    "mbc",
    "...",
    "..",
    ".",
    "?",
    "!",
    "。",
    "？",
    "！",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "ありがとうございました",
    "ありがとうございました。",
    "字幕提供",
    "谢谢观看",
    "谢谢观看。",
    "感谢观看",
    "感谢观看。",
    "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
}

HALLUCINATION_SUBSTRINGS = (
    "amara.org",
    "subtitles by",
    "captioned by",
    "transcribed by",
    "www.",
    "http://",
    "https://",
    "优优独播剧场",
    "请不吝点赞",
    "明镜与点点",
    "チャンネル登録",
)

# Unmistakably Cantonese-specific characters and colloquial bigrams
_CANTONESE_CHARS = set("嘅喺咗佢唔冇啲咁嚟嘢嗰睇乜咩搵黐啱噃喎㗎諗畀")
_CANTONESE_BIGRAMS = (
    "點解", "点解", "係咪", "系咪", "邊個", "边个", "邊度", "边度",
    "幾多", "几多", "點樣", "点样", "返嚟", "屋企", "講緊", "讲紧",
    "做緊", "做紧", "食緊", "食紧", "睇緊", "仲有", "仲未", "唔係",
    "唔好", "唔知", "唔使", "冇事", "冇人", "冇問題", "係呀", "係啦",
    "多謝晒", "唔該晒", "幾好", "好勁", "好正",
)

_RE_SPACES = re.compile(r"\s+")
_RE_REPEAT_PHRASE = re.compile(r"(\b\w+(?:\s+\w+){0,3}\b)(?:\s+\1){3,}", re.IGNORECASE)
_RE_REPEAT_CJK = re.compile(r"([\u4e00-\u9fff\u3040-\u30ff]{1,4})\1{3,}")


def to_simplified_chinese(text: str) -> str:
    if not text:
        return ""
    return zhconv.convert(text, "zh-hans")


def is_cantonese_text(text: str) -> bool:
    """Detect colloquial Cantonese even when Whisper labels the language as 'zh'."""
    if not text:
        return False
    for ch in text:
        if ch in _CANTONESE_CHARS:
            return True
    for bg in _CANTONESE_BIGRAMS:
        if bg in text:
            return True
    return False


def clean_asr_text(text: str) -> str:
    text = _RE_SPACES.sub(" ", text).strip()
    if not text:
        return ""
    low = text.lower().strip(" \"'()[]【】（）")
    if low in HALLUCINATION_EXACT:
        return ""
    for sub in HALLUCINATION_SUBSTRINGS:
        if sub in low:
            return ""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|【[^】]*】", "", text)
    text = _RE_SPACES.sub(" ", text).strip()
    if not text or text.lower() in HALLUCINATION_EXACT:
        return ""
    if _RE_REPEAT_PHRASE.search(text):
        text = _RE_REPEAT_PHRASE.sub(r"\1", text).strip()
    if _RE_REPEAT_CJK.search(text):
        text = _RE_REPEAT_CJK.sub(r"\1", text).strip()
    return text


class FasterWhisperASR:
    """
    Multilingual GPU-accelerated faster-whisper engine (auto-detects EN / JA / YUE / ZH / KO / etc.)
    with word-level timestamps and anti-hallucination filtering.
    """

    def __init__(self, cfg: dict, glossary: ScenarioGlossary):
        self.cfg = cfg
        self.glossary = glossary
        self.model: Optional[WhisperModel] = None
        self.language: str = str(cfg.get("language", "auto")).strip().lower() or "auto"

    def set_language(self, lang: str) -> None:
        self.language = (lang or "auto").strip().lower()

    def load(self) -> None:
        model_dir = Path(self.cfg["model_dir"])
        model_ref = str(model_dir) if (model_dir / "model.bin").exists() else self.cfg["model_repo"]
        local_only = (model_dir / "model.bin").exists()

        self.model = WhisperModel(
            model_ref,
            device=self.cfg.get("device", "cuda"),
            compute_type=self.cfg.get("compute_type", "float16"),
            local_files_only=local_only,
        )
        dummy = np.zeros(16000, dtype=np.float32)
        list(
            self.model.transcribe(
                dummy,
                language=None,
                beam_size=1,
                vad_filter=False,
                word_timestamps=True,
            )[0]
        )

    def _effective_prompt(self, lang_arg: Optional[str]) -> Optional[str]:
        # In pure Mandarin mode with empty glossary prompt, guide Simplified Chinese
        if lang_arg == "zh" and not self.glossary.initial_prompt:
            return "以下是普通话简体中文语音。"
        # In auto-detect mode, only pass glossary prompt if user explicitly picked a specialized dictionary
        if lang_arg is None:
            return self.glossary.initial_prompt or None
        return self.glossary.initial_prompt or None

    def transcribe_with_words(
        self,
        audio_f32: np.ndarray,
        beam_size: Optional[int] = None,
    ) -> Tuple[List[TimedWord], str, float]:
        """
        Transcribe audio with word-level timestamps.
        Returns (timed_words, detected_language_code, latency_ms).
        """
        if self.model is None or audio_f32.size < 3200:
            return [], self.language, 0.0

        t0 = time.perf_counter()
        lang_arg: Optional[str] = None if self.language in ("", "auto") else self.language
        prompt = self._effective_prompt(lang_arg)
        bs = int(beam_size if beam_size is not None else self.cfg.get("stream_beam_size", 1))
        no_speech_th = float(self.cfg.get("no_speech_threshold", 0.62))
        log_prob_th = float(self.cfg.get("log_prob_threshold", -1.0))
        comp_ratio_th = float(self.cfg.get("compression_ratio_threshold", 2.4))

        segments, info = self.model.transcribe(
            audio_f32,
            language=lang_arg,
            task="transcribe",
            beam_size=bs,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            initial_prompt=prompt,
            repetition_penalty=1.08,
            no_repeat_ngram_size=3,
            no_speech_threshold=no_speech_th,
            log_prob_threshold=log_prob_th,
            compression_ratio_threshold=comp_ratio_th,
            word_timestamps=True,
        )

        detected_lang = (lang_arg or getattr(info, "language", "") or "en").lower()

        timed_words: List[TimedWord] = []
        for seg in segments:
            if seg.no_speech_prob > no_speech_th and seg.avg_logprob < log_prob_th:
                continue
            if seg.compression_ratio > comp_ratio_th:
                continue
            if not clean_asr_text(seg.text):
                continue
            if seg.words:
                for w in seg.words:
                    raw = w.word
                    tok = raw.strip()
                    if tok:
                        timed_words.append(
                            TimedWord(text=tok, raw=raw, start=float(w.start), end=float(w.end))
                        )
            else:
                tok = seg.text.strip()
                if tok:
                    timed_words.append(
                        TimedWord(text=tok, raw=seg.text, start=float(seg.start), end=float(seg.end))
                    )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return timed_words, detected_lang, latency_ms

    def format_sentence(self, words: List[TimedWord]) -> str:
        """Join Whisper word tokens preserving English spaces while keeping CJK compact."""
        if not words:
            return ""
        raw = "".join(w.raw for w in words).strip()
        cleaned = clean_asr_text(raw)
        if cleaned:
            cleaned = self.glossary.apply_asr_corrections(cleaned)
        return cleaned
