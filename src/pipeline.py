import json
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, Signal

from asr_engine import (
    FasterWhisperASR,
    TimedWord,
    is_cantonese_text,
    to_simplified_chinese,
)
from audio_capture import WasapiLoopbackCapture, list_loopback_devices
from glossary import ScenarioGlossary, discover_glossaries
from translator import LocalHYMTTranslator
from vad import StreamingSileroVAD


@dataclass
class MtJob:
    line_id: int
    src_text: str
    src_lang: str
    asr_ms: float


_SPLIT_CONJUNCTIONS = {
    "and", "but", "so", "or", "while", "because", "although", "though", "as",
    "then", "which", "that", "who", "where", "when", "if", "unless", "until",
    "before", "after", "however", "whereas", "since",
}
_SPLIT_PREPOSITIONS = {"with", "into", "from", "about", "without", "through", "between", "against"}
_RE_SENT_END = re.compile(r"""[.!?。！？]["'”’)\）】\]]*$""")
_RE_CLAUSE_PUNCT = re.compile(r"""[,;:—–\-，、；：]["'”’)\）】\]]*$""")
_RE_CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_RE_KEEP_NORM = re.compile(r"[^a-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\s]")


def _token_visual_units(text: str) -> float:
    """
    Estimate visual line units for a Whisper token:
    ~1.0 per English word, ~0.48 per CJK/Kana/Hangul character (~25 CJK chars ≈ 12 English words).
    """
    cjk_cnt = len(_RE_CJK_CHAR.findall(text))
    if cjk_cnt > 0:
        non_cjk_words = len(_RE_CJK_CHAR.sub(" ", text).split())
        return cjk_cnt * 0.48 + non_cjk_words * 0.9
    return 1.0


def _total_visual_units(words: List[TimedWord]) -> float:
    return sum(_token_visual_units(w.text) for w in words)


def _norm_sentence(text: str) -> str:
    s = _RE_KEEP_NORM.sub("", text.lower())
    return re.sub(r"\s+", " ", s).strip()


def _is_duplicate_sentence(candidate: str, recent_norms: Deque[str]) -> bool:
    """Multilingual (EN / CJK / JA / YUE / KO) duplicate & near-duplicate guard."""
    cand_norm = _norm_sentence(candidate)
    if not cand_norm:
        return True

    is_cjk = bool(_RE_CJK_CHAR.search(cand_norm))
    cand_units = list(cand_norm.replace(" ", "")) if is_cjk else cand_norm.split()
    if not cand_units:
        return True

    for prev in recent_norms:
        if cand_norm == prev:
            return True
        if len(cand_units) >= 4 and cand_norm in prev:
            return True
        prev_units = list(prev.replace(" ", "")) if is_cjk else prev.split()
        if len(cand_units) >= 4 and len(prev_units) >= 4:
            c_set = set(cand_units)
            p_set = set(prev_units)
            overlap = len(c_set & p_set) / float(min(len(c_set), len(p_set)))
            jaccard = len(c_set & p_set) / float(len(c_set | p_set))
            if jaccard >= 0.80 or (overlap >= 0.90 and len(cand_units) <= len(prev_units) + 2):
                return True
    return False


def _pick_clause_split_index(words: List[TimedWord], max_units: float) -> int:
    """
    Pick the most natural split index `i` (inclusive) whose visual width <= max_units.
    Priority: .!?。！？ > ,;:，、；： > inter-word breath gap >= 0.10s > conjunction > preposition > fallback.
    """
    n = len(words)
    if n <= 1:
        return 0

    # Find highest index `hi` keeping prefix <= max_units and leaving at least 1 token
    acc = 0.0
    hi = 0
    for idx, w in enumerate(words[:-1]):
        u = _token_visual_units(w.text)
        if idx > 0 and acc + u > max_units:
            break
        acc += u
        hi = idx

    # Minimum prefix index so we don't emit tiny 1-2 unit stubs
    acc_lo = 0.0
    lo = 0
    for idx in range(hi + 1):
        acc_lo += _token_visual_units(words[idx].text)
        lo = idx
        if acc_lo >= 3.5:
            break

    # 1. Sentence-ending punctuation inside [lo..hi]
    for i in range(hi, lo - 1, -1):
        if _RE_SENT_END.search(words[i].text):
            return i

    # 2. Clause punctuation inside [lo..hi]
    for i in range(hi, lo - 1, -1):
        if _RE_CLAUSE_PUNCT.search(words[i].text):
            return i

    # 3. Real spoken acoustic pause gap between words[i].end and words[i+1].start
    best_gap_i = -1
    best_gap = 0.09
    for i in range(lo, hi + 1):
        if i + 1 < n:
            gap = words[i + 1].start - words[i].end
            if gap > best_gap:
                best_gap = gap
                best_gap_i = i
    if best_gap_i >= 0:
        return best_gap_i

    # 4. English conjunction boundary
    for i in range(min(hi + 1, n - 1), lo, -1):
        w_clean = re.sub(r"[^a-z]", "", words[i].text.lower())
        if w_clean in _SPLIT_CONJUNCTIONS:
            return i - 1

    # 5. English preposition boundary
    for i in range(min(hi + 1, n - 1), lo + 1, -1):
        w_clean = re.sub(r"[^a-z]", "", words[i].text.lower())
        if w_clean in _SPLIT_PREPOSITIONS:
            return i - 1

    return hi


def _find_ready_sentence_end(
    words: List[TimedWord],
    audio_dur: float,
    silence_sec: float,
    silence_commit_sec: float,
    max_units_per_line: float,
    max_buf_sec: float,
) -> Tuple[int, bool]:
    """
    Multilingual 4-tier real-time sentence & clause segmenter (supports EN, JA, YUE, ZH, KO, etc.).
    Returns (end_index_inclusive, is_full_flush). Returns (-1, False) if still mid-clause.
    """
    n = len(words)
    if n == 0:
        return -1, False

    total_u = _total_visual_units(words)

    # Tier 1: Complete sentence ending with . ! ? 。 ！ ？ within visual line limit
    acc = 0.0
    for i, w in enumerate(words):
        acc += _token_visual_units(w.text)
        if acc > max_units_per_line + 0.5:
            break
        if _RE_SENT_END.search(w.text):
            if acc < 1.5 and n == 1 and silence_sec < silence_commit_sec:
                continue
            has_next_word = i < n - 1
            tail_gap = audio_dur - w.end
            if has_next_word or tail_gap >= 0.24 or silence_sec >= silence_commit_sec:
                return i, (i == n - 1 and silence_sec >= silence_commit_sec)

    # Tier 2: Proactive clause split at comma or acoustic breath (>= 0.22s) once >= 7.5 visual units
    if total_u >= 7.5:
        acc = 0.0
        for i in range(n - 1):
            acc += _token_visual_units(words[i].text)
            if acc < 4.5:
                continue
            if acc > max_units_per_line:
                break
            if _RE_CLAUSE_PUNCT.search(words[i].text):
                return i, False
            if (words[i + 1].start - words[i].end) >= 0.22:
                return i, False

    # Tier 3: Hard visual width / duration guard (prevents runaway lines without orphaning 1-2 units)
    if total_u > max_units_per_line or (audio_dur >= max_buf_sec and total_u >= 8.5):
        split_idx = _pick_clause_split_index(words, max_units=max_units_per_line)
        # Avoid stranding a tiny tail (< 2.2 units) if we're not way over the limit
        rem_u = _total_visual_units(words[split_idx + 1 :])
        if rem_u < 2.2 and total_u <= max_units_per_line + 2.0 and silence_sec < silence_commit_sec:
            return -1, False
        return split_idx, False

    # Tier 4: Natural end-of-utterance silence pause
    if silence_sec >= silence_commit_sec:
        if total_u <= max_units_per_line + 1.0:
            return n - 1, True
        split_idx = _pick_clause_split_index(words, max_units=max_units_per_line)
        return split_idx, False

    return -1, False


class SubtitlePipeline(QObject):
    """
    Universal multilingual streaming pipeline:
    - Auto-detects EN / YUE (Cantonese) / JA (Japanese) / KO / ZH (Mandarin) / etc.
    - Non-Mandarin (Cantonese, Japanese, English, Korean...): displays original line + live Simplified Chinese translation
    - Mandarin Chinese: directly displays clean Simplified Chinese (skips redundant translation!)
    """

    sig_status = Signal(str, str)
    sig_devices_ready = Signal(list, int)
    sig_glossaries_ready = Signal(list, str)
    sig_language_ready = Signal(str)
    sig_audio_level = Signal(float)
    sig_live_en = Signal(str, float)                # (live_src_text, asr_ms)
    sig_line_final_en = Signal(int, str, float)     # (line_id, src_text, asr_ms) -> bilingual row w/ placeholder
    sig_line_direct_zh = Signal(int, str, float)    # (line_id, zh_text, asr_ms)  -> direct Simplified Chinese row
    sig_line_zh = Signal(int, str, float)           # (line_id, zh_text, mt_ms)   -> backfill into line_id

    def __init__(self, root_dir: Path, cfg: dict):
        super().__init__()
        self.root_dir = root_dir
        self.cfg = cfg
        self.log_dir = root_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.glossary_dir = Path(cfg.get("glossary_dir", str(root_dir / "glossary")))
        self.active_glossary_file = str(cfg.get("active_glossary", "00_general.json"))
        active_path = self.glossary_dir / self.active_glossary_file
        if not active_path.exists():
            found = discover_glossaries(self.glossary_dir)
            if found:
                active_path = found[0].path
                self.active_glossary_file = found[0].filename

        self.glossary = ScenarioGlossary(active_path)
        self.asr = FasterWhisperASR(cfg["asr"], self.glossary)
        self.translator = LocalHYMTTranslator(cfg["translator"], self.glossary, self.log_dir)

        audio_cfg = cfg["audio"]
        self.sample_rate = int(audio_cfg.get("sample_rate", 16000))
        self.frame_samples = 512  # 32ms @ 16kHz
        self.capture = WasapiLoopbackCapture(
            target_sr=self.sample_rate,
            frame_samples=self.frame_samples,
            device_index=audio_cfg.get("device_index"),
        )
        self.vad: Optional[StreamingSileroVAD] = None

        self._buf_lock = threading.Lock()
        self._speech_buf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._buf_start_sample: int = 0
        self._total_samples_fed: int = 0
        self._has_voiced_in_buf: bool = False
        self._voiced_frames_in_buf: int = 0
        self._silence_frames_tail: int = 0
        self._buf_version: int = 0

        self._mt_queue: "queue.Queue[MtJob]" = queue.Queue(maxsize=32)
        self._stop_event = threading.Event()
        self._paused = False
        self._threads: list[threading.Thread] = []

        self._line_id_counter = 0
        self._last_live_en = ""
        self._recent_emitted_norms: Deque[str] = deque(maxlen=4)
        self._log_file = None

    def start_async(self) -> None:
        t = threading.Thread(target=self._bootstrap, name="pipeline-bootstrap", daemon=True)
        t.start()

    def _bootstrap(self) -> None:
        try:
            self.sig_status.emit("加载 Silero VAD...", "#f6c453")
            self.vad = StreamingSileroVAD()

            self.sig_status.emit("加载 Whisper-v3-Turbo (CUDA FP16)...", "#f6c453")
            self.asr.load()

            self.sig_status.emit("启动 HY-MT1.5-7B 本地翻译引擎 (GPU)...", "#f6c453")
            self.translator.start_server(timeout_sec=120.0)

            self.sig_status.emit("连接 Windows 系统音频内录 (WASAPI)...", "#f6c453")
            devices = list_loopback_devices()
            active = self.capture.start(self.cfg["audio"].get("device_index"))
            self.sig_devices_ready.emit(devices, active.index)
            self.sig_glossaries_ready.emit(
                discover_glossaries(self.glossary_dir), self.active_glossary_file
            )
            self.sig_language_ready.emit(self.asr.language)

            if self.cfg.get("ui", {}).get("save_logs", True):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self._log_file = (self.log_dir / f"subtitles_{stamp}.jsonl").open(
                    "a", encoding="utf-8"
                )

            self._stop_event.clear()
            self._threads = [
                threading.Thread(target=self._vad_feeder_loop, name="vad-feeder", daemon=True),
                threading.Thread(target=self._stream_asr_loop, name="stream-asr", daemon=True),
                threading.Thread(target=self._mt_loop, name="mt-worker", daemon=True),
                threading.Thread(target=self._vu_loop, name="vu-worker", daemon=True),
            ]
            for th in self._threads:
                th.start()

            self.sig_status.emit(self._running_status_text(), "#3ddc84")
            self.sig_live_en.emit("", 0.0)
        except Exception as exc:
            self.sig_status.emit(f"启动失败: {exc}", "#ff6b6b")

    def _running_status_text(self) -> str:
        lang_labels = {
            "auto": "自动语种",
            "en": "英语",
            "yue": "粤语",
            "ja": "日语",
            "ko": "韩语",
            "zh": "普通话",
        }
        l_str = lang_labels.get(self.asr.language, self.asr.language.upper())
        return f"运行中 | {l_str} · {self.glossary.name}"

    def _save_config(self) -> None:
        try:
            cfg_path = self.root_dir / "config.json"
            with cfg_path.open("w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _reset_audio_buffer(self) -> None:
        with self._buf_lock:
            self._speech_buf = np.zeros(0, dtype=np.float32)
            self._buf_start_sample = self._total_samples_fed
            self._has_voiced_in_buf = False
            self._voiced_frames_in_buf = 0
            self._silence_frames_tail = 0
            self._buf_version += 1

    def switch_device(self, device_index: int) -> None:
        try:
            dev = self.capture.start(device_index)
            if self.vad is not None:
                self.vad.reset()
            self._reset_audio_buffer()
            self.sig_status.emit(f"已切换音频: {dev.name[:22]}", "#3ddc84")
        except Exception as exc:
            self.sig_status.emit(f"切换音频失败: {exc}", "#ff6b6b")

    def switch_language(self, lang_code: str) -> None:
        self.asr.set_language(lang_code)
        self.cfg["asr"]["language"] = lang_code
        self._save_config()
        self.translator.clear_history()
        self.sig_status.emit(self._running_status_text(), "#3ddc84")

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.capture.set_paused(paused)
        if paused:
            self._reset_audio_buffer()
            self.sig_live_en.emit("", 0.0)
            self.sig_status.emit("已暂停", "#f6c453")
        else:
            if self.vad is not None:
                self.vad.reset()
            self.sig_status.emit(self._running_status_text(), "#3ddc84")

    def switch_glossary(self, filename: str) -> None:
        try:
            target = self.glossary_dir / filename
            if not target.exists():
                raise FileNotFoundError(f"词典不存在: {filename}")
            self.glossary.load_file(target)
            self.active_glossary_file = filename
            self.translator.clear_history()
            self.cfg["active_glossary"] = filename
            self._save_config()
            self.sig_status.emit(self._running_status_text(), "#3ddc84")
        except Exception as exc:
            self.sig_status.emit(f"切换词典失败: {exc}", "#ff6b6b")

    def reload_glossary(self) -> None:
        try:
            profiles = discover_glossaries(self.glossary_dir)
            self.glossary.reload()
            self.sig_glossaries_ready.emit(profiles, self.active_glossary_file)
            self.sig_status.emit(
                f"词典已刷新: {self.glossary.name} ({self.glossary.term_count}词)", "#3ddc84"
            )
        except Exception as exc:
            self.sig_status.emit(f"词典加载失败: {exc}", "#ff6b6b")

    def clear_context(self) -> None:
        self._reset_audio_buffer()
        self._last_live_en = ""
        self._recent_emitted_norms.clear()
        self.translator.clear_history()

    def stop(self) -> None:
        self._stop_event.set()
        self.capture.stop()
        self.translator.stop_server()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def _vu_loop(self) -> None:
        while not self._stop_event.is_set():
            self.sig_audio_level.emit(self.capture.current_rms)
            time.sleep(0.06)

    def _vad_feeder_loop(self) -> None:
        vad_th = float(self.cfg["audio"].get("vad_threshold", 0.45))
        pre_roll: Deque[np.ndarray] = deque(maxlen=6)

        while not self._stop_event.is_set():
            try:
                frame = self.capture.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if self._paused or self.vad is None:
                pre_roll.clear()
                continue

            energy = float(np.mean(frame * frame))
            with self._buf_lock:
                in_speech = self._has_voiced_in_buf

            if not in_speech and energy < 1e-8:
                pre_roll.append(frame)
                self._total_samples_fed += frame.size
                continue

            prob = self.vad.prob(frame)
            is_voiced = prob >= vad_th

            with self._buf_lock:
                if not self._has_voiced_in_buf:
                    pre_roll.append(frame)
                    self._total_samples_fed += frame.size
                    if is_voiced:
                        prefix = np.concatenate(list(pre_roll))
                        self._speech_buf = prefix
                        self._buf_start_sample = self._total_samples_fed - prefix.size
                        self._has_voiced_in_buf = True
                        self._voiced_frames_in_buf = 1
                        self._silence_frames_tail = 0
                        self._buf_version += 1
                        pre_roll.clear()
                else:
                    self._speech_buf = np.concatenate((self._speech_buf, frame))
                    self._total_samples_fed += frame.size
                    if is_voiced:
                        self._voiced_frames_in_buf += 1
                        self._silence_frames_tail = 0
                    else:
                        self._silence_frames_tail += 1
                    self._buf_version += 1

                    max_cap = self.sample_rate * 12
                    if self._speech_buf.size > max_cap:
                        drop = self._speech_buf.size - max_cap
                        self._speech_buf = self._speech_buf[drop:]
                        self._buf_start_sample += drop

    def _trim_buffer_to_sample(self, cut_global_sample: int, clear_all: bool = False) -> None:
        with self._buf_lock:
            if clear_all or cut_global_sample >= self._buf_start_sample + self._speech_buf.size:
                self._speech_buf = np.zeros(0, dtype=np.float32)
                self._buf_start_sample = self._total_samples_fed
                self._has_voiced_in_buf = False
                self._voiced_frames_in_buf = 0
                self._silence_frames_tail = 0
                self._buf_version += 1
                return

            drop = cut_global_sample - self._buf_start_sample
            if drop > 0:
                self._speech_buf = self._speech_buf[drop:].copy()
                self._buf_start_sample += drop
                if self._speech_buf.size < self.frame_samples * 3:
                    self._has_voiced_in_buf = False
                    self._voiced_frames_in_buf = 0
                    self._silence_frames_tail = 0
                else:
                    self._voiced_frames_in_buf = max(
                        1, self._speech_buf.size // self.frame_samples - self._silence_frames_tail
                    )
                self._buf_version += 1

    def _resolve_language(self, detected_lang: str, text: str) -> str:
        """
        Distinguish Mandarin ('zh') vs Cantonese ('yue') vs all other non-Mandarin languages.
        If user locked 'yue' OR Whisper detected 'yue' OR text has colloquial Cantonese markers -> 'yue'.
        """
        if self.asr.language == "yue" or detected_lang == "yue":
            return "yue"
        if detected_lang == "zh":
            if is_cantonese_text(text):
                return "yue"
            return "zh"
        return detected_lang or "en"

    def _emit_committed_sentence(self, sent: str, detected_lang: str, asr_ms: float) -> None:
        if not sent or _is_duplicate_sentence(sent, self._recent_emitted_norms):
            return

        eff_lang = self._resolve_language(detected_lang, sent)

        if eff_lang == "zh":
            # Mandarin spoken -> convert to Simplified Chinese and display directly (no translation!)
            zh_direct = to_simplified_chinese(sent)
            if _is_duplicate_sentence(zh_direct, self._recent_emitted_norms):
                return
            self._recent_emitted_norms.append(_norm_sentence(zh_direct))
            self._line_id_counter += 1
            lid = self._line_id_counter
            self.sig_line_direct_zh.emit(lid, zh_direct, asr_ms)
            self._write_log(lid, eff_lang, sent, zh_direct, asr_ms, 0.0)
            return

        # Non-Mandarin (Cantonese, Japanese, English, Korean, etc.) -> display original + translate to Simplified Chinese
        self._recent_emitted_norms.append(_norm_sentence(sent))
        self._line_id_counter += 1
        lid = self._line_id_counter
        self.sig_line_final_en.emit(lid, sent, asr_ms)
        self._enqueue_mt(MtJob(line_id=lid, src_text=sent, src_lang=eff_lang, asr_ms=asr_ms))

    def _write_log(
        self, line_id: int, lang: str, src: str, zh: str, asr_ms: float, mt_ms: float
    ) -> None:
        if self._log_file is None:
            return
        rec = {
            "id": line_id,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "lang": lang,
            "src": src,
            "zh": zh,
            "asr_ms": round(asr_ms, 1),
            "mt_ms": round(mt_ms, 1),
        }
        try:
            self._log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log_file.flush()
        except Exception:
            pass

    def _stream_asr_loop(self) -> None:
        audio_cfg = self.cfg["audio"]
        frame_sec = self.frame_samples / float(self.sample_rate)
        min_voiced_frames = max(2, int(float(audio_cfg.get("min_speech_ms", 220)) / (frame_sec * 1000)))
        silence_commit_sec = float(audio_cfg.get("silence_commit_ms", 280)) / 1000.0
        poll_interval = float(audio_cfg.get("interim_interval_sec", 0.30))
        max_units_per_line = float(audio_cfg.get("max_words_per_line", 12))
        max_buf_sec = float(audio_cfg.get("max_utterance_sec", 3.0))

        last_version_processed = -1
        last_run_ts = 0.0

        while not self._stop_event.is_set():
            if self._paused:
                time.sleep(0.08)
                continue

            now = time.monotonic()
            with self._buf_lock:
                has_speech = self._has_voiced_in_buf
                voiced_cnt = self._voiced_frames_in_buf
                sil_frames = self._silence_frames_tail
                buf_ver = self._buf_version
                buf_len = self._speech_buf.size

            sil_sec = sil_frames * frame_sec
            ready_by_silence = has_speech and sil_sec >= silence_commit_sec
            ready_by_timer = (
                has_speech and (now - last_run_ts) >= poll_interval and buf_ver != last_version_processed
            )

            if not (ready_by_silence or ready_by_timer):
                time.sleep(0.03)
                continue

            if voiced_cnt < min_voiced_frames or buf_len < int(self.sample_rate * 0.25):
                if ready_by_silence:
                    self._reset_audio_buffer()
                else:
                    time.sleep(0.03)
                continue

            with self._buf_lock:
                audio_snap = self._speech_buf.copy()
                snap_start = self._buf_start_sample
                sil_sec = self._silence_frames_tail * frame_sec
                last_version_processed = self._buf_version

            last_run_ts = time.monotonic()
            audio_dur = audio_snap.size / float(self.sample_rate)

            try:
                bs = int(self.cfg["asr"].get("beam_size", 2) if sil_sec >= silence_commit_sec else 1)
                words, detected_lang, asr_ms = self.asr.transcribe_with_words(audio_snap, beam_size=bs)
            except Exception as exc:
                self.sig_status.emit(f"ASR 异常: {exc}", "#ff6b6b")
                time.sleep(0.2)
                continue

            if not words:
                if sil_sec >= silence_commit_sec:
                    self._reset_audio_buffer()
                    if self._last_live_en:
                        self._last_live_en = ""
                        self.sig_live_en.emit("", asr_ms)
                continue

            remaining_words = words
            committed_any = False

            while remaining_words:
                rem_dur = max(0.0, audio_dur - remaining_words[0].start)
                end_idx, full_flush = _find_ready_sentence_end(
                    remaining_words,
                    audio_dur=rem_dur,
                    silence_sec=sil_sec,
                    silence_commit_sec=silence_commit_sec,
                    max_units_per_line=max_units_per_line,
                    max_buf_sec=max_buf_sec,
                )
                if end_idx < 0:
                    break

                committed_slice = remaining_words[: end_idx + 1]
                remaining_words = remaining_words[end_idx + 1 :]
                sent = self.asr.format_sentence(committed_slice)
                self._emit_committed_sentence(sent, detected_lang, asr_ms)
                committed_any = True

                if full_flush or not remaining_words:
                    cut_end_sec = committed_slice[-1].end
                    if full_flush:
                        self._trim_buffer_to_sample(snap_start + audio_snap.size, clear_all=False)
                    else:
                        cut_sample = snap_start + int((cut_end_sec + 0.04) * self.sample_rate)
                        self._trim_buffer_to_sample(cut_sample, clear_all=False)
                    break
                else:
                    cut_t = min(committed_slice[-1].end + 0.02, remaining_words[0].start)
                    cut_t = max(committed_slice[-1].end, cut_t)
                    cut_sample = snap_start + int(cut_t * self.sample_rate)
                    self._trim_buffer_to_sample(cut_sample, clear_all=False)

            live_text = self.asr.format_sentence(remaining_words) if remaining_words else ""
            if live_text and self._resolve_language(detected_lang, live_text) == "zh":
                live_text = to_simplified_chinese(live_text)
            if live_text != self._last_live_en or committed_any:
                self._last_live_en = live_text
                self.sig_live_en.emit(live_text, asr_ms)

    def _enqueue_mt(self, job: MtJob) -> None:
        try:
            self._mt_queue.put_nowait(job)
        except queue.Full:
            try:
                self._mt_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._mt_queue.put_nowait(job)
            except queue.Full:
                pass

    def _mt_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._mt_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                zh_text, mt_ms = self.translator.translate(
                    job.src_text,
                    commit_history=True,
                    src_lang=job.src_lang,
                )
            except Exception as exc:
                self.sig_status.emit(f"翻译异常: {exc}", "#ff6b6b")
                zh_text, mt_ms = "", 0.0

            if zh_text:
                self.sig_line_zh.emit(job.line_id, zh_text, mt_ms)
            self._write_log(job.line_id, job.src_lang, job.src_text, zh_text, job.asr_ms, mt_ms)
