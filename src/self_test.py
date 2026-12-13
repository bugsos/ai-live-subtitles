"""
End-to-end verification and latency benchmark for Dota 2 Live Subtitles:
1. Generates synthetic English Dota 2 commentary WAV via Windows SAPI TTS.
2. Runs StreamingSileroVAD -> FasterWhisperASR (CUDA FP16) -> DotaGlossary -> LocalHYMTTranslator (GPU).
3. Measures real ASR latency, MT latency, accuracy on Dota 2 jargon, and VRAM usage.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from cuda_setup import setup_cuda_dlls


TEST_LINES = [
    "Radiant pops the Smoke of Deceit and runs straight into the Roshan pit to contest the Aegis!",
    "Shadow Fiend activates Black King Bar, blinks onto the high ground, and forces out two buybacks!",
    "Magnus lands a three-man Reverse Polarity, Ember Spirit cleans up the teamfight, and Dire calls GG!",
]


def synthesize_wav(text: str, wav_path: Path) -> None:
    safe_text = text.replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$en = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | Select-Object -First 1; "
        "if ($en) { $s.SelectVoice($en.VoiceInfo.Name) }; "
        "$s.Rate = 2; "
        f"$s.SetOutputToWaveFile('{wav_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)


def read_wav_16k_mono(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise ValueError(f"Unsupported sample width: {sw}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        import math
        g = math.gcd(sr, 16000)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    return data


def main() -> None:
    with (ROOT_DIR / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    llama_exe = Path(cfg["translator"]["llama_server_exe"])
    setup_cuda_dlls([str(llama_exe.parent)])

    from asr_engine import FasterWhisperASR
    from glossary import DotaGlossary
    from translator import LocalHYMTTranslator
    from vad import StreamingSileroVAD

    glossary = DotaGlossary(cfg["glossary_path"])
    print(f"[OK] Glossary loaded: {glossary.term_count} terms, {len(glossary.hotwords)} hotwords")

    vad = StreamingSileroVAD()
    print("[OK] StreamingSileroVAD loaded")

    asr = FasterWhisperASR(cfg["asr"], glossary)
    asr.load()
    print("[OK] FasterWhisperASR (CUDA FP16) loaded & warmed up")

    translator = LocalHYMTTranslator(cfg["translator"], glossary, ROOT_DIR / "logs")
    translator.start_server(timeout_sec=120.0)
    print("[OK] LocalHYMTTranslator (HY-MT1.5-7B GPU) healthy & warmed up")

    tmp_dir = ROOT_DIR / "logs" / "selftest_wav"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        for i, line in enumerate(TEST_LINES, 1):
            wav_path = tmp_dir / f"line_{i}.wav"
            synthesize_wav(line, wav_path)
            audio = read_wav_16k_mono(wav_path)

            vad.reset()
            probs = [vad.prob(audio[k : k + 512]) for k in range(0, len(audio) - 512, 512)]
            voiced_ratio = sum(p >= 0.45 for p in probs) / max(1, len(probs))

            en_asr, asr_ms = asr.transcribe(audio, is_final=True)
            matched = glossary.match_terms(en_asr)
            zh, mt_ms = translator.translate(en_asr, commit_history=True)

            print(f"\n--- Sample {i} (audio {len(audio)/16000:.2f}s | VAD voiced {voiced_ratio*100:.0f}%) ---")
            print(f"REF : {line}")
            print(f"ASR : {en_asr}  ({asr_ms:.0f} ms)")
            print(f"TERM: {matched}")
            print(f"ZH  : {zh}  ({mt_ms:.0f} ms)")
            print(f"TOTAL GPU LATENCY: {asr_ms + mt_ms:.0f} ms")

        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"\n[GPU VRAM & Util while both models resident]: {smi}")
    finally:
        translator.stop_server()
        print("[OK] llama-server cleanly stopped.")


if __name__ == "__main__":
    main()
