import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly


@dataclass
class LoopbackDevice:
    index: int
    name: str
    channels: int
    sample_rate: int
    is_default: bool = False


def list_loopback_devices() -> List[LoopbackDevice]:
    """Enumerate all Windows WASAPI loopback audio devices."""
    devices: List[LoopbackDevice] = []
    p = pyaudio.PyAudio()
    try:
        try:
            default_lb = p.get_default_wasapi_loopback()
            default_idx = default_lb["index"]
        except Exception:
            default_idx = -1

        for dev in p.get_loopback_device_info_generator():
            devices.append(
                LoopbackDevice(
                    index=int(dev["index"]),
                    name=str(dev["name"]),
                    channels=max(1, int(dev.get("maxInputChannels", 2))),
                    sample_rate=int(round(dev.get("defaultSampleRate", 48000))),
                    is_default=(int(dev["index"]) == default_idx),
                )
            )
    finally:
        p.terminate()
    return devices


class WasapiLoopbackCapture:
    """
    Captures Windows system output audio via WASAPI loopback in non-blocking callback mode,
    resamples to 16kHz mono float32, and emits exact 512-sample (32ms) frames.
    Includes a silence-heartbeat feeder so pauses in system audio still commit pending utterances.
    """

    def __init__(
        self,
        target_sr: int = 16000,
        frame_samples: int = 512,
        device_index: Optional[int] = None,
    ):
        self.target_sr = target_sr
        self.frame_samples = frame_samples
        self.device_index = device_index

        self.frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=400)
        self.current_rms: float = 0.0
        self.active_device_name: str = ""
        self.active_device_index: Optional[int] = None

        self._pa: Optional[pyaudio.PyAudio] = None
        self._stream = None
        self._running = False
        self._paused = False
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_callback_ts = 0.0
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._src_channels = 2
        self._src_rate = 48000
        self._up = 1
        self._down = 3

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self.current_rms = 0.0

    def start(self, device_index: Optional[int] = None) -> LoopbackDevice:
        self.stop()
        if device_index is not None:
            self.device_index = device_index

        self._pa = pyaudio.PyAudio()
        dev_info = None
        if self.device_index is not None:
            try:
                dev_info = self._pa.get_device_info_by_index(self.device_index)
                if not dev_info.get("isLoopbackDevice", False):
                    dev_info = None
            except Exception:
                dev_info = None

        if dev_info is None:
            dev_info = self._pa.get_default_wasapi_loopback()

        self.active_device_index = int(dev_info["index"])
        self.active_device_name = str(dev_info["name"])
        self._src_channels = max(1, int(dev_info.get("maxInputChannels", 2)))
        self._src_rate = int(round(dev_info.get("defaultSampleRate", 48000)))

        g = math.gcd(self._src_rate, self.target_sr)
        self._up = self.target_sr // g
        self._down = self._src_rate // g
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_callback_ts = time.monotonic()
        self._running = True

        # ~32ms native frames per callback
        frames_per_buffer = max(256, int(self._src_rate * 0.032))

        self._stream = self._pa.open(
            format=pyaudio.paFloat32,
            channels=self._src_channels,
            rate=self._src_rate,
            input=True,
            input_device_index=self.active_device_index,
            frames_per_buffer=frames_per_buffer,
            stream_callback=self._on_audio,
        )
        self._stream.start_stream()

        self._heartbeat_thread = threading.Thread(
            target=self._silence_heartbeat, name="wasapi-heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

        return LoopbackDevice(
            index=self.active_device_index,
            name=self.active_device_name,
            channels=self._src_channels,
            sample_rate=self._src_rate,
            is_default=True,
        )

    def _push_samples(self, mono_16k: np.ndarray) -> None:
        if mono_16k.size == 0:
            return
        self._buf = np.concatenate((self._buf, mono_16k))
        while self._buf.size >= self.frame_samples:
            chunk = self._buf[: self.frame_samples]
            self._buf = self._buf[self.frame_samples :]
            try:
                self.frame_queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frame_queue.put_nowait(chunk)
                except queue.Full:
                    pass

    def _on_audio(self, in_data, frame_count, time_info, status):
        self._last_callback_ts = time.monotonic()
        if not self._running:
            return (None, pyaudio.paComplete)
        if self._paused or not in_data:
            return (None, pyaudio.paContinue)

        try:
            audio = np.frombuffer(in_data, dtype=np.float32)
            if self._src_channels > 1:
                audio = audio.reshape(-1, self._src_channels).mean(axis=1)

            rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
            self.current_rms = rms

            if self._src_rate != self.target_sr:
                mono_16k = resample_poly(audio, self._up, self._down).astype(np.float32)
            else:
                mono_16k = audio.astype(np.float32, copy=False)

            with self._lock:
                self._push_samples(mono_16k)
        except Exception:
            pass

        return (None, pyaudio.paContinue)

    def _silence_heartbeat(self) -> None:
        """
        WASAPI loopback stops firing callbacks when system audio output goes completely silent.
        Feed zero frames after 120ms of no callbacks so VAD commits any trailing speech cleanly.
        """
        silence = np.zeros(self.frame_samples, dtype=np.float32)
        interval = self.frame_samples / float(self.target_sr)
        while self._running:
            time.sleep(interval)
            if self._paused:
                continue
            if (time.monotonic() - self._last_callback_ts) > 0.12:
                self.current_rms = 0.0
                try:
                    self.frame_queue.put_nowait(silence)
                except queue.Full:
                    pass

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
        self.current_rms = 0.0
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
