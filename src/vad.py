import numpy as np
from faster_whisper.vad import get_vad_model


class StreamingSileroVAD:
    """
    Stateful frame-by-frame Silero VAD (16kHz, 512 samples = 32ms per frame)
    reusing the ONNX model bundled inside faster-whisper.
    """

    def __init__(self, context_size: int = 64):
        self._vad = get_vad_model()
        self._session = self._vad.session
        self._context_size = context_size
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def prob(self, frame_512: np.ndarray) -> float:
        """Return speech probability [0.0, 1.0] for a 512-sample float32 frame at 16kHz."""
        if frame_512.shape[0] != 512:
            if frame_512.shape[0] < 512:
                frame_512 = np.pad(frame_512, (0, 512 - frame_512.shape[0]))
            else:
                frame_512 = frame_512[:512]

        x = frame_512.astype(np.float32, copy=False).reshape(1, 512)
        inp = np.concatenate([self._context, x], axis=1)
        out, h, c = self._session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        self._h = h
        self._c = c
        self._context = x[:, -self._context_size :].copy()
        return float(out.reshape(-1)[0])
