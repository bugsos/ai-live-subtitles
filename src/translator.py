import atexit
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import requests
import zhconv

from glossary import ScenarioGlossary


class LocalHYMTTranslator:
    """
    Local GPU translator powered by Tencent HY-MT1.5-7B-Q4_K_M via llama-server.exe.
    Uses official HY-MT1.5 terminology intervention + contextual translation prompts.
    """

    def __init__(self, cfg: dict, glossary: ScenarioGlossary, log_dir: Path):
        self.cfg = cfg
        self.glossary = glossary
        self.log_dir = log_dir
        self.host = cfg.get("host", "127.0.0.1")
        self.port = int(cfg.get("port", 18088))
        self.base_url = f"http://{self.host}:{self.port}"
        self.session = requests.Session()
        self._proc: Optional[subprocess.Popen] = None
        self._owned_process = False
        self._history: Deque[str] = deque(maxlen=max(0, int(cfg.get("context_sentences", 3))))
        atexit.register(self.stop_server)

    def _is_healthy(self, timeout: float = 1.5) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def start_server(self, timeout_sec: float = 90.0) -> None:
        if self._is_healthy(timeout=1.0):
            self._owned_process = False
            return

        exe_path = Path(self.cfg["llama_server_exe"])
        model_path = Path(self.cfg["model_path"])
        if not exe_path.exists():
            raise FileNotFoundError(f"llama-server.exe not found: {exe_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"Translation GGUF model not found: {model_path}")

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (self.log_dir / "llama_server.log").open("ab")

        cmd = [
            str(exe_path),
            "-m", str(model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(int(self.cfg.get("ctx_size", 2048))),
            "-ngl", str(int(self.cfg.get("gpu_layers", 99))),
            "-np", "1",
            "--flash-attn", "on",
            "--no-webui",
        ]

        creationflags = 0
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW

        self._proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(exe_path.parent),
            creationflags=creationflags,
        )
        self._owned_process = True

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}. "
                    f"See {self.log_dir / 'llama_server.log'}"
                )
            if self._is_healthy(timeout=1.0):
                # Warm up KV/compute path with a tiny dummy call
                try:
                    self.translate("Roshan is up.", commit_history=False)
                except Exception:
                    pass
                return
            time.sleep(0.4)

        self.stop_server()
        raise TimeoutError(f"llama-server did not become healthy within {timeout_sec}s")

    def stop_server(self) -> None:
        if self._owned_process and self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
            except Exception:
                pass
            self._proc = None
            self._owned_process = False

    def clear_history(self) -> None:
        self._history.clear()

    def build_prompt(self, text: str, src_lang: str = "") -> Tuple[str, List[Tuple[str, str]]]:
        """Build official HY-MT1.5 prompt supporting EN/JA/YUE/KO/etc. -> Simplified Chinese."""
        target_lang = self.cfg.get("target_language", "简体中文")
        max_terms = int(self.cfg.get("max_glossary_terms_per_call", 12))
        matched = self.glossary.match_terms(text, max_terms=max_terms)

        parts: List[str] = []

        if matched:
            term_lines = "\n".join(f"{src} 翻译成 {tgt}" for src, tgt in matched)
            parts.append(f"参考下面的翻译：\n{term_lines}")

        lang_hint = "粤语" if src_lang == "yue" else ""
        if self._history:
            ctx_block = "\n".join(self._history)
            parts.append(
                f"{ctx_block}\n参考上面的信息，把下面的{lang_hint}文本翻译成{target_lang}，注意不需要翻译上文，也不要额外解释：\n{text}"
            )
        else:
            parts.append(
                f"将以下{lang_hint}文本翻译为{target_lang}，注意只需要输出翻译后的结果，不要额外解释：\n{text}"
            )

        return "\n\n".join(parts), matched

    def translate(
        self, text: str, commit_history: bool = True, src_lang: str = ""
    ) -> Tuple[str, float]:
        """Translate non-Mandarin speech into Simplified Chinese. Returns (zh_text, latency_ms)."""
        src = text.strip()
        if not src:
            return "", 0.0

        prompt, _ = self.build_prompt(src, src_lang=src_lang)
        t0 = time.perf_counter()

        payload = {
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "max_tokens": int(self.cfg.get("max_tokens", 160)),
            "temperature": float(self.cfg.get("temperature", 0.2)),
            "top_p": float(self.cfg.get("top_p", 0.6)),
            "top_k": int(self.cfg.get("top_k", 20)),
            "repeat_penalty": float(self.cfg.get("repeat_penalty", 1.05)),
            "stream": False,
        }

        resp = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        zh = data["choices"][0]["message"]["content"].strip()
        zh = " ".join(line.strip() for line in zh.splitlines() if line.strip())
        if len(zh) >= 2 and ((zh[0] == '"' and zh[-1] == '"') or (zh[0] == "“" and zh[-1] == "”")):
            zh = zh[1:-1].strip()
        # Guarantee Simplified Chinese output
        zh = zhconv.convert(zh, "zh-hans")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if commit_history and len(src) >= 4:
            self._history.append(src)
        return zh, latency_ms
