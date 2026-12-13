import json
import signal
import sys
from pathlib import Path

# Register NVIDIA CUDA/cuDNN DLLs BEFORE importing ctranslate2 / faster_whisper / PySide6
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuda_setup import setup_cuda_dlls


def _resolve_path(val: str) -> str:
    p = Path(val)
    return str(p if p.is_absolute() else (ROOT_DIR / p).resolve())


def load_config() -> dict:
    cfg_path = ROOT_DIR / "config.json"
    if not cfg_path.exists():
        cfg_path = ROOT_DIR / "config.example.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "asr" in cfg and "model_dir" in cfg["asr"]:
        cfg["asr"]["model_dir"] = _resolve_path(cfg["asr"]["model_dir"])
    if "translator" in cfg:
        if "llama_server_exe" in cfg["translator"]:
            cfg["translator"]["llama_server_exe"] = _resolve_path(cfg["translator"]["llama_server_exe"])
        if "model_path" in cfg["translator"]:
            cfg["translator"]["model_path"] = _resolve_path(cfg["translator"]["model_path"])
    if "glossary_dir" in cfg:
        cfg["glossary_dir"] = _resolve_path(cfg["glossary_dir"])
    return cfg


def main() -> int:
    cfg = load_config()
    extra_dll_dirs = []
    llama_exe = Path(cfg["translator"]["llama_server_exe"])
    if llama_exe.parent.exists():
        extra_dll_dirs.append(str(llama_exe.parent))
    setup_cuda_dlls(extra_dll_dirs)

    from PySide6.QtWidgets import QApplication
    from overlay_ui import SubtitleOverlayWindow
    from pipeline import SubtitlePipeline

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    glossary_dir = Path(cfg.get("glossary_dir", str(ROOT_DIR / "glossary")))
    overlay = SubtitleOverlayWindow(cfg["ui"], glossary_dir)
    pipeline = SubtitlePipeline(ROOT_DIR, cfg)

    # Wire Pipeline -> UI
    pipeline.sig_status.connect(overlay.set_status)
    pipeline.sig_devices_ready.connect(overlay.set_devices)
    pipeline.sig_glossaries_ready.connect(overlay.set_glossaries)
    pipeline.sig_language_ready.connect(overlay.set_language)
    pipeline.sig_audio_level.connect(overlay.set_audio_level)
    pipeline.sig_live_en.connect(overlay.on_live_en)
    pipeline.sig_line_final_en.connect(overlay.on_line_final_en)
    pipeline.sig_line_direct_zh.connect(overlay.on_line_direct_zh)
    pipeline.sig_line_zh.connect(overlay.on_line_zh)

    # Wire UI -> Pipeline
    overlay.sig_device_changed.connect(pipeline.switch_device)
    overlay.sig_language_changed.connect(pipeline.switch_language)
    overlay.sig_glossary_changed.connect(pipeline.switch_glossary)
    overlay.sig_pause_toggled.connect(pipeline.set_paused)
    overlay.sig_reload_glossary.connect(pipeline.reload_glossary)
    overlay.sig_clear.connect(pipeline.clear_context)

    def shutdown() -> None:
        pipeline.stop()
        overlay.tray.hide()
        overlay.close()
        app.quit()

    overlay.sig_quit.connect(shutdown)
    app.aboutToQuit.connect(pipeline.stop)
    signal.signal(signal.SIGINT, lambda *_: shutdown())

    overlay.show()
    pipeline.start_async()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
