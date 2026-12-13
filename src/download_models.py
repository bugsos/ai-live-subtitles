import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg_path = root / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    asr_repo = cfg["asr"]["model_repo"]
    asr_dir = Path(cfg["asr"]["model_dir"])
    asr_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Downloading ASR model: {asr_repo} -> {asr_dir}", flush=True)
    snapshot_download(
        repo_id=asr_repo,
        local_dir=str(asr_dir),
    )
    print("[1/2] ASR model ready.", flush=True)

    mt_repo = cfg["translator"]["model_repo"]
    mt_filename = cfg["translator"]["model_filename"]
    mt_target = Path(cfg["translator"]["model_path"])
    mt_target.parent.mkdir(parents=True, exist_ok=True)

    print(f"[2/2] Downloading Translation GGUF: {mt_repo}/{mt_filename} -> {mt_target}", flush=True)
    downloaded = hf_hub_download(
        repo_id=mt_repo,
        filename=mt_filename,
        local_dir=str(mt_target.parent),
    )
    print(f"[2/2] Translation model ready at: {downloaded}", flush=True)


if __name__ == "__main__":
    main()
