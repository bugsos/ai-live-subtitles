import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class GlossaryProfile:
    filename: str
    name: str
    description: str
    term_count: int
    path: Path


def discover_glossaries(glossary_dir: str | Path) -> List[GlossaryProfile]:
    """Scan glossary_dir for all *.json scenario dictionaries, sorted by filename."""
    gdir = Path(glossary_dir)
    profiles: List[GlossaryProfile] = []
    if not gdir.exists():
        return profiles

    for p in sorted(gdir.glob("*.json")):
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            name = str(data.get("name", p.stem)).strip() or p.stem
            desc = str(data.get("description", "")).strip()
            terms = data.get("terminology", {})
            count = len(terms) if isinstance(terms, dict) else 0
            profiles.append(
                GlossaryProfile(
                    filename=p.name,
                    name=name,
                    description=desc,
                    term_count=count,
                    path=p,
                )
            )
        except Exception:
            continue
    return profiles


class ScenarioGlossary:
    """
    Thread-safe scenario dictionary manager supporting hot-switching between
    General Translation (no domain bias) and specialized dictionaries (Dota 2, LoL, Tech/AI, Finance, custom).
    """

    def __init__(self, path: str | Path):
        self._lock = threading.RLock()
        self.path = Path(path)
        self.name: str = "通用翻译"
        self.description: str = ""
        self.initial_prompt: str = ""
        self.hotwords: List[str] = []
        self._asr_corrections: List[Tuple[re.Pattern, str]] = []
        self._term_patterns: List[Tuple[re.Pattern, str, str]] = []
        self.term_count: int = 0
        self.reload()

    def load_file(self, path: str | Path) -> None:
        with self._lock:
            self.path = Path(path)
            self.reload()

    def reload(self) -> None:
        with self._lock:
            self.name = self.path.stem
            self.description = ""
            self.initial_prompt = ""
            self.hotwords = []
            self._asr_corrections = []
            self._term_patterns = []
            self.term_count = 0

            if not self.path.exists():
                return

            with self.path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            self.name = str(data.get("name", self.path.stem)).strip() or self.path.stem
            self.description = str(data.get("description", "")).strip()
            self.initial_prompt = str(data.get("asr_initial_prompt", "")).strip()
            self.hotwords = [str(w).strip() for w in data.get("asr_hotwords", []) if str(w).strip()]

            for pair in data.get("asr_corrections", []):
                if isinstance(pair, list) and len(pair) == 2:
                    try:
                        self._asr_corrections.append((re.compile(pair[0], re.IGNORECASE), pair[1]))
                    except re.error:
                        pass

            terminology: Dict[str, str] = data.get("terminology", {})
            sorted_items = sorted(terminology.items(), key=lambda kv: len(kv[0]), reverse=True)
            case_sensitive_shorts = {"AM", "Io", "IT", "AI", "PR", "CS"}
            for src, tgt in sorted_items:
                src_clean = src.strip()
                tgt_clean = tgt.strip()
                if not src_clean or not tgt_clean:
                    continue
                flags = 0 if src_clean in case_sensitive_shorts else re.IGNORECASE
                pat = re.compile(rf"\b{re.escape(src_clean)}(?:'s|s)?\b", flags)
                self._term_patterns.append((pat, src_clean, tgt_clean))
            self.term_count = len(self._term_patterns)

    def hotwords_string(self) -> str:
        with self._lock:
            return ", ".join(self.hotwords)

    def apply_asr_corrections(self, text: str) -> str:
        with self._lock:
            out = text
            for pat, repl in self._asr_corrections:
                out = pat.sub(repl, out)
            return out

    def match_terms(self, text: str, max_terms: int = 12) -> List[Tuple[str, str]]:
        with self._lock:
            if not text or not self._term_patterns:
                return []
            matched: List[Tuple[str, str]] = []
            used_spans: List[Tuple[int, int]] = []
            seen_src = set()

            for pat, src, tgt in self._term_patterns:
                if src.lower() in seen_src:
                    continue
                m = pat.search(text)
                if not m:
                    continue
                s, e = m.span()
                if any(not (e <= us or s >= ue) for us, ue in used_spans):
                    continue
                used_spans.append((s, e))
                seen_src.add(src.lower())
                matched.append((src, tgt))
                if len(matched) >= max_terms:
                    break
            return matched


# Backward-compatible alias
DotaGlossary = ScenarioGlossary
