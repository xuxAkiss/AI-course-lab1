"""Multimodal Sentiment Analysis package for Lab 5."""
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_HF_CACHE = _PROJECT_ROOT / "outputs" / "cache" / "hf"
_TORCH_CACHE = _PROJECT_ROOT / "outputs" / "cache" / "torch"

os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("TORCH_HOME", str(_TORCH_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _patch_sentencepiece_unicode_paths() -> None:
    """Fix SentencePiece C++ LoadFromFile failing on Windows paths with non-ASCII characters."""
    try:
        import sentencepiece as spm
    except ImportError:
        return
    if getattr(spm.SentencePieceProcessor, "_unicode_patched", False):
        return

    _orig_load_from_file = spm.SentencePieceProcessor.LoadFromFile

    def _safe_load_from_file(self, filename):
        try:
            return _orig_load_from_file(self, filename)
        except (RuntimeError, OSError):
            p = Path(filename)
            if p.exists():
                return self.LoadFromSerializedProto(p.read_bytes())
            raise

    spm.SentencePieceProcessor.LoadFromFile = _safe_load_from_file
    spm.SentencePieceProcessor._unicode_patched = True


_patch_sentencepiece_unicode_paths()
