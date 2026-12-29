"""Encoding-safe text loading and configurable Twitter preprocessing for Lab 5.

Supports controlled ablation modes:
  - `raw_ignore`: Naive UTF-8 decoding with errors='ignore' (baseline bug reproduction)
  - `gb18030_raw`: Proper UTF-8 -> GB18030 -> CP1252 decoding, no text cleaning
  - `clean_drop_hashtag`: Proper decoding + URL/RT/@mention cleaning + drop hashtags
  - `clean_keep_hashtag`: Proper decoding + URL/RT/@mention cleaning + keep & split hashtags (recommended)
  - `clean_keep_at`: Proper decoding + URL/RT cleaning + keep @username words & split hashtags
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Tuple

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Regex patterns compiled once for speed
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|https?:?\S*…|htt…|http\S*)", re.IGNORECASE)
_RT_PREFIX_RE = re.compile(r"^\s*RT\s+@[\w\-]+:?\s*", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[\w\-]+")
_HASHTAG_RE = re.compile(r"#([\w\u00c0-\u024f\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]+)")
_BROKEN_QMARKS_RE = re.compile(r"\?{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_CAMEL_1_RE = re.compile(r"([a-z\u00e0-\u00ff])([A-Z\u00c0-\u00df])")
_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ALPHA_NUM_RE = re.compile(r"([A-Za-z])(\d)|(\d)([A-Za-z])")

# Common social-media compound hashtag suffixes/prefixes that appear frequently in MVSA
_COMPOUND_HINTS = {
    "profoundlove": "profound love",
    "legday": "leg day",
    "happybday": "happy birthday",
    "happybirthday": "happy birthday",
    "valentinesday": "valentines day",
    "goodmorning": "good morning",
    "goodnight": "good night",
    "throwbackthursday": "throwback thursday",
    "flashbackfriday": "flashback friday",
    "instagood": "instagram good",
    "instalove": "instagram love",
    "instalike": "instagram like",
    "instadaily": "instagram daily",
    "photooftheday": "photo of the day",
    "picoftheday": "pic of the day",
    "bestoftheday": "best of the day",
    "followme": "follow me",
    "followback": "follow back",
    "loveit": "love it",
    "hateit": "hate it",
    "feelgood": "feel good",
    "feelbad": "feel bad",
    "blacklivesmatter": "black lives matter",
    "mentalhealth": "mental health",
    "selfharm": "self harm",
    "brokenheart": "broken heart",
    "heartbroken": "heart broken",
    "sadness": "sadness",
    "realshit": "real shit",
    "wtf": "what the fuck",
    "omg": "oh my god",
    "lol": "laughing out loud",
    "lmao": "laughing",
    "smh": "shaking my head",
    "tbt": "throwback thursday",
    "rip": "rest in peace",
    "bday": "birthday",
    "gafasdesol": "gafas de sol",
    "nowplaying": "now playing",
    "newmusic": "new music",
    "hiphop": "hip hop",
    "kpop": "kpop",
}


def read_text_file(path: str | Path, decode_mode: str = "gb18030_fallback") -> Tuple[str, str]:
    """Read a text file with explicit encoding detection/fallback.

    Returns:
        (decoded_text, encoding_used)
    """
    raw = Path(path).read_bytes()
    if decode_mode == "utf8_ignore":
        return raw.decode("utf-8", errors="ignore"), "utf-8-ignore"

    for enc in ("utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def split_hashtag(tag: str) -> str:
    """Convert a hashtag payload (without '#') into readable words."""
    tag = tag.strip("_")
    if not tag:
        return ""
    lower = tag.lower()
    if lower in _COMPOUND_HINTS:
        return _COMPOUND_HINTS[lower]

    # Replace underscores and hyphens with spaces
    spaced = re.sub(r"[_\-]+", " ", tag)
    # Split CamelCase & acronym boundaries
    spaced = _CAMEL_2_RE.sub(r"\1 \2", spaced)
    spaced = _CAMEL_1_RE.sub(r"\1 \2", spaced)
    # Split letter-digit transitions (e.g., Safety4Bapuji -> Safety 4 Bapuji)
    spaced = _ALPHA_NUM_RE.sub(lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}", spaced)
    spaced = _MULTI_SPACE_RE.sub(" ", spaced).strip()

    # Preserve readability for ALL-CAPS tags (e.g., ANGER -> anger, while leaving mixed case intact)
    if spaced.isupper() and len(spaced) > 3:
        spaced = spaced.lower()
    return spaced


def clean_text(text: str, mode: str = "clean_keep_hashtag") -> str:
    """Apply configurable text normalization for ablation experiments."""
    text = html.unescape(text or "").strip()

    if mode in ("raw_ignore", "gb18030_raw"):
        return _MULTI_SPACE_RE.sub(" ", text).strip()

    # Remove leading RT @username: prefix
    text = _RT_PREFIX_RE.sub("", text)
    # Remove URLs (including truncated 'htt…')
    text = _URL_RE.sub(" ", text)

    if mode == "clean_drop_hashtag":
        text = _HASHTAG_RE.sub(" ", text)
        text = _MENTION_RE.sub(" ", text)
    elif mode == "clean_keep_at":
        text = _HASHTAG_RE.sub(lambda m: " " + split_hashtag(m.group(1)) + " ", text)
        text = _MENTION_RE.sub(lambda m: " " + m.group(0)[1:] + " ", text)
    elif mode == "clean_keep_hashtag":
        text = _HASHTAG_RE.sub(lambda m: " " + split_hashtag(m.group(1)) + " ", text)
        text = _MENTION_RE.sub(" ", text)
    else:
        raise ValueError(f"Unknown text preprocessing mode: {mode}")

    # Replace sequences of 2+ '?' (corrupted emojis from ANSI export) with single space
    # Keep single '?' when it functions as a real question mark
    text = _BROKEN_QMARKS_RE.sub(" ", text)
    # Remove stray replacement characters or trailing ellipsis artifacts
    text = text.replace("\ufffd", " ").replace("…", " ")
    # Normalize repeated punctuation (e.g. '!!!!!' -> '!!') while preserving emphatic cues
    text = re.sub(r"([!]){3,}", "!!", text)
    text = re.sub(r"([.]){4,}", "...", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    # Guard against completely empty text after cleaning (fallback to minimal marker)
    if not text:
        text = "[empty]"
    return text
