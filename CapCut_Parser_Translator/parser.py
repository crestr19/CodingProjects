import json
import os
import re
import sys

from models import Subtitle
from formatter import srt_time_to_microseconds


def _normalize_text(text):
    """Strip leading/trailing whitespace and collapse multiple spaces into one."""
    return re.sub(r" {2,}", " ", text.strip())


def load_capcut_json(filepath):
    if not os.path.isfile(filepath):
        sys.exit(f"Error: File not found: {filepath}")
    try:
        with open(filepath, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        sys.exit(f"Error: Invalid JSON in {filepath}: {e}")


def extract_subtitles(data, track_indices):
    materials = data.get("materials")
    if not materials or "texts" not in materials:
        sys.exit("Error: JSON does not appear to be a CapCut project file (missing 'materials.texts')")
    tracks = data.get("tracks")
    if not tracks:
        sys.exit("Error: JSON does not appear to be a CapCut project file (missing 'tracks')")

    # Build material_id -> text lookup
    text_lookup = {}
    for entry in materials["texts"]:
        mid = entry.get("id", "")
        content_raw = entry.get("content", "")
        if not content_raw:
            text_lookup[mid] = ""
            continue
        try:
            parsed = json.loads(content_raw)
            text_lookup[mid] = parsed.get("text", "")
        except (json.JSONDecodeError, TypeError):
            text_lookup[mid] = ""

    # Collect subtitles from specified tracks
    subtitles = []
    for ti in track_indices:
        if ti >= len(tracks):
            sys.exit(f"Error: Track {ti} not found. File has {len(tracks)} tracks (0-indexed).")
        track = tracks[ti]
        if track.get("type") != "text":
            sys.exit(f"Error: Track {ti} is type '{track.get('type')}', not 'text'.")
        for seg in track.get("segments", []):
            mid = seg.get("material_id", "")
            tr = seg.get("target_timerange", {})
            start_us = tr.get("start", 0)
            duration_us = tr.get("duration", 0)
            text = _normalize_text(text_lookup.get(mid, ""))
            if not text:
                continue
            subtitles.append(Subtitle(
                index=0,
                start_us=start_us,
                duration_us=duration_us,
                text=text,
                material_id=mid,
            ))

    subtitles.sort(key=lambda s: s.start_us)

    for i, sub in enumerate(subtitles, start=1):
        sub.index = i

    return subtitles


def load_srt(filepath):
    """Parse an SRT file into a list of Subtitle objects."""
    if not os.path.isfile(filepath):
        sys.exit(f"Error: File not found: {filepath}")

    with open(filepath, encoding="utf-8-sig") as f:
        content = f.read()

    content = content.replace("\r\n", "\n")
    blocks = re.split(r"\n\s*\n", content.strip())

    subtitles = []
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue

        try:
            index = int(lines[0].strip())
        except ValueError:
            continue

        time_match = re.match(
            r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
            lines[1].strip(),
        )
        if not time_match:
            continue

        start_us = srt_time_to_microseconds(time_match.group(1))
        end_us = srt_time_to_microseconds(time_match.group(2))
        duration_us = end_us - start_us

        text = " ".join(line.strip() for line in lines[2:])

        subtitles.append(Subtitle(
            index=index,
            start_us=start_us,
            duration_us=duration_us,
            text=text,
            material_id="",
        ))

    if not subtitles:
        sys.exit(f"Error: No subtitles found in {filepath}")

    return subtitles


def merge_short_subtitles(subtitles, min_words=5):
    if min_words <= 1 or not subtitles:
        return subtitles

    merged = []
    buf_words = []
    buf_start_us = 0
    buf_end_us = 0

    for sub in subtitles:
        sub_end_us = sub.start_us + sub.duration_us
        sub_words = sub.text.split()

        if not buf_words:
            # Start a new buffer
            buf_start_us = sub.start_us
            buf_end_us = sub_end_us
            buf_words = list(sub_words)
        else:
            # Remove repeated word at boundary
            if sub_words and buf_words and sub_words[0].lower() == buf_words[-1].lower():
                sub_words = sub_words[1:]
            buf_end_us = sub_end_us
            buf_words.extend(sub_words)

        if len(buf_words) >= min_words:
            merged.append(Subtitle(
                index=0,
                start_us=buf_start_us,
                duration_us=buf_end_us - buf_start_us,
                text=" ".join(buf_words),
                material_id="",
            ))
            buf_words = []

    # Emit remaining buffer
    if buf_words:
        merged.append(Subtitle(
            index=0,
            start_us=buf_start_us,
            duration_us=buf_end_us - buf_start_us,
            text=" ".join(buf_words),
            material_id="",
        ))

    # Re-assign sequential indices
    for i, sub in enumerate(merged, start=1):
        sub.index = i

    return merged
