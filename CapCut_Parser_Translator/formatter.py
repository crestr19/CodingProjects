import os


def microseconds_to_srt_time(us):
    total_ms = us // 1000
    ms = total_ms % 1000
    total_seconds = total_ms // 1000
    seconds = total_seconds % 60
    total_minutes = total_seconds // 60
    minutes = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def srt_time_to_microseconds(time_str):
    """Convert SRT timestamp 'HH:MM:SS,mmm' to microseconds."""
    hours, minutes, rest = time_str.strip().split(":")
    seconds, millis = rest.split(",")
    total_ms = (int(hours) * 3600 + int(minutes) * 60 + int(seconds)) * 1000 + int(millis)
    return total_ms * 1000


def format_srt(subtitles):
    entries = []
    for sub in subtitles:
        start = microseconds_to_srt_time(sub.start_us)
        end = microseconds_to_srt_time(sub.start_us + sub.duration_us)
        entries.append(f"{sub.index}\n{start} --> {end}\n{sub.text}")
    return "\n\n".join(entries) + "\n"


def write_srt(srt_content, output_path):
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_content)


def generate_output_path(input_path, target_lang):
    stem = os.path.splitext(input_path)[0]
    if target_lang:
        return f"{stem}.{target_lang}.srt"
    return f"{stem}.srt"
