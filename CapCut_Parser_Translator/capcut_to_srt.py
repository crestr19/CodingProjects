import argparse
import os
import sys

from parser import load_capcut_json, extract_subtitles, merge_short_subtitles, load_srt
from formatter import format_srt, write_srt, generate_output_path
from translator import translate_subtitles


def build_parser():
    ap = argparse.ArgumentParser(
        description="Parse CapCut JSON subtitles to SRT, or translate an existing SRT file."
    )
    ap.add_argument("input", help="Path to CapCut JSON file or existing SRT file")
    ap.add_argument(
        "--track",
        choices=["1", "2", "both"],
        default="both",
        help="Which text track to export: 1 (first), 2 (second), both (merged). Default: both",
    )
    ap.add_argument(
        "--translate",
        metavar="LANG",
        help="Translate subtitles to target language code (e.g., en, fr, pt). Uses Google Translate (free).",
    )
    ap.add_argument(
        "--output",
        help="Output SRT file path. Default: auto-generated from input filename.",
    )
    ap.add_argument(
        "--source-lang",
        default="auto",
        help="Source language for translation. Default: auto-detect.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=4500,
        help="Character limit per translation batch. Default: 4500.",
    )
    ap.add_argument(
        "--min-words",
        type=int,
        default=5,
        help="Minimum words per subtitle. Shorter subtitles are merged with the next. Default: 5. Use 1 to disable.",
    )
    return ap


def main():
    args = build_parser().parse_args()

    input_ext = os.path.splitext(args.input)[1].lower()

    if input_ext == ".srt":
        # SRT input: load directly, skip JSON parsing/track selection/merging
        print(f"Loading SRT file {args.input}...")
        subtitles = load_srt(args.input)
        print(f"Loaded {len(subtitles)} subtitles from SRT file.")

        if not args.translate:
            sys.exit("Error: SRT input requires --translate. Nothing to do without translation.")

    elif input_ext == ".json":
        # JSON input: original CapCut flow
        print(f"Loading {args.input}...")
        data = load_capcut_json(args.input)

        if args.track == "1":
            track_indices = [1]
        elif args.track == "2":
            track_indices = [2]
        else:
            track_indices = [1, 2]

        subtitles = extract_subtitles(data, track_indices)
        print(f"Extracted {len(subtitles)} subtitles from track(s) {args.track}.")

        if not subtitles:
            print("Warning: No subtitles found.")

        subtitles = merge_short_subtitles(subtitles, args.min_words)
        print(f"After merging (min {args.min_words} words): {len(subtitles)} subtitles.")

    else:
        sys.exit(f"Error: Unsupported file type '{input_ext}'. Use .json or .srt.")

    # Translate if requested
    if args.translate:
        print(f"Translating to '{args.translate}'...")
        translate_subtitles(subtitles, args.source_lang, args.translate, args.batch_size)
        print("Translation complete.")

    # Format and write SRT
    srt_content = format_srt(subtitles)
    output_path = args.output or generate_output_path(args.input, args.translate)
    write_srt(srt_content, output_path)
    print(f"Written {len(subtitles)} subtitles to {output_path}")


if __name__ == "__main__":
    main()
