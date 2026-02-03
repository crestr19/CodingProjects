# CapCut Subtitle Parser & Translator

Parse CapCut project files into standard SRT subtitles and translate them to 15+ languages using Google Translate (free, no API key required).

## Features

- **CapCut JSON to SRT** -- Extract subtitle tracks from CapCut project files and export as `.srt`
- **SRT Translation** -- Translate existing `.srt` files without re-parsing the original project
- **Multi-track support** -- Export track 1, track 2, or both merged
- **Short subtitle merging** -- Combine short consecutive subtitles into longer, more readable ones
- **Batch translation** -- Efficient batched requests with automatic retry and per-subtitle fallback
- **GUI and CLI** -- Use whichever interface you prefer

## Installation

```bash
pip install -r requirements.txt
```

The only external dependency is `deep-translator` (needed for translation). Parsing works with no dependencies beyond the Python standard library.

## Usage

### GUI

```bash
python gui.py
```

The GUI provides:
- File type selection (JSON or SRT)
- File browser
- Track and min-words options (JSON only)
- Language dropdown with 16 languages
- Parse and Translate buttons
- Live log output

### CLI

**Parse CapCut JSON to SRT:**

```bash
python capcut_to_srt.py Subtitles.json
```

**Parse and translate in one step:**

```bash
python capcut_to_srt.py Subtitles.json --translate fr
```

**Translate an existing SRT file:**

```bash
python capcut_to_srt.py Subtitles.srt --translate en
```

**Select a specific track:**

```bash
python capcut_to_srt.py Subtitles.json --track 1
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--track` | `both` | Which text track to export: `1`, `2`, or `both` |
| `--translate LANG` | -- | Target language code (e.g., `en`, `fr`, `pt`, `ja`) |
| `--source-lang` | `auto` | Source language for translation |
| `--output` | auto | Output file path |
| `--batch-size` | `4500` | Character limit per translation batch |
| `--min-words` | `5` | Minimum words per subtitle (use `1` to disable merging) |

## Project Structure

```
capcut_to_srt.py   # CLI entry point
gui.py             # Tkinter GUI
models.py          # Subtitle dataclass
parser.py          # JSON/SRT loading, subtitle extraction, merging
formatter.py       # SRT formatting and time conversion
translator.py      # Batched Google Translate via deep-translator
requirements.txt   # Python dependencies
```

## Supported Languages

The GUI includes a curated dropdown, but the CLI accepts any language code supported by Google Translate: `en`, `fr`, `pt`, `de`, `it`, `ja`, `ko`, `zh-CN`, `ru`, `ar`, `hi`, `nl`, `sv`, `tr`, `pl`, and more.

## Requirements

- Python 3.8+
- `deep-translator` (for translation only)
