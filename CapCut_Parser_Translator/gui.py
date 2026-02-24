import io
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk, font as tkfont

from parser import load_capcut_json, extract_subtitles, merge_short_subtitles, load_srt
from formatter import format_srt, write_srt, generate_output_path
from translator import translate_subtitles

LANGUAGES = [
    ("-- None --", ""),
    ("English", "en"),
    ("French", "fr"),
    ("Portuguese", "pt"),
    ("German", "de"),
    ("Italian", "it"),
    ("Japanese", "ja"),
    ("Korean", "ko"),
    ("Chinese (Simplified)", "zh-CN"),
    ("Russian", "ru"),
    ("Arabic", "ar"),
    ("Hindi", "hi"),
    ("Dutch", "nl"),
    ("Swedish", "sv"),
    ("Turkish", "tr"),
    ("Polish", "pl"),
]

# ── Color palette ────────────────────────────────────────────────────
BG           = "#1e1e2e"
BG_SECONDARY = "#282840"
BG_WIDGET    = "#313150"
FG           = "#cdd6f4"
FG_DIM       = "#7f849c"
ACCENT       = "#89b4fa"
ACCENT_HOVER = "#74c7ec"
GREEN        = "#a6e3a1"
GREEN_HOVER  = "#94e2d5"
RED          = "#f38ba8"
BORDER       = "#45475a"


class TextRedirector(io.TextIOBase):
    """Redirect stdout/stderr writes to a tkinter Text widget."""

    def __init__(self, text_widget, tag=""):
        self.text_widget = text_widget
        self.tag = tag

    def write(self, s):
        self.text_widget.after(0, self._append, s)
        return len(s)

    def _append(self, s):
        self.text_widget.configure(state="normal")
        self.text_widget.insert("end", s, (self.tag,))
        self.text_widget.see("end")
        self.text_widget.configure(state="disabled")

    def flush(self):
        pass


class App:
    def __init__(self, root):
        self.root = root
        root.title("CapCut Subtitle Tool")
        root.resizable(True, True)
        root.minsize(500, 450)
        root.configure(bg=BG)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.file_path = ""
        self._configure_styles()
        self._build_ui()
        self._on_filetype_change()

    # ── Styling ──────────────────────────────────────────────────────

    def _configure_styles(self):
        self.font_main = tkfont.Font(family="Segoe UI", size=10)
        self.font_bold = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self.font_title = tkfont.Font(family="Segoe UI", size=14, weight="bold")
        self.font_small = tkfont.Font(family="Segoe UI", size=9)
        self.font_log = tkfont.Font(family="Consolas", size=9)

        style = ttk.Style()
        style.theme_use("clam")

        # General
        style.configure(".", background=BG, foreground=FG, font=self.font_main)
        style.configure("TFrame", background=BG)

        # LabelFrame
        style.configure(
            "Card.TLabelframe", background=BG_SECONDARY,
            bordercolor=BORDER, relief="flat",
        )
        style.configure(
            "Card.TLabelframe.Label", background=BG_SECONDARY,
            foreground=ACCENT, font=self.font_bold,
        )

        # Labels
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Inner.TLabel", background=BG_SECONDARY, foreground=FG)
        style.configure("Dim.TLabel", background=BG, foreground=FG_DIM, font=self.font_small)
        style.configure("FilePath.TLabel", background=BG_SECONDARY, foreground=FG_DIM)

        # Radio buttons
        style.configure("TRadiobutton", background=BG_SECONDARY, foreground=FG, font=self.font_main)
        style.map("TRadiobutton", background=[("active", BG_SECONDARY)])

        # Combobox
        style.configure(
            "TCombobox", fieldbackground=BG_WIDGET, background=BG_WIDGET,
            foreground=FG, arrowcolor=ACCENT, bordercolor=BORDER,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_WIDGET), ("disabled", BG)],
            foreground=[("disabled", FG_DIM)],
        )

        # Spinbox
        style.configure(
            "TSpinbox", fieldbackground=BG_WIDGET, background=BG_WIDGET,
            foreground=FG, arrowcolor=ACCENT, bordercolor=BORDER,
        )
        style.map("TSpinbox", fieldbackground=[("disabled", BG)], foreground=[("disabled", FG_DIM)])

        # Buttons
        style.configure(
            "Select.TButton", background=BG_WIDGET, foreground=FG,
            bordercolor=BORDER, font=self.font_main, padding=(16, 6),
        )
        style.map("Select.TButton", background=[("active", BORDER), ("disabled", BG)])

        style.configure(
            "Parse.TButton", background=GREEN, foreground="#1e1e2e",
            bordercolor=GREEN, font=self.font_bold, padding=(20, 8),
        )
        style.map(
            "Parse.TButton",
            background=[("active", GREEN_HOVER), ("disabled", BORDER)],
            foreground=[("disabled", FG_DIM)],
        )

        style.configure(
            "Translate.TButton", background=ACCENT, foreground="#1e1e2e",
            bordercolor=ACCENT, font=self.font_bold, padding=(20, 8),
        )
        style.map(
            "Translate.TButton",
            background=[("active", ACCENT_HOVER), ("disabled", BORDER)],
            foreground=[("disabled", FG_DIM)],
        )

        # Scrollbar
        style.configure(
            "TScrollbar", background=BG_WIDGET, troughcolor=BG_SECONDARY,
            arrowcolor=ACCENT, bordercolor=BG_SECONDARY,
        )

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self):
        # Main container with padding
        container = ttk.Frame(self.root, padding=16)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(6, weight=1)  # Log area row expands

        # Title
        title = tk.Label(
            container, text="CapCut Subtitle Tool", font=self.font_title,
            bg=BG, fg=ACCENT, anchor="w",
        )
        title.grid(row=0, column=0, sticky="w", pady=(0, 12))

        # ── File type section ────────────────────────────────────────
        frame_type = ttk.LabelFrame(container, text="  File Type  ", style="Card.TLabelframe")
        frame_type.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        frame_type.columnconfigure(2, weight=1)

        self.file_type = tk.StringVar(value="json")
        ttk.Radiobutton(
            frame_type, text="JSON file", variable=self.file_type,
            value="json", command=self._on_filetype_change,
        ).grid(row=0, column=0, padx=(16, 8), pady=10)
        ttk.Radiobutton(
            frame_type, text="SRT file", variable=self.file_type,
            value="srt", command=self._on_filetype_change,
        ).grid(row=0, column=1, padx=8, pady=10)

        # ── File selection section ───────────────────────────────────
        frame_file = ttk.LabelFrame(container, text="  File  ", style="Card.TLabelframe")
        frame_file.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        frame_file.columnconfigure(1, weight=1)

        self.btn_select = ttk.Button(
            frame_file, text="Browse...", command=self._select_file,
            style="Select.TButton",
        )
        self.btn_select.grid(row=0, column=0, padx=(16, 8), pady=12)

        self.lbl_file = ttk.Label(
            frame_file, text="No file selected",
            style="FilePath.TLabel", width=52, anchor="w",
        )
        self.lbl_file.grid(row=0, column=1, padx=(0, 16), pady=12, sticky="w")

        # ── JSON options section ─────────────────────────────────────
        self.frame_json = ttk.LabelFrame(container, text="  JSON Options  ", style="Card.TLabelframe")
        self.frame_json.grid(row=3, column=0, sticky="ew", pady=(0, 8))

        ttk.Label(self.frame_json, text="Track:", style="Inner.TLabel").grid(
            row=0, column=0, padx=(16, 6), pady=10,
        )
        self.track_var = tk.StringVar(value="both")
        self.combo_track = ttk.Combobox(
            self.frame_json, textvariable=self.track_var,
            values=["1", "2", "both"], state="readonly", width=8,
        )
        self.combo_track.grid(row=0, column=1, padx=4, pady=10)

        ttk.Label(self.frame_json, text="Min Words:", style="Inner.TLabel").grid(
            row=0, column=2, padx=(24, 6), pady=10,
        )
        self.min_words_var = tk.StringVar(value="5")
        self.spin_min_words = ttk.Spinbox(
            self.frame_json, textvariable=self.min_words_var,
            from_=1, to=50, width=5,
        )
        self.spin_min_words.grid(row=0, column=3, padx=(4, 16), pady=10)

        # ── Translation section ──────────────────────────────────────
        frame_lang = ttk.LabelFrame(container, text="  Translation  ", style="Card.TLabelframe")
        frame_lang.grid(row=4, column=0, sticky="ew", pady=(0, 8))

        ttk.Label(frame_lang, text="Language:", style="Inner.TLabel").grid(
            row=0, column=0, padx=(16, 6), pady=10,
        )
        self.lang_var = tk.StringVar(value=LANGUAGES[0][0])
        self.combo_lang = ttk.Combobox(
            frame_lang, textvariable=self.lang_var,
            values=[name for name, _ in LANGUAGES], state="readonly", width=24,
        )
        self.combo_lang.grid(row=0, column=1, padx=(4, 16), pady=10)

        # ── Action buttons ───────────────────────────────────────────
        frame_actions = ttk.Frame(container)
        frame_actions.grid(row=5, column=0, sticky="ew", pady=(4, 8))

        self.btn_parse = ttk.Button(
            frame_actions, text="Parse to SRT", command=self._on_parse,
            style="Parse.TButton",
        )
        self.btn_parse.pack(side="left", padx=(0, 12))

        self.btn_translate = ttk.Button(
            frame_actions, text="Translate", command=self._on_translate,
            style="Translate.TButton",
        )
        self.btn_translate.pack(side="left")

        # ── Log area ─────────────────────────────────────────────────
        frame_log = ttk.LabelFrame(container, text="  Log  ", style="Card.TLabelframe")
        frame_log.grid(row=6, column=0, sticky="nsew", pady=(0, 0))
        frame_log.columnconfigure(0, weight=1)
        frame_log.rowconfigure(0, weight=1)

        self.log_text = tk.Text(
            frame_log, height=12, width=65, state="disabled", wrap="word",
            bg=BG_SECONDARY, fg=FG, insertbackground=FG,
            font=self.font_log, borderwidth=0, highlightthickness=0,
            padx=8, pady=8,
        )
        scrollbar = ttk.Scrollbar(frame_log, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=8)

        self.log_text.tag_configure("stderr", foreground=RED)

    # ── State management ─────────────────────────────────────────────

    def _on_filetype_change(self):
        is_json = self.file_type.get() == "json"
        state = "readonly" if is_json else "disabled"
        spin_state = "normal" if is_json else "disabled"

        self.combo_track.configure(state=state)
        self.spin_min_words.configure(state=spin_state)
        self.btn_parse.configure(state="normal" if is_json else "disabled")

        # Clear selected file when switching type
        self.file_path = ""
        self.lbl_file.configure(text="No file selected")

    def _select_file(self):
        if self.file_type.get() == "json":
            filetypes = [("JSON files", "*.json"), ("All files", "*.*")]
        else:
            filetypes = [("SRT files", "*.srt"), ("All files", "*.*")]

        path = filedialog.askopenfilename(filetypes=filetypes)
        if path:
            self.file_path = path
            # Show just the filename in the label, full path in tooltip-like fashion
            display = path if len(path) <= 60 else "..." + path[-(57):]
            self.lbl_file.configure(text=display)

    def _get_lang_code(self):
        name = self.lang_var.get()
        for label, code in LANGUAGES:
            if label == name:
                return code
        return ""

    # ── Actions ──────────────────────────────────────────────────────

    def _log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _log_error(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n", "stderr")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _set_busy(self, busy):
        state = "disabled" if busy else "normal"
        self.btn_select.configure(state=state)
        self.btn_translate.configure(state=state)
        if self.file_type.get() == "json":
            self.btn_parse.configure(state=state)

    def _on_parse(self):
        if not self.file_path:
            self._log_error("Error: No file selected.")
            return
        self._clear_log()
        self._set_busy(True)
        threading.Thread(target=self._run_parse, daemon=True).start()

    def _on_translate(self):
        if not self.file_path:
            self._log_error("Error: No file selected.")
            return
        lang_code = self._get_lang_code()
        if not lang_code:
            self._log_error("Error: Select a target language for translation.")
            return
        self._clear_log()
        self._set_busy(True)
        threading.Thread(target=self._run_translate, args=(lang_code,), daemon=True).start()

    def _run_parse(self):
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = TextRedirector(self.log_text)
        sys.stderr = TextRedirector(self.log_text, "stderr")
        try:
            data = load_capcut_json(self.file_path)
            track_indices = self._get_track_indices()
            subtitles = extract_subtitles(data, track_indices)
            print(f"Extracted {len(subtitles)} subtitles.")

            min_words = int(self.min_words_var.get())
            subtitles = merge_short_subtitles(subtitles, min_words)
            print(f"After merging (min {min_words} words): {len(subtitles)} subtitles.")

            srt_content = format_srt(subtitles)
            output_path = generate_output_path(self.file_path, None)
            write_srt(srt_content, output_path)
            print(f"Written {len(subtitles)} subtitles to {output_path}")
        except SystemExit as e:
            print(str(e), file=sys.stderr)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            self.root.after(0, self._set_busy, False)

    def _run_translate(self, lang_code):
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = TextRedirector(self.log_text)
        sys.stderr = TextRedirector(self.log_text, "stderr")
        try:
            if self.file_type.get() == "json":
                data = load_capcut_json(self.file_path)
                track_indices = self._get_track_indices()
                subtitles = extract_subtitles(data, track_indices)
                print(f"Extracted {len(subtitles)} subtitles.")

                min_words = int(self.min_words_var.get())
                subtitles = merge_short_subtitles(subtitles, min_words)
                print(f"After merging (min {min_words} words): {len(subtitles)} subtitles.")
            else:
                subtitles = load_srt(self.file_path)
                print(f"Loaded {len(subtitles)} subtitles from SRT file.")

            print(f"Translating to '{lang_code}'...")
            translate_subtitles(subtitles, "auto", lang_code)
            print("Translation complete.")

            srt_content = format_srt(subtitles)
            output_path = generate_output_path(self.file_path, lang_code)
            write_srt(srt_content, output_path)
            print(f"Written {len(subtitles)} subtitles to {output_path}")
        except SystemExit as e:
            print(str(e), file=sys.stderr)
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            self.root.after(0, self._set_busy, False)

    def _get_track_indices(self):
        track = self.track_var.get()
        if track == "1":
            return [1]
        elif track == "2":
            return [2]
        return [1, 2]


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
