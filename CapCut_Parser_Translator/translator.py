import sys
import time


def translate_subtitles(subtitles, source_lang, target_lang, batch_size=4500):
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        sys.exit(
            "Error: 'deep-translator' package is required for translation.\n"
            "Install it with: pip install deep-translator"
        )

    # Build batches respecting character limit
    batches = []
    current_batch = []
    current_chars = 0
    for i, sub in enumerate(subtitles):
        text_len = len(sub.text)
        if current_chars + text_len > batch_size and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(i)
        current_chars += text_len
    if current_batch:
        batches.append(current_batch)

    total_batches = len(batches)
    translator = GoogleTranslator(source=source_lang, target=target_lang)

    for batch_num, batch_indices in enumerate(batches, start=1):
        texts = [subtitles[i].text for i in batch_indices]
        chars = sum(len(t) for t in texts)
        print(f"  Translating batch {batch_num}/{total_batches} ({chars} chars, {len(texts)} subtitles)...")

        translated = None
        # Attempt batch translation with one retry
        for attempt in range(2):
            try:
                translated = translator.translate_batch(texts)
                break
            except Exception as e:
                if attempt == 0:
                    print(f"  Batch {batch_num} failed ({e}), retrying...", file=sys.stderr)
                    time.sleep(2)
                else:
                    print(f"  Batch {batch_num} retry failed. Falling back to individual translation.", file=sys.stderr)

        if translated and len(translated) == len(batch_indices):
            for idx, trans_text in zip(batch_indices, translated):
                if trans_text:
                    subtitles[idx].text = trans_text
        else:
            # Fallback: translate one by one
            for idx in batch_indices:
                try:
                    result = translator.translate(subtitles[idx].text)
                    if result:
                        subtitles[idx].text = result
                except Exception as e:
                    print(f"  Warning: Could not translate subtitle {subtitles[idx].index}: {e}", file=sys.stderr)

    return subtitles
