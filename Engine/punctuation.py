"""Local truecasing and punctuation for live captions and finished dictation."""
from queue import SimpleQueue
import re
from threading import Thread


_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
# 1-800-BAD-CODE/punct_cap_seg_47_language (Polish + 46 languages):
# post_labels: 0=<NULL>, 1=".", 2=",", 3="?" (indices 4..15 are non-Latin marks).
_MARKS_47LANG = ("", ".", ",", "?")
# Legacy 1-800-BAD-CODE/punctuation_fullstop_truecase_english:
_MARKS_EN = ("", "", ".", ",", "?")  # Avoid inserting full stops inside acronyms.

MODEL_CANDIDATES = (
    ("polish.model", "polish.onnx", _MARKS_47LANG, 128, "cześć"),
    ("english.model", "english.onnx", _MARKS_EN, 256, "hello"),
)


def _resolve_model(folder):
    for sp_name, onnx_name, marks, max_len, warm_word in MODEL_CANDIDATES:
        if (folder / sp_name).is_file() and (folder / onnx_name).is_file():
            return sp_name, onnx_name, marks, max_len, warm_word
    return None


def safe_result(source, candidate):
    """Only case and a single sentence mark after a word may change."""
    words, proposed = source.split(" "), candidate.split(" ")
    if len(words) != len(proposed):
        return source
    result = []
    for original, token in zip(words, proposed):
        suffix = token[-1:] if token.endswith((".", ",", "?")) else ""
        word = token.removesuffix(suffix)
        if (not _WORD.fullmatch(original) or not _WORD.fullmatch(word)
                or word.lower() != original.replace("’", "'").lower()):
            return source
        # Preserve names, identifiers, numbers and the original apostrophe style.
        if original.islower() and not any(c.isdigit() for c in original):
            original = "".join(c.upper() if predicted.isupper() else c
                               for c, predicted in zip(original, word))
        result.append(original + suffix)
    return " ".join(result)


class Punctuator:
    """Local ONNX punctuation and truecasing (Polish 47-lang or English), CPU only."""

    def __init__(self, folder):
        import onnxruntime as ort
        import sentencepiece as sp

        resolved = _resolve_model(folder)
        if resolved is None:
            raise FileNotFoundError("No punctuation model found in assets folder")
        sp_name, onnx_name, marks, max_len, warm_word = resolved
        self.marks = marks
        self.max_len = max_len
        self.warm_word = warm_word

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.tokenizer = sp.SentencePieceProcessor(model_file=str(folder / sp_name))
        self.model = ort.InferenceSession(str(folder / onnx_name), options,
                                          providers=["CPUExecutionProvider"])

    def format(self, text):
        import numpy as np

        if len(text) > 4096 or not all(_WORD.fullmatch(word) for word in text.split(" ")):
            return text
        ids = self.tokenizer.encode(text.replace("’", "'").lower(), add_bos=True, add_eos=True)
        max_len = getattr(self, "max_len", 256)
        if len(ids) > max_len:  # Training limit. Never truncate a long dictation.
            return text
        _, marks, caps, _ = self.model.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})
        mark_table = getattr(self, "marks", _MARKS_47LANG)
        output = []
        for i, token in enumerate(ids[1:-1], start=1):
            piece = self.tokenizer.id_to_piece(token)
            chars = "".join(c.upper() if j < 16 and caps[0, i, j] else c
                            for j, c in enumerate(piece))
            mark_id = int(marks[0, i])
            # SentencePiece can emit a standalone leading "▁" piece before non-ASCII words;
            # never attach post-punctuation to a whitespace-only token.
            mark = mark_table[mark_id] if piece != "▁" and 0 <= mark_id < len(mark_table) else ""
            output.append(chars + mark)
        return safe_result(text, "".join(output).replace("▁", " ").strip())


class PunctuationWorker:
    """Load, format and unload on a single background thread in request order."""

    _WARM = object()
    _UNLOAD = object()

    def __init__(self, emit, *, folder, warm=False):
        self.emit = emit
        self.folder = folder
        self.jobs = SimpleQueue()
        self.thread = Thread(target=self._run, name="punctuation", daemon=True)
        self.thread.start()
        if warm:
            self.warm()

    def warm(self):
        self.jobs.put(self._WARM)

    def request(self, key, text):
        self.jobs.put((key, text))

    def unload(self):
        self.jobs.put(self._UNLOAD)

    def close(self):
        self.jobs.put(None)
        self.thread.join(timeout=2)

    def _run(self):
        model = None
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if job is self._UNLOAD:
                model = None
                continue
            try:
                if model is None and _resolve_model(self.folder) is not None:
                    model = Punctuator(self.folder)
                if job is self._WARM:
                    if model is not None:
                        model.format(getattr(model, "warm_word", "cześć"))
                    continue
                result = model.format(job[1]) if model is not None else job[1]
            except Exception:
                # Formatting is optional. Do not log a user's text on failures.
                if job is self._WARM:
                    continue
                result = job[1]
            self.emit("formatted", id=job[0], text=result)
            del job, result
