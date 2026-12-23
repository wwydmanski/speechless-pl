import os
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from threading import Event, current_thread
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Engine"))
from punctuation import Punctuator, PunctuationWorker, safe_result


class PunctuationTests(unittest.TestCase):
    def test_only_sentence_marks_and_case_can_change(self):
        self.assertEqual(safe_result("yes i’m here can you see me", "Yes, I'm here. Can you see me?"),
                         "Yes, I’m here. Can you see me?")
        self.assertEqual(safe_result("is iOS 19 on my iPhone", "Is ios 19 on my iphone?"),
                         "Is iOS 19 on my iPhone?")
        self.assertEqual(safe_result("keep 03a", "Keep 03A."), "Keep 03a.")

    def test_polish_diacritics_case_and_punctuation(self):
        self.assertEqual(
            safe_result("cześć czy możemy przełożyć spotkanie na piątek",
                        "Cześć, czy możemy przełożyć spotkanie na piątek?"),
            "Cześć, czy możemy przełożyć spotkanie na piątek?",
        )
        self.assertEqual(
            safe_result("łódź gdańsk wrocław źródło żółć",
                        "Łódź, Gdańsk, Wrocław, źródło, żółć."),
            "Łódź, Gdańsk, Wrocław, źródło, żółć.",
        )
        # Reject altered diacritics or words
        self.assertEqual(safe_result("łódź", "Lodz."), "łódź")
        self.assertEqual(safe_result("część", "Cześć."), "część")

    def test_reject_changed_words_numbers_boundaries_and_punctuation(self):
        for source, candidate in [
            ("i can't", "I can."), ("i can", "I can't."), ("he'll call", "Hell call."),
            ("it’s here", "Its here."), ("go left", "Go right."), ("go now", "Now go."),
            ("we need 5", "We need 50."), ("5", "5.0"), ("go now", "Go."),
            ("here", "Over here."), ("thanks", "Thanks..."), ("5.25", "525."),
            ("email @example", "Email example."), ("go  now", "Go now."),
        ]:
            with self.subTest(source=source, candidate=candidate):
                self.assertEqual(safe_result(source, candidate), source)

    def test_unsupported_text_and_long_input_bypass_model(self):
        formatter = Punctuator.__new__(Punctuator)
        formatter.tokenizer = Mock()
        formatter.tokenizer.encode.return_value = list(range(257))
        formatter.model = Mock()
        for source in ("", "hi!\nthere", "it costs £5.20", "user@example.org",
                       "can't  wait", "x" * 4097, "word " * 254 + "word"):
            self.assertEqual(formatter.format(source), source)
        formatter.tokenizer.encode.assert_called_once()
        formatter.model.run.assert_not_called()

    def test_missing_files_return_raw_even_when_warm(self):
        with TemporaryDirectory() as root, patch("punctuation.Punctuator") as load:
            emit = Mock()
            worker = PunctuationWorker(emit, warm=True, folder=Path(root))
            worker.request(45, "i’m here")
            worker.close()
            load.assert_not_called()
            emit.assert_called_once_with("formatted", id=45, text="i’m here")

    def test_lazy_load_ordered_unload_reload_and_error_recovery(self):
        replies = Queue()
        started, release = Event(), Event()

        def format_text(text):
            if text == "slow":
                started.set()
                release.wait(2)
            if text == "fail":
                raise ValueError("inference error")
            return text.capitalize() + "."

        def emit(kind, id, text):
            replies.put((kind, id, text, current_thread()))

        with TemporaryDirectory() as root, patch("punctuation.Punctuator") as load:
            for name in ("english.model", "english.onnx"):
                (Path(root) / name).touch()
            load.return_value.format.side_effect = format_text
            worker = PunctuationWorker(emit, folder=Path(root))
            load.assert_not_called()
            worker.request(1, "slow")
            self.assertTrue(started.wait(1))
            worker.request(2, "fail")
            worker.unload()
            worker.request(3, "again")
            self.assertTrue(replies.empty())
            release.set()
            worker.close()
            self.assertEqual(load.call_count, 2)
            for key, text in enumerate(["Slow.", "fail", "Again."], 1):
                self.assertEqual(replies.get_nowait(), ("formatted", key, text, worker.thread))
            self.assertTrue(replies.empty())

    def test_warm_failure_is_silent_and_retried(self):
        with TemporaryDirectory() as root, patch("punctuation.Punctuator") as load:
            for name in ("english.model", "english.onnx"):
                (Path(root) / name).touch()
            model = Mock()
            model.format.return_value = "Hi."
            load.side_effect = [RuntimeError("load failed"), model]
            emit = Mock()
            worker = PunctuationWorker(emit, warm=True, folder=Path(root))
            worker.request(1, "hi")
            worker.close()
            emit.assert_called_once_with("formatted", id=1, text="Hi.")

    def test_reenabling_prewarms_one_model_for_all_caption_revisions(self):
        with TemporaryDirectory() as root, patch("punctuation.Punctuator") as load:
            for name in ("polish.model", "polish.onnx"):
                (Path(root) / name).touch()
            load.return_value.warm_word = "cześć"
            emit = Mock()
            worker = PunctuationWorker(emit, warm=True, folder=Path(root))
            worker.unload()
            worker.warm()
            worker.request(1, "czy możemy")
            worker.request(2, "czy możemy iść")
            worker.close()
            self.assertEqual(load.call_count, 2)
            self.assertEqual([args[0][0] for args in load.return_value.format.call_args_list],
                             ["cześć", "cześć", "czy możemy", "czy możemy iść"])
            self.assertEqual(emit.call_count, 2)

    @unittest.skipUnless(os.getenv("TEST_PUNCTUATION_DIR"), "Supply a local Polish model folder")
    def test_local_polish_model(self):
        model = Punctuator(Path(os.environ["TEST_PUNCTUATION_DIR"]))
        self.assertEqual(model.format("czy możemy spróbować jeszcze raz"), "Czy możemy spróbować jeszcze raz?")
        self.assertEqual(model.format("nie mam 50 złotych"), "Nie mam 50 złotych.")
        self.assertEqual(model.format("możesz przyjść wychodzę teraz"), "Możesz przyjść? Wychodzę teraz.")
