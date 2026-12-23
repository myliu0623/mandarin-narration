"""Verify the public samples only. No models, microphone, or network."""
from array import array
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
from pauses import read_wav, write_wav, gaps, move
from narrate import plan, assemble, stamp


class PublicDemo(unittest.TestCase):
    def test_reconstruct_all_pairs(self):
        for i, edit in enumerate(((2360, 90, 1070), (2510, 240, 1550), (820, 340, 2700)), 1):
            with self.subTest(i=i):
                a, sr = read_wav(root/f"docs/audio/{i}-source.wav")
                b, other = read_wav(root/f"docs/audio/{i}-moved.wav")
                self.assertEqual(sr, other)
                self.assertEqual(move(a, sr, *edit), b)
                self.assertEqual(len(a), len(b))
                self.assertEqual(sorted(a), sorted(b))

    def test_90_ms(self):
        for mode, left, right in [("source", 175, 165), ("moved", 85, 255)]:
            a, sr = read_wav(root/f"docs/audio/1-{mode}.wav")
            spans = gaps(a, sr)
            self.assertIn([2490-left, 2490], spans)
            self.assertIn([955, 955+right], spans)

    def test_reject_speech_and_overlap(self):
        a, sr = read_wav(root/"docs/audio/1-source.wav")
        for params in [(1300, 90, 1070), (2360, 90, 2370), (-10, 20, 1070),
                       (2360, 0, 1070), (2360, 90, 6500)]:
            with self.assertRaises(ValueError):
                move(a, sr, *params)

    def test_moving_later_uses_input_coordinates(self):
        a = array("h", [1]*800 + [5000]*800 + [2]*800)
        b = move(a, 8000, 20, 50, 250)
        self.assertEqual(b, a[:160]+a[560:2000]+a[160:560]+a[2000:])

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"test.wav"
            write_wav(f, array("h", [1, 2, 3]), 24000)
            with self.assertRaises(FileExistsError):
                write_wav(f, array("h", [123]), 24000)
            self.assertEqual(list(read_wav(f)[0]), [1, 2, 3])

    def test_selection_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rows = json.loads((root/"examples/selection.json").read_text(encoding="utf-8"))
            wrong = path/"wrong.json"
            wrong.write_text(json.dumps(rows[::-1]))
            with self.assertRaises(ValueError):
                assemble(root/"examples/segments.json", wrong, path/"out")
            self.assertFalse((path/"out").exists())

    def test_book(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"demo"
            script = root/"examples/segments.json"
            result = assemble(script, root/"examples/selection.json", out)
            self.assertEqual(result, (3, "00:00:14,250"))
            srt = (out/"book.srt").read_text(encoding="utf-8")
            self.assertEqual(srt.splitlines()[2::4], [s["text"] for s in plan(script)])
            with wave.open(str(out/"book.wav")) as f:
                self.assertEqual(stamp(f.getnframes(), f.getframerate()), result[1])
            with self.assertRaises(FileExistsError):
                assemble(script, root/"examples/selection.json", out)


if __name__ == "__main__":
    unittest.main()
