import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import listening
from score_listening import score

# Made up: pairs 1 to 10 are apollo, 11 to 20 flashsr, the upscaled side is always A.
KEY = json.dumps(
    {"pairs": [{"pair": n, "model": "apollo" if n <= 10 else "flashsr", "upscaled": "a"} for n in range(1, 21)]}
).encode()
ID = hashlib.sha256(KEY).hexdigest()[:8]


def line(apollo: int, flashsr: int, key_id: str = ID) -> str:
    sides = ["A"] * apollo + ["B"] * (10 - apollo) + ["A"] * flashsr + ["B"] * (10 - flashsr)
    return f"upscale-ab v1 {key_id} " + " ".join(f"{n}{side}" for n, side in enumerate(sides, 1))


class ScoreTest(unittest.TestCase):
    def test_counts_per_model_and_passes_at_eight(self):
        models = score(line(8, 7), KEY)["models"]
        self.assertEqual(models["apollo"], {"chosen": 8, "of": 10, "passed": True})
        self.assertEqual(models["flashsr"], {"chosen": 7, "of": 10, "passed": False})

    def test_refuses_another_keys_line(self):
        with self.assertRaisesRegex(ValueError, "belongs to key"):
            score(line(8, 8, "00000000"), KEY)

    def test_refuses_a_missing_or_double_answer(self):
        complete = line(8, 8)
        for broken in (complete.rsplit(" ", 1)[0], complete + " 1B", complete.replace("20B", "19B")):
            with self.assertRaisesRegex(ValueError, "one answer for each"):
                score(broken, KEY)


class BuildTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source, self.page, self.key = root / "own", root / "listening", root / "key" / "key.json"
        self.source.mkdir()
        noise = np.random.default_rng(0).standard_normal((listening.RATE_48K, 2)) * 0.1
        for song in ("01", "02"):
            for gain, version in enumerate(("original", *listening.MODELS), 1):
                sf.write(self.source / f"{song}.{version}.wav", noise * gain / 3, listening.RATE_48K, "PCM_24")

    def test_showings_are_never_neighbours(self):
        for _ in range(200):
            order = listening.showings(["01", "02"])
            self.assertEqual(sorted(order), sorted([(s, m) for s in ("01", "02") for m in listening.MODELS] * 2))
            self.assertTrue(all(first != second for first, second in zip(order, order[1:])))

    def test_files_of_a_pair_differ_only_in_sound(self):
        sha256 = listening.build(self.source, self.page, self.key)
        self.assertEqual(sha256, hashlib.sha256(self.key.read_bytes()).hexdigest())
        waves = sorted(self.page.glob("*.wav"))
        self.assertEqual(len(waves), 16)
        self.assertEqual(len({path.stat().st_size for path in waves}), 1)
        self.assertEqual(len({path.read_bytes()[:44] for path in waves}), 1)
        self.assertEqual({path.stat().st_mtime for path in self.page.iterdir()}, {listening.FILE_TIME})
        for first, second in zip(waves[::2], waves[1::2]):
            levels = [listening.level_db(listening.read_48k(path)) for path in (first, second)]
            self.assertLess(abs(levels[0] - levels[1]), 0.1)

    def test_keeps_an_existing_key(self):
        listening.build(self.source, self.page, self.key)
        before = hashlib.sha256(self.key.read_bytes()).hexdigest()
        with self.assertRaises(SystemExit):
            listening.build(self.source, self.page, self.key)
        self.assertEqual(before, hashlib.sha256(self.key.read_bytes()).hexdigest())
        self.assertNotEqual(before, listening.build(self.source, self.page, self.key, force=True))


if __name__ == "__main__":
    unittest.main()
