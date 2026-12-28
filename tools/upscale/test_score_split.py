"""Tests of the split scorer on synthetic signals."""

import unittest

import numpy as np

from score_split import judge, paired_gains, score_stem, verdicts, wins
from split_versions import vocal_window

RATE = 44_100


def tone(frequency: float, amplitude: float = 0.5) -> np.ndarray:
    """(samples, 2) of one second."""
    wave = amplitude * np.sin(2 * np.pi * frequency * np.arange(RATE) / RATE)
    return np.stack([wave, wave], axis=1)


def gains(vocals: float, instrumental: float) -> dict[str, float]:
    return {"vocals": vocals, "instrumental": instrumental}


def track(vocals: float, instrumental: float) -> dict:
    return {
        "vocals": {"full": vocals, "low": vocals},
        "instrumental": {"full": instrumental, "low": instrumental},
    }


class ScoreTest(unittest.TestCase):
    def test_known_error_gives_known_db(self) -> None:
        truth = tone(440)
        scores = score_stem(truth, truth * 0.9, RATE)
        self.assertAlmostEqual(scores["full"], 20.0, places=6)
        self.assertAlmostEqual(scores["low"], 20.0, places=6)

    def test_content_above_10_khz_does_not_change_the_low_band(self) -> None:
        truth = tone(440)
        clean = score_stem(truth, truth * 0.9, RATE)
        treble = tone(15_000, 0.2)
        for reference, estimate in ((truth, truth * 0.9 + treble), (truth + treble, truth * 0.9)):
            scores = score_stem(reference, estimate, RATE)
            self.assertAlmostEqual(scores["low"], clean["low"], places=6)
            self.assertLess(scores["full"], clean["full"] - 1)


class RuleTest(unittest.TestCase):
    def test_p3_at_above_and_below_its_limits(self) -> None:
        self.assertTrue(wins(gains(0.1, 0.0)))
        self.assertTrue(wins(gains(-0.1, 0.1)))
        self.assertTrue(wins(gains(0.5, 0.2)))
        self.assertFalse(wins(gains(0.099, 0.099)))
        self.assertFalse(wins(gains(0.5, -0.101)))

    def test_exact_limits_survive_float_error(self) -> None:
        self.assertTrue(wins(gains(10.3 - 10.2, 10.1 - 10.2)))

    def test_gains_are_paired_by_track(self) -> None:
        tracks = {"01": {"a": track(11, 1)}, "02": {"a": track(2, 2)}, "03": {"a": track(30, 3)}}
        base = {"01": {"b": track(10, 1)}, "02": {"b": track(1, 1)}, "03": {"b": track(25, 1)}}
        self.assertEqual(paired_gains(tracks, "a", base, "b", "full"), gains(1.0, 1.0))

    def test_a_candidate_wins_if_one_of_its_versions_passes(self) -> None:
        verdict = judge("flashsr", [{"gains": gains(0.4, -0.3)}, {"gains": gains(0.2, 0.0)}])
        self.assertEqual((verdict["verdict"], verdict["gains"]), ("win", gains(0.2, 0.0)))

    def test_flashsr_is_compared_with_the_better_codec_below_10_khz(self) -> None:
        versions = ["aac-128", "opus-128", "aac-128-flashsr"]
        scores = {"aac-128": track(8, 8), "opus-128": track(9, 9), "aac-128-flashsr": track(8.5, 8.5)}
        found = {v["candidate"]: v for v in verdicts({"01": scores}, versions, None)}
        self.assertEqual(found["opus"]["verdict"], "win")
        self.assertEqual((found["flashsr"]["against"], found["flashsr"]["verdict"]), ("opus-128", "drop"))

    def test_overlap_is_judged_against_the_baseline_run(self) -> None:
        found = verdicts({"01": {"aac-128": track(8.2, 8)}}, ["aac-128"], {"01": {"aac-128": track(8, 8)}})
        self.assertEqual([(v["candidate"], v["verdict"]) for v in found], [("overlap", "win")])


class WindowTest(unittest.TestCase):
    def test_window_with_the_most_vocal_energy(self) -> None:
        vocals = np.zeros((2, 10 * RATE), dtype=np.float32)
        vocals[:, 6 * RATE : 8 * RATE] = 0.5
        self.assertEqual(vocal_window(vocals, window_s=3), 5)


if __name__ == "__main__":
    unittest.main()
