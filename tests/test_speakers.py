"""Who is speaking: labelling people, and learning your voice. Uses made-up numbers, no audio."""

import unittest

import numpy as np

from transcriber.learn import Voice, is_ambiguous, recurring_voices
from transcriber.speakers import label_clusters, settle_unclear


def label(talk, scores, has_voiceprint=True):
    return label_clusters(talk, scores, has_voiceprint, me_threshold=0.5)


class Labelling(unittest.TestCase):
    def test_conversation(self):
        result = label({0: 100, 1: 60}, {0: 0.8, 1: 0.1})
        self.assertEqual(result.labels, {0: "Me", 1: "Interviewer"})
        self.assertEqual(result.kind, "conversation")

    def test_nobody_is_forced_to_be_me(self):
        result = label({0: 20, 1: 60}, {0: 0.45, 1: 0.1})
        self.assertEqual(result.labels, {1: "Speaker 1", 0: "Speaker 2"})
        self.assertEqual(result.kind, "without_you")
        self.assertIn("0.45", result.warnings[0])

    def test_solo_recording(self):
        result = label({0: 300, 1: 4}, {0: 0.8, 1: 0.2})
        self.assertEqual(result.kind, "only_you")

    def test_several_clusters_can_be_you(self):
        result = label({0: 50, 1: 40, 2: 30}, {0: 0.8, 1: 0.2, 2: 0.6})
        self.assertEqual(result.labels, {0: "Me", 1: "Interviewer", 2: "Me"})

    def test_without_voiceprint_the_biggest_talker_is_a_flagged_guess(self):
        result = label({0: 10, 1: 90}, {0: None, 1: None}, has_voiceprint=False)
        self.assertEqual(result.labels[1], "Me")
        self.assertEqual(result.kind, "unverified")
        self.assertIn("GUESS", result.warnings[0])

    def test_silence(self):
        self.assertEqual(label({}, {}).kind, "no_speech")


class Unclear(unittest.TestCase):
    me, them = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    muttering = np.array([0.6, 0.1, 0.79])  # weak match, but nothing like the other person
    leaning_other = np.array([0.55, 0.8, 0.23])

    def settle(self, scores):
        vectors = {0: self.me, 1: self.them, 2: self.muttering, 3: self.leaning_other}
        return settle_unclear(vectors, dict.fromkeys(vectors, 30.0), scores, 0.7)

    def test_decided_by_the_clear_voices_in_the_same_recording(self):
        unclear = self.settle({0: 0.95, 1: 0.3, 2: 0.58, 3: 0.55})
        self.assertEqual(unclear, {2: True, 3: False})
        result = label_clusters(
            {0: 100, 1: 60, 2: 30, 3: 30}, {0: 0.95, 1: 0.3, 2: 0.58, 3: 0.55}, True, 0.7, unclear
        )
        self.assertEqual(result.labels[2], "Me")
        self.assertEqual(result.labels[3], "Interviewer")

    def test_no_clear_example_of_you_means_nobody_is_promoted(self):
        self.assertEqual(self.settle({0: 0.64, 1: 0.3, 2: 0.58, 3: 0.55}), {})


def voice(file, person, noise_seed):
    """A unit vector near the axis for `person`, as the same voice varies between files."""
    vector = np.random.default_rng(noise_seed).normal(0, 0.12, 32)
    vector[person] += 1.0
    return Voice(file, vector / np.linalg.norm(vector), 60.0, 0.0)


class Learning(unittest.TestCase):
    def test_finds_the_voice_present_in_the_most_files(self):
        voices = [voice(f"f{i}", 0, i) for i in range(6)]
        voices += [voice(f"f{i}", 1 + i, 100 + i) for i in range(6)]  # new interviewer each time
        found = recurring_voices(voices)
        self.assertEqual(len(found[0].matches), 6)
        self.assertGreater(found[0].vector[0], 0.9)
        self.assertFalse(is_ambiguous(found))

    def test_a_file_without_you_is_not_matched(self):
        voices = [voice(f"f{i}", 0, i) for i in range(4)] + [voice("other", 5, 50)]
        self.assertNotIn("other", recurring_voices(voices)[0].matches)

    def test_two_equally_common_voices_need_a_person_to_decide(self):
        voices = [voice(f"f{i}", 0, i) for i in range(5)]
        voices += [voice(f"f{i}", 1, 100 + i) for i in range(5)]
        self.assertTrue(is_ambiguous(recurring_voices(voices)))

    def test_nothing_to_learn_from(self):
        self.assertEqual(recurring_voices([]), [])


if __name__ == "__main__":
    unittest.main()
