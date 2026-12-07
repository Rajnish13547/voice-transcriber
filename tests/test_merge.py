import unittest

from transcriber.merge import assign_speakers, group_utterances, timestamp
from transcriber.speakers import Turn


def word(start, end, text):
    return {"start": start, "end": end, "text": text}


LABELS = {0: "Interviewer", 1: "Me", 2: "Interviewer"}


class AssignSpeakers(unittest.TestCase):
    turns = [Turn(0, 5, 0), Turn(5.5, 10, 1), Turn(10.5, 12, 2)]

    def labels(self, words):
        placed, _ = assign_speakers(words, self.turns, LABELS)
        return [w["speaker"] for w in placed]

    def test_words_take_the_label_of_their_turn(self):
        words = [word(1, 2, " a"), word(6, 7, " b"), word(11, 11.5, " c")]
        self.assertEqual(self.labels(words), ["Interviewer", "Me", "Interviewer"])

    def test_word_across_a_boundary_goes_to_larger_overlap(self):
        self.assertEqual(self.labels([word(4.9, 6.4, " x")]), ["Me"])

    def test_word_in_a_short_gap_goes_to_nearest_turn(self):
        self.assertEqual(self.labels([word(5.3, 5.45, " x")]), ["Me"])

    def test_word_far_from_speech_is_reported_not_labelled(self):
        placed, unplaced = assign_speakers([word(30, 31, " ghost")], self.turns, LABELS)
        self.assertEqual(placed, [])
        self.assertEqual(len(unplaced), 1)

    def test_long_turn_found_behind_later_short_turns(self):
        turns = [Turn(0, 100, 1), Turn(10, 11, 0), Turn(20, 21, 0)]
        placed, _ = assign_speakers([word(50, 51, " x")], turns, LABELS)
        self.assertEqual(placed[0]["speaker"], "Me")

    def test_no_turns_at_all(self):
        placed, unplaced = assign_speakers([word(0, 1, " x")], [], {})
        self.assertEqual((len(placed), len(unplaced)), (0, 1))


class Grouping(unittest.TestCase):
    def test_same_speaker_merges_until_speaker_changes_or_long_pause(self):
        words = [
            {**word(0, 1, " Hello"), "speaker": "Me"},
            {**word(1, 2, " there."), "speaker": "Me"},
            {**word(2, 3, " Hi."), "speaker": "Interviewer"},
            {**word(20, 21, " Next?"), "speaker": "Interviewer"},
        ]
        self.assertEqual(
            [u["text"] for u in group_utterances(words)], ["Hello there.", "Hi.", "Next?"]
        )

    def test_timestamp(self):
        self.assertEqual(timestamp(5399.9), "01:29:59")


if __name__ == "__main__":
    unittest.main()
