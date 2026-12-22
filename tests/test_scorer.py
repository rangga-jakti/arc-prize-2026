import unittest

from solver.search.scorer import is_perfect, score_against_all_pairs, score_prediction


class TestScorePrediction(unittest.TestCase):
    def test_perfect_match(self):
        self.assertEqual(score_prediction([[1, 2], [3, 4]], [[1, 2], [3, 4]]), 1.0)
        self.assertTrue(is_perfect([[1]], [[1]]))

    def test_partial_match(self):
        self.assertEqual(score_prediction([[1, 9], [3, 4]], [[1, 2], [3, 4]]), 0.75)

    def test_shape_mismatch_scores_zero(self):
        self.assertEqual(score_prediction([[1]], [[1, 2]]), 0.0)
        self.assertEqual(score_prediction([[1], [2]], [[1, 2]]), 0.0)

    def test_empty_grids_score_zero_not_nan(self):
        self.assertEqual(score_prediction([], []), 0.0)
        self.assertEqual(score_prediction([], [[1]]), 0.0)

    def test_ragged_and_invalid_grids_score_zero(self):
        self.assertEqual(score_prediction([[1], [2, 3]], [[1], [2, 3]]), 0.0)
        self.assertEqual(score_prediction(None, [[1]]), 0.0)
        self.assertEqual(score_prediction([['a']], [[1]]), 0.0)


class TestScoreAgainstAllPairs(unittest.TestCase):
    def test_average_over_pairs(self):
        pairs = [
            {'input': [[1]], 'output': [[2]]},
            {'input': [[3]], 'output': [[3]]},
        ]
        score = score_against_all_pairs(lambda g: [[2]], pairs)
        self.assertEqual(score, 0.5)

    def test_transform_exception_scores_zero_for_that_pair(self):
        def boom(grid):
            raise RuntimeError('nope')
        pairs = [{'input': [[1]], 'output': [[1]]}]
        self.assertEqual(score_against_all_pairs(boom, pairs), 0.0)

    def test_no_pairs_scores_zero(self):
        self.assertEqual(score_against_all_pairs(lambda g: g, []), 0.0)


if __name__ == '__main__':
    unittest.main()
