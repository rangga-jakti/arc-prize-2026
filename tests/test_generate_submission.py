import unittest

from generate_submission_v3 import build_submission


class TestBuildSubmission(unittest.TestCase):
    def test_perfect_transform_is_committed(self):
        tasks = {'t1': {'train': [{'input': [[1, 0], [0, 1]],
                                   'output': [[2, 0], [0, 2]]}],
                        'test': [{'input': [[1, 1], [0, 0]]}]}}
        submission, perfect, fallback, errors = build_submission(tasks)
        self.assertEqual((perfect, fallback, errors), (1, 0, 0))
        self.assertEqual(submission['t1'][0]['attempt_1'], [[2, 2], [0, 0]])

    def test_unmatched_task_falls_back_to_input_copy(self):
        test_input = [[1, 2], [3, 4]]
        tasks = {'t1': {'train': [{'input': [[9]], 'output': [[8, 8], [8, 8]]}],
                        'test': [{'input': test_input}]}}
        submission, perfect, fallback, errors = build_submission(tasks)
        self.assertEqual(fallback, 1)
        self.assertEqual(submission['t1'][0]['attempt_1'], test_input)
        # The fallback must be a copy, not the task's own list object.
        self.assertIsNot(submission['t1'][0]['attempt_1'], test_input)
        self.assertIsNot(submission['t1'][0]['attempt_1'],
                         submission['t1'][0]['attempt_2'])


if __name__ == '__main__':
    unittest.main()
