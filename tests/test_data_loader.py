import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from src.utils.data_loader import _load_split, get_task_summary


class TestLoadSplit(unittest.TestCase):
    def test_merges_challenges_and_solutions(self):
        with tempfile.TemporaryDirectory() as tmp:
            challenges = {'abc': {'train': [{'input': [[1]], 'output': [[2]]}],
                                  'test': [{'input': [[3]]}]}}
            solutions = {'abc': [[[4]]]}
            with open(os.path.join(tmp, 'arc-agi_training_challenges.json'), 'w') as f:
                json.dump(challenges, f)
            with open(os.path.join(tmp, 'arc-agi_training_solutions.json'), 'w') as f:
                json.dump(solutions, f)
            tasks = _load_split(tmp, 'training', with_solutions=True)
        self.assertEqual(tasks['abc']['test_solutions'], [[[4]]])
        self.assertEqual(tasks['abc']['train'][0]['output'], [[2]])

    def test_missing_solution_defaults_to_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            challenges = {'abc': {'train': [], 'test': [{'input': [[3]]}]}}
            with open(os.path.join(tmp, 'arc-agi_test_challenges.json'), 'w') as f:
                json.dump(challenges, f)
            tasks = _load_split(tmp, 'test', with_solutions=False)
        self.assertEqual(tasks['abc']['test_solutions'], [])


class TestTaskSummary(unittest.TestCase):
    def test_empty_tasks_do_not_crash(self):
        out = io.StringIO()
        with redirect_stdout(out):
            get_task_summary({})
        self.assertIn('Total tasks       : 0', out.getvalue())

    def test_summary_counts(self):
        tasks = {'a': {'train': [{'input': [[1, 2]], 'output': [[3, 4]]}],
                       'test': [{'input': [[5]]}], 'test_solutions': []}}
        out = io.StringIO()
        with redirect_stdout(out):
            get_task_summary(tasks)
        self.assertIn('Total tasks       : 1', out.getvalue())


if __name__ == '__main__':
    unittest.main()
