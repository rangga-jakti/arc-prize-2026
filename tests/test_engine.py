import unittest

from solver.search.engine import evaluate_solver, search_single_transforms, solve_task


def make_task(pairs, test_input):
    return {
        'train': [{'input': i, 'output': o} for i, o in pairs],
        'test': [{'input': test_input}],
    }


class TestSolveTask(unittest.TestCase):
    def test_finds_perfect_rotation(self):
        task = make_task(
            [([[1, 2], [3, 4]], [[3, 1], [4, 2]]),
             ([[5, 6], [7, 8]], [[7, 5], [8, 6]])],
            [[1, 0], [0, 2]],
        )
        best = solve_task(task, top_k=1)[0]
        self.assertEqual(best['score'], 1.0)
        self.assertEqual(best['predictions'][0], [[0, 1], [2, 0]])

    def test_finds_perfect_recolor(self):
        task = make_task(
            [([[1, 0], [0, 1]], [[2, 0], [0, 2]])],
            [[1, 1], [0, 0]],
        )
        best = solve_task(task, top_k=1)[0]
        self.assertEqual(best['score'], 1.0)
        self.assertEqual(best['predictions'][0], [[2, 2], [0, 0]])

    def test_finds_rotate_plus_recolor(self):
        task = make_task(
            [([[1, 2], [3, 4]], [[3, 5], [4, 2]]),
             ([[1, 0], [0, 2]], [[0, 5], [2, 0]])],
            [[1, 2], [3, 4]],
        )
        best = solve_task(task, top_k=1)[0]
        self.assertEqual(best['score'], 1.0)
        self.assertEqual(best['predictions'][0], [[3, 5], [4, 2]])

    def test_top_k_must_be_positive(self):
        task = make_task([([[1]], [[1]])], [[1]])
        with self.assertRaises(ValueError):
            solve_task(task, top_k=0)

    def test_results_sorted_by_score_descending(self):
        task = make_task([([[1, 2], [3, 4]], [[3, 1], [4, 2]])], [[1, 0], [0, 2]])
        results = search_single_transforms(task)
        scores = [r['score'] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestEvaluateSolver(unittest.TestCase):
    def test_empty_task_set_does_not_divide_by_zero(self):
        result = evaluate_solver({}, max_tasks=10)
        self.assertEqual(result, {'perfect': 0, 'partial': 0, 'failed': 0, 'total': 0})

    def test_negative_max_tasks_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_solver({}, max_tasks=-1)

    def test_counts_perfect_prediction(self):
        task = make_task([([[1, 0], [0, 1]], [[2, 0], [0, 2]])], [[1, 1], [0, 0]])
        task['test_solutions'] = [[[2, 2], [0, 0]]]
        result = evaluate_solver({'t1': task}, max_tasks=1)
        self.assertEqual(result['perfect'], 1)
        self.assertEqual(result['total'], 1)


if __name__ == '__main__':
    unittest.main()
