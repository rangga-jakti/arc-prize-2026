"""Generate a Kaggle submission from the ARC test challenges.

Only transforms that score a perfect 1.0 on every training pair are
committed; every other task falls back to copying its test input.
"""
import argparse
import copy
import json
import os

try:
    from tqdm import tqdm
except ImportError:  # tqdm only drives the progress bar
    def tqdm(iterable):
        return iterable

from solver.search.engine import search_single_transforms


def build_submission(tasks):
    submission = {}
    perfect = 0
    fallback = 0
    errors = 0
    for task_id, task in tqdm(tasks.items()):
        test_input = task['test'][0]['input']
        try:
            results = search_single_transforms(task)
        except Exception:
            results = []
            errors += 1
        if results and results[0]['score'] == 1.0 and results[0]['predictions']:
            pred = results[0]['predictions'][0]
            perfect += 1
        else:
            pred = copy.deepcopy(test_input)
            fallback += 1
        submission[task_id] = [{'attempt_1': pred, 'attempt_2': copy.deepcopy(pred)}]
    return submission, perfect, fallback, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='data/test/arc-agi_test_challenges.json')
    parser.add_argument('--output', default='outputs/submissions/submission_v3.json')
    args = parser.parse_args()

    with open(args.input, encoding='utf-8') as f:
        tasks = json.load(f)

    submission, perfect, fallback, errors = build_submission(tasks)

    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(submission, f)

    total = len(tasks)
    print(f'Perfect (score=1.0): {perfect}/{total}')
    print(f'Fallback: {fallback}/{total}')
    if errors:
        print(f'Solver errors (counted as fallback): {errors}/{total}')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
