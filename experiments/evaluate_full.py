"""Evaluate the solver on the full training set.

Needs the competition data under data/ (see README). Manual script,
not part of the automated test suite in tests/.
"""
import time

from src.utils.data_loader import load_training_data
from solver.search.engine import evaluate_solver


def main(max_tasks=1000):
    tasks = load_training_data()
    count = min(max_tasks, len(tasks))
    print(f"Evaluasi {count} tasks...")
    print("(Ini butuh beberapa menit, sabar ya)\n")

    start = time.time()
    evaluate_solver(tasks, max_tasks=max_tasks)
    elapsed = time.time() - start

    print(f"\nWaktu: {elapsed:.1f} detik")
    if elapsed > 0:
        print(f"Speed: {count / elapsed:.1f} tasks/detik")


if __name__ == '__main__':
    main()
