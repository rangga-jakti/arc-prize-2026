"""Manual check: solve one training task, then evaluate 100 tasks.

Needs the competition data under data/ (see README). This is a manual
script, not part of the automated test suite in tests/.
"""
from src.utils.data_loader import load_training_data
from solver.search.engine import solve_task, evaluate_solver


def main(task_id='00576224'):
    tasks = load_training_data()
    if task_id not in tasks:
        raise SystemExit(f'task {task_id} not found in training data')
    task = tasks[task_id]

    print(f"Solving task: {task_id}")
    results = solve_task(task, top_k=3)
    print(f"\nTop {len(results)} kandidat transformasi:")
    for i, r in enumerate(results):
        print(f"  #{i + 1}  [{r['score'] * 100:.1f}%]  {r['transform']}")

    best = results[0]
    print(f"\nBest transform : {best['transform']}")
    print(f"Score          : {best['score'] * 100:.1f}%")
    print("\nPredicted output:")
    for row in best['predictions'][0]:
        print(' ', row)
    print("\nActual solution:")
    for row in task['test_solutions'][0]:
        print(' ', row)
    match = best['predictions'][0] == task['test_solutions'][0]
    print(f"\nPerfect match? {'YA' if match else 'Belum'}")

    print("\n" + "=" * 45)
    print("Evaluasi 100 tasks pertama...")
    evaluate_solver(tasks, max_tasks=100)


if __name__ == '__main__':
    main()
