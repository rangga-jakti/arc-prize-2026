# src/utils/data_loader.py
import json
import os
from src.config import TRAINING_DIR, EVALUATION_DIR, TEST_DIR


def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def _load_split(directory, split, with_solutions):
    challenges = load_json(os.path.join(directory, f'arc-agi_{split}_challenges.json'))
    solutions = {}
    if with_solutions:
        solutions = load_json(os.path.join(directory, f'arc-agi_{split}_solutions.json'))

    tasks = {}
    for task_id, task_data in challenges.items():
        tasks[task_id] = {
            'train': task_data['train'],      # list of {input, output}
            'test': task_data['test'],        # list of {input} only
            'test_solutions': solutions.get(task_id, []),  # list of grids
        }
    return tasks


def load_training_data():
    """
    Load training challenges + solutions, gabungkan jadi satu dict.
    Format output: { task_id: { 'train': [...], 'test': [...],
                                 'test_solutions': [...] } }
    """
    return _load_split(TRAINING_DIR, 'training', with_solutions=True)


def load_evaluation_data():
    return _load_split(EVALUATION_DIR, 'evaluation', with_solutions=True)


def load_test_data():
    """Test data: tidak ada solutions (ini yang dikirim ke Kaggle)."""
    return _load_split(TEST_DIR, 'test', with_solutions=False)


def get_task_summary(tasks):
    """Print ringkasan dataset."""
    print(f"Total tasks       : {len(tasks)}")
    if not tasks:
        return

    train_pairs = [len(t['train']) for t in tasks.values()]
    print(f"Train pairs/task  : min={min(train_pairs)}, max={max(train_pairs)}, "
          f"avg={sum(train_pairs) / len(train_pairs):.1f}")

    all_inputs = [pair['input'] for t in tasks.values() for pair in t['train']
                  if pair.get('input')]
    if not all_inputs:
        return
    heights = [len(g) for g in all_inputs]
    widths = [len(g[0]) if g and g[0] else 0 for g in all_inputs]
    print(f"Grid height       : min={min(heights)}, max={max(heights)}")
    print(f"Grid width        : min={min(widths)},  max={max(widths)}")
