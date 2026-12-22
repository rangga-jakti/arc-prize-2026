# ARC Prize 2026 - Rule-Based ARC-AGI Solver

Solving the [ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
competition using a rule-based transformation search engine. The competition closed in
November 2026; this repo is my final solver.

## Approach

ARC-AGI tasks require inferring a transformation rule from 2-5 input/output examples, then
applying it to a test input. My solver:

1. **Generates candidate transforms** from training pairs (geometric, color, object-based)
2. **Scores each transform** against all training pairs (pixel accuracy)
3. **Only predicts** when a transform achieves perfect score (1.0) on training, otherwise
   falls back to the input
4. **Key insight**: 100% precision when score = 1.0, vs ~5% when using partial matches

## Architecture

```
solver/
  search/
    engine.py          main orchestrator, generates and scores all transforms
    scorer.py          pixel accuracy scoring
    chainer.py         2-transform chaining
    beam_search.py     beam search over transform sequences
  rules/
    transformations.py geometric: rotate, flip, scale, tile (50+ transforms)
    object_solver.py   object-based: fill_interior, gravity
    color_solver.py    color: recolor, multi-recolor
    pattern_solver.py  pattern: symmetry completion
    line_solver.py     line: complete diagonal/straight lines
    rectangle_solver.py rectangle: complete corners, draw border
src/
  config.py            paths and solver settings
  utils/data_loader.py loads ARC task JSON files
  visualization/       grid rendering for debugging
tests/                 automated tests on synthetic grids, no data needed
experiments/           manual analysis and evaluation scripts (need data/)
```

## Results

| Dataset | Tasks | Score |
|---------|-------|-------|
| Training (1000 tasks) | 1000 | ~5% |
| Kaggle public and private | 240 | 0.00 across 19 submissions |

**Key finding**: transforms with perfect training score (1.0) are 100% reliable on training
data. The solver only commits to a prediction in that case, which keeps precision high and
recall low, the honest ceiling of a purely rule-based approach.

## Transform Categories

- **Geometric**: rotate 90/180/270, flip horizontal/vertical/diagonal, scale 2x/3x
- **Tiling**: tile NxM, alternating flip patterns
- **Color**: dynamic recolor (learned from training pairs)
- **Object**: fill enclosed interior (learned fill color), gravity down/up/left/right
- **Pattern**: symmetry completion, line completion

## Setup

```powershell
git clone https://github.com/rangga-jakti/arc-prize-2026
cd arc-prize-2026
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the competition data from
[Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/data) into `data/`.

## Usage

```powershell
# Run the automated tests (49 tests, synthetic grids, no data needed)
pip install -r requirements-dev.txt
python -m pytest -q

# Evaluate on the full training set (needs data/, takes minutes)
python -m experiments.evaluate_full

# Generate submission for the test set
python generate_submission_v3.py
```

The optional LLM solver in `solver/rules/llm_solver.py` needs the `groq`
package (`pip install groq`) and an API key from the environment; it is
not part of the rule-based submission path above.

## Lessons Learned

- Rule-based solvers plateau around 5%: ARC tasks are designed to require general intelligence
- High pixel accuracy (0.9+) does not mean the prediction is correct, only 1.0 is reliable
- Dynamic transforms (learned from training pairs) outperform static transforms
- The fill_interior pattern (enclosed region + learned fill color) is one of the most common
  ARC patterns

## Competition

- Platform: [Kaggle ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
- Prize pool: 2,000,000 USD across all tracks

## License

[MIT](LICENSE)
