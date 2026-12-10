# Tomato Leaf Adversarial Attack & Poisoning Benchmark

Evaluate how **FGSM**, **PGD**, and **label-flipping data poisoning** affect a tomato leaf disease classifier. `app.py` runs evasion attacks against `models/original_model.pth`, compares `models/poisoned_model.pth` against the original model's clean prediction, prints a summary table, and saves both adversarial images and CSV metrics.

## Project Structure

```text
.
├── app.py
├── models/
│   ├── original_model.pth
│   └── poisoned_model.pth
└── assets/
    ├── attack_comparison.csv
    └── ...                  # Input leaf images & generated FGSM/PGD outputs
```

## Attacks Covered

| Method | Type | Target | What It Tests |
| :--- | :--- | :--- | :--- |
| **FGSM** (`fgsm_attack`) | Evasion | `models/original_model.pth` | Single-step gradient perturbation |
| **PGD** (`pgd_attack`) | Evasion | `models/original_model.pth` | Multi-step iterative perturbation |
| **Label flipping** | Poisoning | `models/poisoned_model.pth` | Prediction shift vs. original clean output |

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install torch torchvision pillow
   ```

   Install any extra packages imported in `app.py` (for example `numpy` or `pandas`) if needed.

3. Place `original_model.pth` and `poisoned_model.pth` inside `models/`, and verify the input image path configured in `app.py`.

## Usage

```bash
python app.py
```

## Outputs

- **Console table** comparing clean, FGSM, PGD, and poisoned predictions
- **`assets/attack_comparison.csv`** logging the comparison results
- **Generated images** in `assets/` showing the FGSM and PGD perturbed leaves

## Notes

- **Baseline choice**: Poisoning is compared directly against `original_model.pth` on the clean image rather than a separate clean-retrained or adversarially trained baseline.
- **Perturbation budget**: Check `epsilon`, step size, and iteration count in `app.py` before comparing runs—small changes can swing accuracy sharply.
- **Educational use**: Intended for robustness testing and coursework, not bypassing production systems.
