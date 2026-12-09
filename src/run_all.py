"""Run the full training pipeline: download -> EDA -> train -> unsupervised -> evaluate."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.download_data import download_dataset  # noqa: E402
from src.eda import run_eda  # noqa: E402
from src.evaluate import evaluate_all  # noqa: E402
from src.train import train_all  # noqa: E402
from src.unsupervised import run_unsupervised  # noqa: E402


def main() -> None:
    print("1) Download dataset")
    download_dataset()
    print("\n2) EDA")
    run_eda()
    print("\n3) Train models")
    train_all()
    print("\n4) Unsupervised support")
    run_unsupervised()
    print("\n5) Evaluate on test set")
    evaluate_all()
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
