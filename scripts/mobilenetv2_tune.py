"""Hyperparameter search for MobileNetV2 on GTSRB (Christina).

Run in Colab with a GPU. With no --data-dir the script downloads GTSRB from
Kaggle with kagglehub, the same way the preprocessing notebook does:

python scripts/mobilenetv2_tune.py --epochs 5

Writes tuning_results.csv, tuning_trials.png, and best_params.json to
reports/mobilenetv2/. Pass --splits-dir with the folder that holds
train_split.csv, val_split.csv, and test_split.csv to use the saved splits.
Without it the split is rebuilt from Train.csv with the same method and seed.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mobilenetv2.data import load_dataset  # noqa: E402
from mobilenetv2.gtsrb import KAGGLE_ID  # noqa: E402
from mobilenetv2.pipeline import tune  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default=None,
        help="folder with Train.csv, Test.csv, Train/, Test/",
    )
    ap.add_argument(
        "--splits-dir", default=None, help="folder with the saved split CSVs"
    )
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "mobilenetv2"))
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="images per split, for quick checks",
    )
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 1e-4])
    ap.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        default=[0, 7, -1],
        help="trainable backbone blocks: 0 head only, n last n of 16, -1 all",
    )
    ap.add_argument("--dropouts", type=float, nargs="+", default=[0.2, 0.5])
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-pretrained",
        action="store_true",
        help="random weights (offline test)",
    )
    args = ap.parse_args()

    data_dir = args.data_dir
    if data_dir is None:
        import kagglehub

        data_dir = kagglehub.dataset_download(KAGGLE_ID)
    size = (args.img_size, args.img_size)
    data = load_dataset(data_dir, args.splits_dir, size, args.limit)
    print({k: v.shape for k, v in data.items() if k.startswith("x_")})

    results, best = tune(
        data,
        args.out_dir,
        args.lrs,
        args.blocks,
        args.dropouts,
        args.batch_size,
        args.epochs,
        args.warmup_epochs,
        args.max_trials,
        args.seed,
        pretrained=not args.no_pretrained,
    )
    print(results.to_string(index=False))
    print("best:", best)


if __name__ == "__main__":
    main()
