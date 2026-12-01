"""Train the final MobileNetV2 on GTSRB and evaluate it (Christina).

Run in Colab with a GPU, after mobilenetv2_tune.py:

    python scripts/mobilenetv2_train_eval.py --epochs 30

Reads reports/mobilenetv2/best_params.json unless you pass --lr, --blocks,
--dropout, and --batch-size. Writes metrics, figures, and robustness results
to reports/mobilenetv2/.
Data options are the same as mobilenetv2_tune.py.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mobilenetv2.data import load_dataset  # noqa: E402
from mobilenetv2.gtsrb import KAGGLE_ID  # noqa: E402
from mobilenetv2.pipeline import final_run  # noqa: E402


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
    ap.add_argument(
        "--ckpt", default=str(ROOT / "checkpoints" / "mobilenetv2_best.keras")
    )
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="images per split, for quick checks",
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-pretrained",
        action="store_true",
        help="random weights (offline test)",
    )
    args = ap.parse_args()

    best_path = Path(args.out_dir) / "best_params.json"
    params = json.load(open(best_path)) if best_path.exists() else {}
    for key, val in (
        ("lr", args.lr),
        ("trainable_blocks", args.blocks),
        ("dropout", args.dropout),
        ("batch_size", args.batch_size),
    ):
        if val is not None:
            params[key] = val
    missing = {"lr", "trainable_blocks", "dropout", "batch_size"} - set(params)
    if missing:
        sys.exit(
            f"missing {sorted(missing)}: run mobilenetv2_tune.py "
            "or pass them as flags"
        )

    data_dir = args.data_dir
    if data_dir is None:
        import kagglehub

        data_dir = kagglehub.dataset_download(KAGGLE_ID)
    size = (args.img_size, args.img_size)
    data = load_dataset(data_dir, args.splits_dir, size, args.limit)

    _, _, metrics, robust = final_run(
        data,
        args.out_dir,
        params,
        args.epochs,
        args.patience,
        args.warmup_epochs,
        args.seed,
        pretrained=not args.no_pretrained,
        ckpt_path=args.ckpt,
    )
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in (
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                )
            },
            indent=2,
        )
    )
    print(robust.to_string(index=False))


if __name__ == "__main__":
    main()
