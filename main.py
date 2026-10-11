"""
main.py
-------
Command-line interface for the DeepfakeLens training pipeline.

    python main.py train                    # train on data/real + data/fake
    python main.py train --max-per-class 20000 --dataset-name CIFAKE
    python main.py evaluate                 # re-evaluate the saved model on its test split
    python main.py predict photo.jpg ...    # score images from the command line
    python main.py demo-data                # synthetic smoke-test dataset in data/demo/
    python main.py train --demo             # smoke-test the pipeline on data/demo/

After training:  python app.py  →  http://127.0.0.1:5000
"""

import argparse
import json
import logging
import sys
from dataclasses import fields
from pathlib import Path

from src.config import DEFAULT_MODEL_PATH, DEMO_DIR, FAKE_DIR, REAL_DIR

DEMO_DATASET_NAME = "synthetic-demo"


def cmd_train(args):
    from src.train import TrainConfig, run_training

    overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig)
                 if getattr(args, f.name, None) is not None}
    config = TrainConfig(**overrides)

    if args.demo:
        from src.dataset import generate_demo_dataset
        real_dir, fake_dir = DEMO_DIR / "real", DEMO_DIR / "fake"
        generate_demo_dataset(real_dir, fake_dir, n_per_class=300)
        dataset_name = DEMO_DATASET_NAME
        logging.warning("Training on the SYNTHETIC demo dataset. The resulting model only "
                        "demonstrates the pipeline and is useless on real images.")
    else:
        real_dir, fake_dir = Path(args.real_dir), Path(args.fake_dir)
        dataset_name = args.dataset_name

    metrics, _ = run_training(config, real_dir, fake_dir, Path(args.model_path), dataset_name,
                              make_plots=not args.no_plots)
    print(f"\nTest accuracy {metrics['accuracy']:.2%} | ROC-AUC {metrics['roc_auc'] or float('nan'):.4f}")
    print("Next: python app.py  →  http://127.0.0.1:5000")


def cmd_evaluate(args):
    from torch.utils.data import DataLoader

    from src.dataset import ImageDataset, scan_dataset, stratified_split
    from src.evaluate import evaluate_model, format_report
    from src.predict import Predictor

    predictor = Predictor(Path(args.model_path))
    meta = predictor.meta
    split_meta = (meta.get("dataset") or {})
    train_cfg = (meta.get("training") or {}).get("config") or {}
    if not train_cfg:
        sys.exit("This checkpoint has no recorded split; cannot reproduce its test set.")

    real_dir, fake_dir = Path(args.real_dir), Path(args.fake_dir)
    if split_meta.get("name") == DEMO_DATASET_NAME:
        real_dir, fake_dir = DEMO_DIR / "real", DEMO_DIR / "fake"
    _, _, test = stratified_split(scan_dataset(real_dir, fake_dir), train_cfg["val_frac"],
                                  train_cfg["test_frac"], train_cfg["seed"], train_cfg["max_per_class"])
    loader = DataLoader(ImageDataset(test, predictor.transform), batch_size=64)
    print(format_report(evaluate_model(predictor.model, loader, predictor.device, predictor.threshold)))


def cmd_predict(args):
    from src.predict import Predictor

    predictor = Predictor(Path(args.model_path))
    if predictor.info["is_demo_model"]:
        print("WARNING: this model was trained on the synthetic demo dataset; results are meaningless.",
              file=sys.stderr)
    failures = 0
    for path in args.images:
        try:
            result = predictor.predict(path)
        except Exception as exc:  # report and continue with the remaining files
            failures += 1
            print(f"{path}: ERROR {exc}", file=sys.stderr)
            continue
        if args.json:
            print(json.dumps({"file": path, **result}))
        else:
            print(f"{path}: {result['label']:<13} score {result['probability_ai']:.3f}  "
                  f"(risk {result['risk_level']})")
    sys.exit(1 if failures else 0)


def cmd_demo_data(args):
    from src.dataset import generate_demo_dataset
    generate_demo_dataset(DEMO_DIR / "real", DEMO_DIR / "fake", n_per_class=args.n_per_class)
    print(f"Demo dataset ready in {DEMO_DIR}. Smoke-test with: python main.py train --demo")


def build_parser():
    parser = argparse.ArgumentParser(description="DeepfakeLens — AI-generated image detector")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    data_args = argparse.ArgumentParser(add_help=False)
    data_args.add_argument("--real-dir", default=str(REAL_DIR))
    data_args.add_argument("--fake-dir", default=str(FAKE_DIR))

    t = sub.add_parser("train", parents=[data_args], help="train and evaluate a model")
    t.add_argument("--dataset-name", default="custom",
                   help="provenance label stored in the model card, e.g. CIFAKE")
    t.add_argument("--demo", action="store_true", help="train on the synthetic demo dataset")
    t.add_argument("--input-size", type=int, help="network input resolution (default 128)")
    t.add_argument("--source-size", type=int, help="native dataset resolution (default 32 = CIFAKE)")
    t.add_argument("--trainable-blocks", type=int, help="feature blocks to fine-tune (default 2)")
    t.add_argument("--warmup-epochs", type=int)
    t.add_argument("--finetune-epochs", type=int)
    t.add_argument("--warmup-lr", type=float)
    t.add_argument("--finetune-lr", type=float)
    t.add_argument("--patience", type=int)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--extract-batch-size", type=int)
    t.add_argument("--max-per-class", type=int, help="subsample each class (limits memory/time)")
    t.add_argument("--seed", type=int)
    t.add_argument("--num-workers", type=int, help="DataLoader worker processes (default 0)")
    t.add_argument("--threads", type=int, help="PyTorch CPU threads")
    t.add_argument("--no-plots", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", parents=[data_args], help="re-evaluate the saved model on its test split")
    e.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="score one or more image files")
    p.add_argument("images", nargs="+")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.set_defaults(func=cmd_predict)

    d = sub.add_parser("demo-data", help="generate the synthetic smoke-test dataset")
    d.add_argument("--n-per-class", type=int, default=300)
    d.set_defaults(func=cmd_demo_data)
    return parser


def main(argv=None):
    # Windows consoles/pipes default to cp1252, which cannot encode the report's box characters.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args.func(args)


if __name__ == "__main__":
    main()
