"""
Train and score the DeepAR forecasting models from the command line.
Run every command from the root of the repository.

Train a model:
    python main.py train <name> <full|sample> [options]
    python main.py train l2_h32_s7_e20 full --weather observed --rnn-layers 2 --seed 7 --max-epochs 20

"full" trains on all 9,147 series. "sample" trains on 10% of them, which is
a quick way to test the setup. However, a sample forecast cannot be scored.

The forecast is saved to outputs/forecasts_deepar_<weather>_<name>_<window>.parquet.
If that file already exists, training is skipped.

Name pattern: l = RNN layers, h = hidden size, s = seed, e = max epochs.
The name is only a label, so the matching options still need to be set.

Score the models:
    python main.py score run     (score any new forecasts, then show the table)
    python main.py score view    (show the saved scores)
    python main.py score view --sort-by f1 --descending --view-amount 5

See every option and its choices:
    python main.py train --help
    python main.py score --help
"""

import argparse
from pathlib import Path

WINDOW = "CV3"
WEATHER = "no_weather"
SEED = 15

MAX_EPOCHS = 50
BATCHES_PER_EPOCH = 500
BATCH_SIZE = 512
NUM_WORKERS = 6

HIDDEN_SIZE = 32
RNN_LAYERS = 3
DROPOUT = 0.1
LEARNING_RATE = 1e-3

def train(args):
    from train import run

    """Train one model and save its 28-day forecast, unless that forecast already exists."""
    path = Path(f"outputs/forecasts_deepar_{args.weather}_{args.name}_{args.window}.parquet")
    if path.exists():
        print(f"Forecasts already exist for {args.name} {args.window} {args.weather}.")
        return

    if args.sample == "full":
        SAMPLE = None
    else:
        SAMPLE = 0.1

    WINDOW = args.window
    WEATHER = [args.weather]
    if WEATHER[0] == "observed":
        needed_dataset = "climatology"
    else:
        needed_dataset = "horizon"
    SEED = args.seed
    TAG = args.name

    MAX_EPOCHS = args.max_epochs
    BATCHES_PER_EPOCH = args.batches_per_epoch
    BATCH_SIZE = args.batch_size
    NUM_WORKERS = args.num_workers

    HIDDEN_SIZE = args.hidden_size
    RNN_LAYERS = args.rnn_layers
    DROPOUT = args.dropout
    LEARNING_RATE = args.learning_rate

    print(f"WINDOW: {WINDOW}, WEATHER: {WEATHER}, SEED: {SEED}, TAG: {TAG}")
    print(f"MAX_EPOCHS: {MAX_EPOCHS}, BATCHES_PER_EPOCH: {BATCHES_PER_EPOCH}, BATCH_SIZE: {BATCH_SIZE}, NUM_WORKERS: {NUM_WORKERS}")
    print(f"HIDDEN_SIZE: {HIDDEN_SIZE}, RNN_LAYERS: {RNN_LAYERS}, DROPOUT: {DROPOUT}, LEARNING_RATE: {LEARNING_RATE}")

    run(WINDOW, WEATHER, needed_dataset, SEED, TAG, SAMPLE, BATCHES_PER_EPOCH, BATCH_SIZE, NUM_WORKERS,
        LEARNING_RATE, HIDDEN_SIZE, RNN_LAYERS, DROPOUT, MAX_EPOCHS)

def score(args):
    from metrics import score_all, view_scores

    """Score new forecasts ("run") or show the saved scores ("view")."""
    if args.function == "run":
        score_all(args.view_amount, args.sort_by, args.ascending)
    elif args.function == "view":
        view_scores(args.view_amount, args.sort_by, args.ascending)

def main():
    """Read the command line arguments and call train() or score()."""
    parser = argparse.ArgumentParser(description="Train and score the DeepAR models")
    sub_parsers = parser.add_subparsers(dest="command", required=True)

    param_parser = sub_parsers.add_parser("train", help="train a model and save its forecast",
                                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    param_parser.add_argument("name", help="label for this run, e.g. l2_h32_s42_e20")
    param_parser.add_argument("sample", choices=["full", "sample"],
                              help="full = all 9,147 series, sample = 10%% of them for a quick test")
    param_parser.add_argument("--window", choices=["CV1", "CV2", "CV3"], default=WINDOW,
                              help="28 days to forecast: CV1 starts 2016-02-01, CV2 2016-02-29, CV3 2016-03-28")
    param_parser.add_argument("--weather", choices=["weather", "fc7", "no_weather", "observed"], default=WEATHER,
                              help="weather inputs: observed = daily weather, fc7 = 7-day forecast, weather = both")
    param_parser.add_argument("--seed", type=int, default=SEED,
                              help="random seed, so a run can be repeated")
    param_parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                              help="most epochs to train, early stopping may end sooner")
    param_parser.add_argument("--batches-per-epoch", type=int, default=BATCHES_PER_EPOCH,
                              help="training batches in each epoch")
    param_parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                              help="training windows per batch, lower it if memory runs out")
    param_parser.add_argument("--num-workers", type=int, default=NUM_WORKERS,
                              help="CPU processes that load data, 0 uses the main process")
    param_parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE,
                              help="units in each LSTM layer")
    param_parser.add_argument("--rnn-layers", type=int, default=RNN_LAYERS,
                              help="number of LSTM layers")
    param_parser.add_argument("--dropout", type=float, default=DROPOUT,
                              help="share of values dropped between LSTM layers, from 0 to 1")
    param_parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE,
                              help="step size for the Adam optimizer")
    param_parser.set_defaults(func=train)


    score_parser = sub_parsers.add_parser("score", help="score forecasts or view saved scores")
    score_parser.add_argument("function", choices=["run", "view"],
                              help="run = score new forecasts then show the table, view = show saved scores")
    score_parser.add_argument("--view-amount", type=int, default=1000,
                              help="number of rows to show (default: %(default)s)")
    score_parser.add_argument("--sort-by", choices=["wrmsse", "rmse", "mae", "units_over", "units_under",
                                                    "units_misforecast", "dollar_impact", "accuracy", "precision",
                                                    "recall", "f1"], default="wrmsse",
                              help="score to sort by (default: %(default)s)")
    score_parser.add_argument("--descending", action="store_false", default=True, dest="ascending",
                              help="show the highest values first, best for accuracy, precision, recall and f1")
    score_parser.set_defaults(func=score)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()