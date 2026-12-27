import argparse
from pathlib import Path

from metrics import score_all, view_scores
from train import run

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

    if args.function == "run":
        score_all(args.view_amount, args.sort_by, args.ascending)
    elif args.function == "view":
        view_scores(args.view_amount, args.sort_by, args.ascending)

def main():
    parser = argparse.ArgumentParser(description="Train the model")
    sub_parsers = parser.add_subparsers(dest="command", required=True)

    param_parser = sub_parsers.add_parser("train", help="train the model")
    param_parser.add_argument("name")
    param_parser.add_argument("sample", choices=["full", "sample"])
    param_parser.add_argument("--window", choices=["CV1", "CV2", "CV3"], default=WINDOW)
    param_parser.add_argument("--weather", choices=["weather", "fc7", "no_weather", "observed"], default=WEATHER)
    param_parser.add_argument("--seed", type=int, default=SEED)
    param_parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    param_parser.add_argument("--batches-per-epoch", type=int, default=BATCHES_PER_EPOCH)
    param_parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    param_parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    param_parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    param_parser.add_argument("--rnn-layers", type=int, default=RNN_LAYERS)
    param_parser.add_argument("--dropout", type=float, default=DROPOUT)
    param_parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    param_parser.set_defaults(func=train)

    score_parser = sub_parsers.add_parser("score", help="score the model")
    score_parser.add_argument("function", choices=["run", "view"])
    score_parser.add_argument("--view-amount", type=int, default=1000)
    score_parser.add_argument("--sort-by", choices=["wrmsse", "rmse", "mae", "units_over", "units_under",
                                                    "units_misforecast", "dollar_impact", "accuracy", "precision",
                                                    "recall", "f1"], default="wrmsse")
    score_parser.add_argument("--descending", action="store_false", default=True, dest="ascending")
    score_parser.set_defaults(func=score)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()