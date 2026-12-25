import sys

import lightning.pytorch as pl
import pandas as pd
import torch
from lightning.pytorch.loggers import CSVLogger

torch.set_float32_matmul_precision("high")

from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import NegativeBinomialDistributionLoss, DeepAR

from baseline import WINDOWS, save_forecast, to_long
from dataset import HORIZON, load_data, load_horizon_weather, make_datasets, prepare, sample_ids, window_data

WINDOW = "CV3"
WEATHER = sys.argv[1:] or ["no_weather"]
SAMPLE = None
SEED = 15

TAG = "l3_seed15"

MAX_EPOCHS = 50
BATCHES_PER_EPOCH = 500
BATCH_SIZE = 512
NUM_WORKERS = 6

HIDDEN_SIZE = 32
RNN_LAYERS = 3
DROPOUT = 0.1
LEARNING_RATE = 1e-3


def build_model(training, hidden_size=HIDDEN_SIZE, rnn_layers=RNN_LAYERS, dropout=DROPOUT, learning_rate=LEARNING_RATE):
    return DeepAR.from_dataset(
        training,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        rnn_layers=rnn_layers,
        dropout=dropout,
        loss=NegativeBinomialDistributionLoss()
    )

def train(model, training, validation, run_name, max_epochs=MAX_EPOCHS, batches_per_epoch=BATCHES_PER_EPOCH,
          batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    train_dataloader = training.to_dataloader(
        train = True,
        batch_size = batch_size,
        num_workers = num_workers,
        persistent_workers = num_workers > 0
    )
    validation_dataloader = validation.to_dataloader(
        train = False,
        batch_size = batch_size * 4,
        num_workers = 0
    )
    checkpoint = ModelCheckpoint(
        dirpath="checkpoints",
        filename=run_name,
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )
    logger = CSVLogger("lightning_logs", name = run_name)
    logger.log_hyperparams({
        "learning_rate": LEARNING_RATE, "hidden_size": HIDDEN_SIZE, "rnn_layers": RNN_LAYERS, "dropout": DROPOUT,
        "max_epochs": max_epochs, "batches_per_epoch": batches_per_epoch, "batch_size": batch_size, "num_workers": num_workers
    })
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",  # GPU on the PC, CPU on the Mac
        gradient_clip_val=0.1,
        limit_train_batches=batches_per_epoch,
        callbacks=[EarlyStopping(monitor="val_loss", patience=3), checkpoint],
        enable_model_summary=False,
        logger=logger
    )
    trainer.fit(model, train_dataloader, validation_dataloader)
    return DeepAR.load_from_checkpoint(checkpoint.best_model_path)

def forecast_wide(model, forecast, origin):
    pred = model.predict(
        forecast.to_dataloader(train=False, batch_size=1024, num_workers=0),
        mode="prediction", return_index=True,
        trainer_kwargs=dict(logger=False),
    )
    return pd.DataFrame(
        pred.output.cpu().numpy(), index=pred.index["id"].astype(str),
        columns=range(origin, origin + HORIZON)
    )

if __name__ == "__main__":
    origin = WINDOWS[WINDOW]
    df = load_data()
    if SAMPLE:
        df = df[df["id"].isin(sample_ids(df, SAMPLE))]
    data = prepare(window_data(df, load_horizon_weather(), origin))

    for weather_status in WEATHER:
        pl.seed_everything(SEED)
        run_name = f"deepar_{weather_status}{'_' + TAG if TAG else ''}_{WINDOW}"
        training, validation, forecast = make_datasets(data, origin, weather_status)
        model = build_model(training)
        model = train(model, training, validation, run_name=run_name)
        fc = forecast_wide(model, forecast, origin)
        save_forecast([to_long(fc, run_name, WINDOW)], path=f"outputs/forecasts_{run_name}.parquet")
