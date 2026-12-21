import lightning.pytorch as pl
import pandas as pd

from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import NegativeBinomialDistributionLoss, DeepAR

from dataset import HORIZON, load_data, load_horizon_weather, make_datasets, prepare, sample_ids, window_data


def build_model(training, hidden_size=32, rnn_layers=2, dropout=0.1, learning_rate=1e-3):
    return DeepAR.from_dataset(
        training,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        rnn_layers=rnn_layers,
        dropout=dropout,
        loss=NegativeBinomialDistributionLoss()
    )

def train(model, training, validation, max_epochs=10, batches_per_epoch=200, batch_size=256, num_workers=4):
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
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",  # GPU on the PC, CPU on the Mac
        gradient_clip_val=0.1,
        limit_train_batches=batches_per_epoch,
        callbacks=[EarlyStopping(monitor="val_loss", patience=3)],
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloader, validation_dataloader)
    return trainer

def forecast_wide(model, forecast, origin):
    pred = model.predict(
        forecast.to_dataloader(train=False, batch_size=1024, num_workers=0),
        mode="prediction", return_index=True
    )
    return pd.DataFrame(
        pred.output.cpu().numpy(), index=pred.index["id"].astype(str),
        columns=range(origin, origin + HORIZON)
    )

if __name__ == "__main__":
    pl.seed_everything(42)
    origin = 1886  # CV3
    df = load_data()
    sample = sample_ids(df)
    data = prepare(window_data(df[df["id"].isin(sample)], load_horizon_weather(), origin))
    training, validation, forecast = make_datasets(data, origin, use_weather=True)

    model = build_model(training)
    train(model, training, validation, max_epochs=2, batches_per_epoch=50)  # smoke test
    fc = forecast_wide(model, forecast, origin)
    print(fc.shape)
    print(fc.iloc[:3, :7].round(2))


