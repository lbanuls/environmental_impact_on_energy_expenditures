from torch.utils.data import TensorDataset, DataLoader
from torch import Tensor, nn
from torch import functional as F
from torch.optim import Adam

import lightning
from polars import DataFrame
from sklearn.model_selection import train_test_split
from src import preprocess


def setup_dataloader(
    independent_variables: Tensor, dependent_variable: Tensor, is_validation_set: bool = False
) -> DataLoader:
    dataset = TensorDataset(independent_variables.to('cuda'), dependent_variable.to('cuda'))

    if is_validation_set:
        return DataLoader(
            dataset, batch_size=dataset.tensors[0].shape[0], shuffle=False
        )

    return DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)


class SimpleEnergyConsumptionRegressor(nn.Module):
    def __init__(self, num_inputs: int) -> None:
        super().__init__()
        self.regressor_layer = nn.Sequential(nn.Linear(in_features=num_inputs, out_features=1))

    def forward(self, x: Tensor) -> Tensor:
        return self.regressor_layer(x)


class ComplexEnergyConsumptionRegressor(nn.Module):
    def __init__(self, num_inputs: int) -> None:
        super().__init__()
        self.regressor_layer = nn.Sequential(
            nn.Linear(in_features=num_inputs, out_features=num_inputs*2),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=num_inputs*2, out_features=num_inputs*4),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=num_inputs*4, out_features=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.regressor_layer(x)


class SimpleLightningModule(lightning.LightningModule):
    def __init__(self, model: nn.Module, loss_function):
        super().__init__()
        self.model = model
        self.model.to("cuda")
        self.loss_function = loss_function

    def training_step(self, batch, batch_idx):
        X, y = batch
        y_hat = self.model(X)
        loss = self.loss_function(y_hat, y)
        return loss
    
    def validation_step(self, batch, batch_idx) -> Tensor | None:
        X, y = batch
        y_hat = self.model(X)
        loss = self.loss_function(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return Adam(self.model.parameters(), lr=0.001)

    def on_train_epoch_end(self):
        self.model.eval()

    def on_train_epoch_start(self):
        self.model.train()


def train() -> None:

    # Data and dataloader setup
    data: DataFrame = preprocess.get_data()
    processed_data: DataFrame = preprocess.process_data(data)
    train_X, val_X, train_y, val_y = train_test_split(
        processed_data.drop('energy_consumption'),
        processed_data.select('energy_consumption'),
        test_size=0.1,
        random_state=42,
    )
    train_dataloader = setup_dataloader(
        independent_variables=train_X.to_torch().float(), dependent_variable=train_y.to_torch().float()
    )
    val_dataloader = setup_dataloader(
        independent_variables=val_X.to_torch().float(), dependent_variable=val_y.to_torch().float(), is_validation_set=True
    )

    # experiment setup
    loss_function = nn.MSELoss()
    model = ComplexEnergyConsumptionRegressor(len(train_X.columns))
    lightning_model = SimpleLightningModule(
        model, loss_function
    )
    trainer = lightning.Trainer(max_epochs=10, accelerator="gpu", logger=True, val_check_interval=1.0)
    trainer.fit(lightning_model, train_dataloader, val_dataloader)
