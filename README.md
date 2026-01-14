<div align="center">
  <h1>Environmental Impact on Energy Expenditures</h1>
  <img src="assets/OIP.jpg" style='border-radius: 100%; size: 30px;'>
  <p>
    A machine learning project to predict energy expenditures based on environmental factors using PyTorch Lightning
    <br />
    <a href="#about-the-project"><strong>Explore the docs »</strong></a>
    <br />
    <br />

  </p>
</div>

## About The Project

This project analyzes the relationship between environmental factors and energy expenditures using global climate and energy data from 2020-2024. We employ machine learning regression models to predict energy consumption based on environmental indicators such as temperature, emissions, and other climate metrics.

The primary purpose was a workout in utilizing Torch and Lightning to develop a predictive model.

The models are trained using PyTorch Lightning, a lightweight PyTorch wrapper that streamlines the training pipeline and enables efficient experimentation with multiple model architectures.

### Key Features

* **Global Climate Data**: Uses real-world climate and energy data spanning 2020-2024
* **Multiple Model Architectures**: Implements both simple linear regressors and complex deep neural networks
* **PyTorch Lightning**: Modern training framework for efficient model experimentation
* **Data Preprocessing**: Sophisticated feature engineering including temporal interpolation and missing value imputation
* **Jupyter Notebooks**: Interactive exploratory data analysis for understanding the data
* **Versioned Experiments**: Automatic logging and tracking of 50+ model training runs

### Built With

* [PyTorch](https://pytorch.org/) - Deep learning framework
* [PyTorch Lightning](https://lightning.ai/) - Neural network training framework
* [Polars](https://pola-rs.github.io/) - Fast DataFrame library
* [Scikit-Learn](https://scikit-learn.org/) - Machine learning utilities
* [Jupyter](https://jupyter.org/) - Interactive notebooks
* [Plotly](https://plotly.com/) - Data visualization

## Getting Started

### Prerequisites

* Python 3.13 or higher
* CUDA-capable GPU (recommended for training efficiency)
* pip or [uv](https://github.com/astral-sh/uv) package manager

### Installation

1. Clone the repository:
   ```sh
   git clone https://github.com/your_username/environmental_impact_on_energy_expenditures.git
   cd environmental_impact_on_energy_expenditures
   ```

2. Install dependencies using uv (or pip):
   ```sh
   uv sync
   ```
   
   Or with pip:
   ```sh
   pip install -e .
   ```

3. Download the dataset from Kaggle (optional - data file should be placed in `data/`):
   ```sh
   #!/bin/bash
    kaggle datasets download --unzip -p ./data emirhanakku/climate-and-energy-consumption-dataset-20202024
   ```

4. Set up environment variables (if needed):
   ```sh
   cp .env.example .env
   # Edit .env with your configuration
   ```

## Usage

### Exploratory Data Analysis

Open the Jupyter notebook to explore the data:
```sh
jupyter notebook eda.ipynb
```

The notebook includes:
- Data loading and overview
- Exploratory statistical analysis
- Feature distributions and relationships
- Visualization of environmental factors

### Training Models

Run the training script to train regression models:

```sh
python main.py
```

This will:
- Load and preprocess the climate and energy data
- Create training/validation splits
- Train both simple and complex neural network models
- Log metrics and checkpoints to `lightning_logs/`

### Sample Code

```python
from src.preprocess import get_data
from train import SimpleEnergyConsumptionRegressor, ComplexEnergyConsumptionRegressor

# Load and preprocess data
data = get_data()

# Initialize a simple linear regressor
simple_model = SimpleEnergyConsumptionRegressor(num_inputs=10)

# Or use a more complex deep neural network
complex_model = ComplexEnergyConsumptionRegressor(num_inputs=10)
```

For more examples, refer to the [eda.ipynb](eda.ipynb) notebook.

## Roadmap

- [x] Data preprocessing pipeline
- [x] Multiple model architectures

## Contact

Luis Banuls -  [Github][github profile] 

Project Link: [https://github.com/your_username/environmental_impact_on_energy_expenditures](https://github.com/lbanuls/environmental_impact_on_energy_expenditures)



[github profile]: https://github.com/lbanuls