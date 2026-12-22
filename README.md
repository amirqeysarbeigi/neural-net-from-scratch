# Housing regression with a NumPy neural network

Can a small multilayer perceptron improve on ridge regression for California housing values? On a fixed random holdout, the network obtained **0.705 RMSE** versus **0.731** for ridge.

Based on a coursework exercise.

**My contribution.** I implemented dense layers, activation functions, MSE derivatives, backpropagation with L2 regularization and momentum updates. I compared five network configurations. The portfolio revision supplies a separate trainer, numerical gradient tests and a corrected evaluation procedure.

## Data and method

The [California Housing data](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) contain 20,640 census block groups with eight predictors. Predict the median house value in units of $100,000. Split 15,640 rows for training and 2,500 each for validation and testing with seed 42. Fit feature scaling on training data only.

Train each configuration for ten epochs with minibatches of 100 and momentum 0.9. Select the configuration and checkpoint by minimum validation RMSE. Compute prediction errors on the entire split, separate from the regularized training objective. The final incomplete batch participates in training.

| Selected model | Validation RMSE | Test RMSE |
|---|---:|---:|
| One hidden layer, 64 ReLU units, L2 0.01, learning rate 0.001, epoch 10 | 0.7029 | 0.7047 |
| Ridge with alpha 1 | — | 0.7306 |

The 10th, 50th and 90th percentiles of actual minus predicted values were −0.685, −0.133 and 0.858. The negative median indicates that at least half of the predictions exceeded the observed target.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python train.py --csv data/california_housing.csv
# Or fetch through scikit-learn on first use
python train.py
```

The local run used a CSV with the eight column names in `train.py` and target MedHouseVal. No CSV is distributed. The alternative loader may supply a different row order.

## Limits

The original solver mixed a regularization penalty into the error and could restore an empty checkpoint. Its historical values and illustrative residual plot are omitted. The new random split can put nearby regions on both sides of the split. A spatial holdout would test transfer to new areas.
