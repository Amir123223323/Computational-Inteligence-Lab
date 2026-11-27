import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_secondary(path, scaler_X, scaler_y):
    df = pd.read_csv(path)
    X = scaler_X.transform(df.iloc[:, 2:].values.astype('float32'))
    y = scaler_y.transform(df.iloc[:, 0:2].values.astype('float32'))
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=64, shuffle=False)