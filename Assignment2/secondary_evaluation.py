import torch
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from load_model import load_trained_model
from secondary_loader import load_secondary
import joblib

scaler_X = joblib.load('scaler_X.pkl')
scaler_y = joblib.load('scaler_y.pkl')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_trained_model('model.pth')
model.to(device)

test_loader2 = load_secondary('secondary.csv', scaler_X, scaler_y)

model.eval()
preds_list, actuals_list = [], []
with torch.no_grad():
    for bx, by in test_loader2:
        bx, by = bx.to(device), by.to(device)
        preds_list.append(model(bx).cpu().numpy())
        actuals_list.append(by.cpu().numpy())

preds = scaler_y.inverse_transform(np.concatenate(preds_list))
actuals = scaler_y.inverse_transform(np.concatenate(actuals_list))

r2 = r2_score(actuals, preds)
mae = mean_absolute_error(actuals, preds)
mse = mean_squared_error(actuals, preds)
rmse = np.sqrt(mse)

print(f"Secondary R2: {r2:.4f} | MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}")