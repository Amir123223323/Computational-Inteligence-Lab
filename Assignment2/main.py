import torch.nn as nn
import torch.optim as optim
import torch
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from model_structure import MLP
from dataset_load import data_loader

train_loader, val_loader, test_loader, scaler_y  , scaler_X = data_loader()
joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')

model = MLP()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses, val_losses = [], []
for epoch in range(50):
    model.train()
    epoch_train = 0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        epoch_train += loss.item()

    model.eval()
    with torch.no_grad():
        val_loss = 0
        for bx, by in val_loader:
            bx, by = bx.to(device), by.to(device)
            val_loss += criterion(model(bx), by).item()
        val_loss /= len(val_loader)

    train_losses.append(epoch_train / len(train_loader))
    val_losses.append(val_loss)
    print(f"Epoch {epoch+1}: val_loss = {val_loss:.4f}")

torch.save(model.state_dict(), 'model.pth')

plt.plot(train_losses, label='Train')
plt.plot(val_losses, label='Validation')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.show()

print("Params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

model.eval()
preds_list, actuals_list = [], []
with torch.no_grad():
    for bx, by in test_loader:
        bx, by = bx.to(device), by.to(device)
        preds_list.append(model(bx).cpu().numpy())
        actuals_list.append(by.cpu().numpy())

preds = scaler_y.inverse_transform(np.concatenate(preds_list))
actuals = scaler_y.inverse_transform(np.concatenate(actuals_list))

r2 = r2_score(actuals, preds)
mae = mean_absolute_error(actuals, preds)
mse = mean_squared_error(actuals, preds)
rmse = np.sqrt(mse)
print(f"R2: {r2:.4f} | MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}")

plt.scatter(actuals[:, 0], preds[:, 0], alpha=0.3, s=1)
plt.plot([actuals[:, 0].min(), actuals[:, 0].max()],
         [actuals[:, 0].min(), actuals[:, 0].max()], 'r--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.show()