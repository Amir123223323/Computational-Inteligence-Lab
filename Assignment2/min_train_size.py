import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score
from model_structure import MLP
from dataset_load import data_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, scaler_y, scaler_X = data_loader()

X_train_list = []
y_train_list = []
for bx, by in train_loader:
    X_train_list.append(bx)
    y_train_list.append(by)
X_train_all = torch.cat(X_train_list)
y_train_all = torch.cat(y_train_list)

X_test_list = []
y_test_list = []
for bx, by in test_loader:
    X_test_list.append(bx)
    y_test_list.append(by)
X_test_all = torch.cat(X_test_list).to(device)
y_test_all = torch.cat(y_test_list).to(device)

sizes = [1000, 5000, 10000, 20000, 50000, 100000, 200000, 400000]
best_size = None

for n in sizes:
    print(f"\n--- Testing with {n} samples ---")

    X_sub = X_train_all[:n]
    y_sub = y_train_all[:n]
    loader = DataLoader(TensorDataset(X_sub, y_sub), batch_size=64, shuffle=True)

    model = MLP(hidden_layers=[50, 50], activation=nn.SiLU()).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(50):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test_all).cpu().numpy()

    r2 = r2_score(y_test_all.cpu().numpy(), preds)
    print(f"R2 for {n} samples: {r2:.4f}")

    if r2 > 0.9:
        best_size = n
        print(f"--> Found minimum size: {best_size}")
        break

if best_size is None:
    print("not arrived yet")
else:
    print(f"\nMinimum training set size for R2 > 0.9: {best_size}")