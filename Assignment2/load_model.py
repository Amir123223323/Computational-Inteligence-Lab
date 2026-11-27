import torch
from model_structure import MLP

def load_trained_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP()
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model