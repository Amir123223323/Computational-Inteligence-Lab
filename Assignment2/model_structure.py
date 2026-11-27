import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size=4, output_size=2, hidden_layers=[64, 64], activation=nn.ReLU()):
        super(MLP, self).__init__()
        layers = []
        in_features = input_size

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(activation)
            in_features = hidden_size

        layers.append(nn.Linear(in_features, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)