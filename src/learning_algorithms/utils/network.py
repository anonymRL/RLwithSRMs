import torch
from torch import nn

class Network(nn.Module):
    def __init__(self, input_size, output_size, max_values, min_values, device="cpu"):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        self.linear_layer_1 = nn.Linear(input_size, 64)
        self.linear_layer_2 = nn.Linear(64, 128)
        self.linear_layer_3 = nn.Linear(128, 128)
        self.linear_layer_4 = nn.Linear(128, 64)
        self.linear_layer_5 = nn.Linear(64, output_size)

        self.activation_function = nn.Tanh()
        self.max_values = torch.tensor(max_values).float().unsqueeze(0).to(device)
        self.min_values = torch.tensor(min_values).float().unsqueeze(0).to(device)

    def forward(self, x):
        # Min-Max normalisation
        x = 2 * (x - self.min_values) / (self.max_values-self.min_values) - 1

        x = self.activation_function(self.linear_layer_1(x))
        x = self.activation_function(self.linear_layer_2(x))
        x = self.activation_function(self.linear_layer_3(x))
        x = self.activation_function(self.linear_layer_4(x))
        x = self.linear_layer_5(x)
        return x