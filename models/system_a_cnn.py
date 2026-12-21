import torch.nn as nn


def build_system_a_model(in_channels: int = 4) -> nn.Sequential:
    """Exact System A 1D CNN architecture matching Colab system_a_cnn_best.pt."""
    return nn.Sequential(
        nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),  # 0
        nn.BatchNorm1d(32),                                    # 1
        nn.ReLU(),                                             # 2
        nn.MaxPool1d(2),                                       # 3
        nn.Conv1d(32, 64, kernel_size=5, padding=2),           # 4
        nn.BatchNorm1d(64),                                    # 5
        nn.ReLU(),                                             # 6
        nn.MaxPool1d(2),                                       # 7
        nn.Conv1d(64, 128, kernel_size=5, padding=2),          # 8
        nn.BatchNorm1d(128),                                   # 9
        nn.ReLU(),                                             # 10
        nn.AdaptiveAvgPool1d(1),                               # 11
        nn.Flatten(),                                          # 12
        nn.Linear(128, 1),                                     # 13
    )