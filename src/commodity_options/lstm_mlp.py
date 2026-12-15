"""The merged LSTM-MLP of Vinje et al. (2025) and its MLP-RV benchmark.

Inputs are the scaled futures price, strike, time to expiry, rate and call flag (the
"paper_futures" layout). The MLP-RV adds the 30-day realized volatility; the LSTM-MLP adds
the final hidden state of an LSTM that reads the scaled return window. The output is a
softplus price in quote units, and the price is the larger of that and the option's
intrinsic value (output_head "softplus_max").
"""

import torch
from torch import nn

ARCHITECTURE = ("lstm_layers", "batch_norm", "batch_norm_momentum", "leaky_slope")


class SingletonSafeBatchNorm(nn.BatchNorm1d):
    """Batch normalization that keeps a final batch of one row, using the running statistics."""

    def forward(self, value):
        if self.training and value.shape[0] == 1:
            return nn.functional.batch_norm(
                value, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps
            )
        return super().forward(value)


class LSTMMLP(nn.Module):
    """The LSTM-MLP, the main model of the thesis.

    kind="lstm_mlp" gives the LSTM-MLP. kind="mlp_rv" gives the MLP-RV benchmark: the same
    network without the LSTM, with the realized volatility as an extra input.
    """

    def __init__(
        self,
        kind,
        hidden,
        lstm_hidden,
        *,
        lstm_layers=1,
        batch_norm=True,
        batch_norm_momentum=0.9,
        leaky_slope=0.05,
    ):
        super().__init__()
        if kind not in {"mlp_rv", "lstm_mlp"}:
            raise ValueError(f"Unknown model {kind}")
        self.kind = kind
        self.lstm = (
            nn.LSTM(1, lstm_hidden, num_layers=lstm_layers, batch_first=True)
            if kind == "lstm_mlp"
            else None
        )
        # Futures price, strike, time to expiry, rate and call flag; RV only for the MLP-RV.
        self.static_width = 6 if kind == "mlp_rv" else 5
        width = self.static_width + (lstm_hidden if self.lstm is not None else 0)
        layers = []
        for size in hidden:
            layers.append(nn.Linear(width, size))
            if batch_norm:
                layers.append(SingletonSafeBatchNorm(size, momentum=batch_norm_momentum))
            layers.append(nn.LeakyReLU(leaky_slope))
            width = size
        output = nn.Linear(width, 1)
        nn.init.constant_(output.bias, -4.0)
        layers.extend([output, nn.Softplus()])
        self.head = nn.Sequential(*layers)

    def forward_encoded(self, static, encoding, pricing):
        x = static[:, : self.static_width]
        if self.lstm is not None:
            x = torch.cat([x, encoding], dim=1)
        value = self.head(x).squeeze(-1)
        futures, strike, _, _, is_call, _ = pricing.unbind(dim=1)
        intrinsic = torch.relu(torch.where(is_call == 1, futures - strike, strike - futures))
        return torch.maximum(value, intrinsic.to(value.dtype))

    def encode(self, sequence):
        _, (hidden, _) = self.lstm(sequence)
        return hidden[-1]

    def forward(self, static, sequence, pricing):
        encoding = self.encode(sequence) if self.lstm is not None else None
        return self.forward_encoded(static, encoding, pricing)


def build_network(kind, config):
    return LSTMMLP(
        kind,
        config["hidden"],
        config["lstm_hidden"],
        **{key: config[key] for key in ARCHITECTURE},
    )
