"""Temporal fusion transformer for option pricing, adapted from Hoeverstad et al. (2025).

All return tokens precede the valuation date. Settings: tft_dimensions, tft_heads,
tft_layers and tft_dropout.
"""

import math

import torch
from torch import nn

TFT_DEFAULTS = {"tft_dimensions": 64, "tft_heads": 4, "tft_layers": 2, "tft_dropout": 0.13}


def tft_spec(config):
    return {key: config.get(key, value) for key, value in TFT_DEFAULTS.items()}


class GatedResidual(nn.Module):
    """ELU feed-forward, optional context, gated residual and layer normalization."""

    def __init__(self, inputs, width, outputs=None, dropout=0.0, context=False):
        super().__init__()
        outputs = width if outputs is None else outputs
        self.input = nn.Linear(inputs, width)
        self.context = nn.Linear(width, width, bias=False) if context else None
        self.output = nn.Linear(width, outputs)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Identity() if inputs == outputs else nn.Linear(inputs, outputs)
        self.gate = nn.Linear(outputs, 2 * outputs)
        self.norm = nn.LayerNorm(outputs)

    def forward(self, values, context=None):
        hidden = self.input(values)
        if self.context is not None:
            hidden = hidden + self.context(context)
        hidden = self.dropout(self.output(torch.nn.functional.elu(hidden)))
        return self.norm(self.skip(values) + torch.nn.functional.glu(self.gate(hidden)))


class GateNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width)

    def forward(self, values, residual):
        return self.norm(residual + torch.nn.functional.glu(self.gate(values)))


class SharedValueAttention(nn.Module):
    """Separate head queries/keys, shared values and averaged head outputs."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, self.head_width, bias=False)
        self.output = nn.Linear(self.head_width, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        batch, length, _ = tokens.shape
        query = self.query(tokens).view(batch, length, self.heads, self.head_width).transpose(1, 2)
        key = self.key(tokens).view(batch, length, self.heads, self.head_width).transpose(1, 2)
        weights = (query @ key.transpose(-1, -2) / math.sqrt(self.head_width)).softmax(dim=-1)
        heads = self.dropout(weights @ self.value(tokens).unsqueeze(1))
        return self.dropout(self.output(heads.mean(dim=1))), weights


class CommodityTFT(nn.Module):
    """Temporal fusion transformer encoder with a scalar pricing output (no future decoder).

    Six static inputs (futures price, strike, time to expiry, rate, call flag and realized
    volatility) are embedded, passed through gated residual networks and weighed into one
    context vector that initializes an LSTM encoder of the return window. The encoded sequence
    is enriched, attended and gated; the last position gives a softplus time value, and the
    price is that time value plus the intrinsic value (the last static column).
    """

    def __init__(self, config):
        super().__init__()
        self.kind = "tft_mlp"
        self.specification = tft_spec(config)
        width = self.specification["tft_dimensions"]
        heads = self.specification["tft_heads"]
        layers = self.specification["tft_layers"]
        dropout = self.specification["tft_dropout"]
        if width < 4 or heads < 1 or width % heads or layers < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid TFT dimensions, heads, layers or dropout")
        self.expected_length = config["expected_lookback"]
        self.static_width = 6
        self.lstm = None  # the static context changes the encoding, so it cannot be cached
        self.static_embedding = nn.Linear(1, width)
        self.temporal_embedding = nn.Linear(1, width)
        self.selection = GatedResidual(self.static_width * width, width, self.static_width, dropout)
        self.variables = nn.ModuleList(
            [GatedResidual(width, width, dropout=dropout) for _ in range(self.static_width)]
        )
        self.contexts = nn.ModuleList(
            [GatedResidual(width, width, dropout=dropout) for _ in range(4)]
        )
        self.temporal_selection = GatedResidual(width, width, dropout=dropout, context=True)
        self.recurrent = nn.LSTM(width, width, num_layers=layers, batch_first=True)
        self.recurrent_gate = GateNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.enrichment = GatedResidual(width, width, dropout=dropout, context=True)
        self.attention = SharedValueAttention(width, heads, dropout)
        self.attention_gate = GateNorm(width)
        self.positionwise = GatedResidual(width, width, dropout=dropout)
        self.final_gate = GateNorm(width)
        self.output = nn.Linear(width, 1)
        nn.init.constant_(self.output.bias, -4.0)

    def forward(self, static, sequence, pricing=None):
        if sequence is None or sequence.shape != (len(static), self.expected_length, 1):
            raise ValueError("The transformer needs one return window per row")
        embedded = self.static_embedding(static[:, : self.static_width].unsqueeze(-1))
        selection = self.selection(embedded.flatten(1)).softmax(dim=-1)
        transformed = torch.stack(
            [layer(embedded[:, i]) for i, layer in enumerate(self.variables)], dim=1
        )
        context = (selection.unsqueeze(-1) * transformed).sum(dim=1)
        temporal_context, cell, hidden, enrichment = [layer(context) for layer in self.contexts]
        tokens = self.temporal_selection(
            self.temporal_embedding(sequence), temporal_context.unsqueeze(1)
        )
        layers = self.recurrent.num_layers
        recurrent, _ = self.recurrent(
            tokens,
            (hidden.unsqueeze(0).repeat(layers, 1, 1), cell.unsqueeze(0).repeat(layers, 1, 1)),
        )
        encoded = self.recurrent_gate(self.dropout(recurrent), tokens)
        enriched = self.enrichment(encoded, enrichment.unsqueeze(1))
        attended, _ = self.attention(enriched)
        attended = self.attention_gate(attended, enriched)
        # As in the released model, the final skip connection uses the encoded sequence.
        final = self.final_gate(self.positionwise(attended), encoded)
        value = torch.nn.functional.softplus(self.output(final[:, -1]).squeeze(-1))
        return value + static[:, -1]
