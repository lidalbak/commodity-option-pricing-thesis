import torch

from commodity_options.lstm_mlp import LSTMMLP
from commodity_options.transformer import CommodityTFT


def test_network_price_is_never_below_intrinsic():
    torch.manual_seed(0)
    for kind in ("lstm_mlp", "mlp_rv"):
        model = LSTMMLP(kind, [16, 16], 4, lstm_layers=2, batch_norm=True, batch_norm_momentum=0.5).eval()
        static = torch.randn(32, 7)
        sequence = torch.randn(32, 20, 1)
        futures, strike = 100 + 10 * torch.randn(32), torch.full((32,), 100.0)
        call = (torch.rand(32) > 0.5).double()
        pricing = torch.stack([futures.double(), strike.double(), torch.ones(32).double(), torch.zeros(32).double(),
                               call, futures.double()], dim=1)
        price = model(static, sequence, pricing)
        intrinsic = torch.relu(torch.where(call == 1, futures - strike, strike - futures))
        assert price.shape == (32,) and (price >= intrinsic - 1e-5).all()


def test_transformer_adds_intrinsic():
    torch.manual_seed(0)
    model = CommodityTFT({"tft_dimensions": 8, "tft_heads": 2, "tft_layers": 1, "tft_dropout": 0.0,
                          "expected_lookback": 12}).eval()
    static = torch.randn(5, 7)
    price = model(static, torch.randn(5, 12, 1))
    assert price.shape == (5,) and (price > static[:, -1]).all()
