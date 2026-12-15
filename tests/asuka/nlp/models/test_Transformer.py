import pytest
import torch
from torch import Tensor

from asuka.nlp.models import Transformer

VOCAB_SIZE = 1000
PAD_IDX = 0


def _build_model(d_model: int = 64, nhead: int = 8) -> Transformer:
    torch.manual_seed(0)
    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.0,
        pad_idx=PAD_IDX,
    )
    model.eval()
    return model


@pytest.fixture(scope="module")
def model() -> Transformer:
    return _build_model()


def _tokens(batch: int, length: int) -> torch.Tensor:
    return torch.randint(1, VOCAB_SIZE, (batch, length))


@pytest.mark.parametrize(
    ("batch", "src_len", "tgt_len", "d_model", "nhead"), [(4, 10, 8, 64, 8), (1, 3, 5, 32, 4), (2, 7, 1, 16, 2)]
)
def test_forward_shape(batch: int, src_len: int, tgt_len: int, d_model: int, nhead: int) -> None:
    model = _build_model(d_model, nhead)
    with torch.no_grad():
        out: Tensor = model(_tokens(batch, src_len), _tokens(batch, tgt_len))

    assert out.shape == (batch, tgt_len, VOCAB_SIZE)
    assert torch.isfinite(out).all()


def test_causal_mask(model: Transformer) -> None:
    src = _tokens(4, 10)
    tgt = _tokens(4, 8)

    with torch.no_grad():
        baseline = model(src, tgt)
        changed = tgt.clone()
        changed[:, -1] = PAD_IDX
        actual = model(src, changed)

    assert torch.allclose(
        baseline[:, :-1], actual[:, :-1], atol=1e-5
    ), "因果 mask 失效：前面的位置受到了后续 token 影响"
    assert not torch.allclose(baseline[:, -1], actual[:, -1], atol=1e-5), "最后一个位置应当发生变化"


def test_src_padding_mask(model: Transformer) -> None:
    batch, valid_len, padded_len = 4, 7, 10
    valid_src = _tokens(batch, valid_len)
    padded_src = torch.cat([valid_src, torch.zeros(batch, padded_len - valid_len, dtype=torch.long)], dim=1)
    tgt = _tokens(batch, 6)

    with torch.no_grad():
        out_valid = model(valid_src, tgt)
        out_padded = model(padded_src, tgt)

    assert torch.allclose(out_valid, out_padded, atol=1e-5), "src padding mask 失效"


def test_tgt_padding_mask(model: Transformer) -> None:
    batch, valid_len, padded_len = 4, 5, 8
    src = _tokens(batch, 10)
    valid_tgt = _tokens(batch, valid_len)
    padded_tgt = torch.cat([valid_tgt, torch.zeros(batch, padded_len - valid_len, dtype=torch.long)], dim=1)

    with torch.no_grad():
        out_valid = model(src, valid_tgt)
        out_padded = model(src, padded_tgt)

    assert torch.allclose(out_valid, out_padded[:, :valid_len], atol=1e-5), "tgt padding mask 失效"


def test_mask_values(model: Transformer) -> None:
    src = torch.tensor([[1, 2, 0, 0], [1, 2, 3, 4]])
    tgt = torch.tensor([[5, 0, 0], [6, 7, 0]])

    src_mask = model._src_mask(src)
    tgt_mask = model._tgt_mask(tgt)

    assert src_mask.shape == (2, 1, 1, 4)
    assert torch.equal(src_mask[0, 0, 0], torch.tensor([True, True, False, False]))

    assert tgt_mask.shape == (2, 1, 3, 3)
    assert torch.equal(tgt_mask[0, 0], torch.tensor([[True, False, False], [True, False, False], [True, False, False]]))
    assert torch.equal(tgt_mask[1, 0], torch.tensor([[True, False, False], [True, True, False], [True, True, False]]))


def test_backward_runs() -> None:
    model = _build_model()
    model.train()
    out: Tensor = model(_tokens(2, 6), _tokens(2, 5))
    out.mean().backward()

    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    pytest.main([__file__, "-v"])
