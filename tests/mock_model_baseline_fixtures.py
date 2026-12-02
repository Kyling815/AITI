"""Phase 3 inference-only analytical fixtures. Never defect-quality evidence."""

import pytest
import torch

from backend.app.ai.mock_model_baseline import _seal_loader_batch, build_mock_baseline, tensor_sha256


@pytest.fixture(autouse=True)
def inference_only_cpu(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    def forbidden(*args, **kwargs):
        raise AssertionError('Phase 3 must not invoke backward/optimizer')
    monkeypatch.setattr(torch.Tensor, 'backward', forbidden)
    monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    # Guard optimizer construction, without replacing class identities.
    monkeypatch.setattr(torch.optim.AdamW, '__init__', forbidden)
    monkeypatch.setattr(torch.optim.Adam, '__init__', forbidden)
    monkeypatch.setattr(torch.optim.SGD, '__init__', forbidden)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def baseline_model():
    return build_mock_baseline()


@pytest.fixture
def analytical_batch():
    image = torch.linspace(0, 1, 256 * 256).view(1, 1, 256, 256).repeat(1, 3, 1, 1)
    mask = torch.zeros((1, 256, 256), dtype=torch.int64)
    mask[:, 80:140, 90:160] = 7
    valid = torch.zeros_like(mask, dtype=torch.bool)
    valid[:, 32:224] = True
    return _seal_loader_batch({'image': image, 'mask': mask, 'valid_pixels': valid,
        'sample_id': ['RAM_ANALYTICAL_NOT_DATASET']}, '1' * 64)


def state_hashes(model):
    return {name: tensor_sha256(value) for name, value in model.state_dict().items()}
