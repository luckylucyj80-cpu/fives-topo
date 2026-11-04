"""B2 模型形状与输出约定测试"""
import pytest
import torch
from torch import nn

from fivestopo.models import build_model

NAMES = ["unet", "frunet"]
X_SHAPE = (2, 1, 256, 256)


def _last(y):
    return y[-1] if isinstance(y, (list, tuple)) else y


@pytest.mark.parametrize("name", NAMES)
def test_eval_shape(name):
    torch.manual_seed(0)
    model = build_model(name).eval()
    with torch.no_grad():
        y = model(torch.randn(*X_SHAPE))
    assert isinstance(y, torch.Tensor)
    assert y.shape == X_SHAPE


@pytest.mark.parametrize("name", NAMES)
def test_train_shape(name):
    torch.manual_seed(0)
    model = build_model(name).train()
    y = model(torch.randn(*X_SHAPE))
    assert _last(y).shape == X_SHAPE


@pytest.mark.parametrize("name", NAMES)
def test_outputs_are_logits(name):
    # 未训练的模型输出接近末层偏置，可能恰好全在 [0,1] 内；
    # 放大输入后，没有 sigmoid 的网络输出会随之放大，有 sigmoid 则始终在 [0,1] 内
    torch.manual_seed(0)
    model = build_model(name).eval()
    assert not any(isinstance(m, nn.Sigmoid) for m in model.modules())
    with torch.no_grad():
        y = model(torch.randn(*X_SHAPE) * 1000)
    assert ((y < 0) | (y > 1)).any()


def test_frunet_rejects_size_not_multiple_of_8():
    model = build_model("frunet").eval()
    with pytest.raises(ValueError, match="8 的倍数"):
        with torch.no_grad():
            model(torch.randn(1, 1, 250, 256))


def test_build_model_errors():
    with pytest.raises(NotImplementedError):
        build_model("wnet")
    with pytest.raises(ValueError):
        build_model("resnet")