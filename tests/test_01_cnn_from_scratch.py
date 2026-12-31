"""Lab 1：用數值微分和 PyTorch 兩種方式檢查手寫的 backward。"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from loader import load_package

nets = load_package("01-cnn-from-scratch", "lab01_model")
from lab01_model.layer import Conv2D, Linear, ReLU, SoftmaxWithloss  # noqa: E402


def numeric_grad(f, x, eps=1e-6):
    """中央差分：每個元素加減 eps，看純量 f() 變多少。"""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        up = f()
        x[i] = old - eps
        down = f()
        x[i] = old
        grad[i] = (up - down) / (2 * eps)
    return grad


@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_conv2d_gradient(stride, padding):
    np.random.seed(0)
    layer = Conv2D(2, 3, kernel_size=3, stride=stride, padding=padding)
    x = np.random.randn(2, 2, 6, 6)
    seed = np.random.randn(*layer.forward(x).shape)

    def loss():
        return float((layer.forward(x) * seed).sum())

    loss()
    dx = layer.backward(seed)
    dW, db = layer.dW.copy(), layer.db.copy()
    np.testing.assert_allclose(dx, numeric_grad(loss, x), atol=1e-6)
    np.testing.assert_allclose(dW, numeric_grad(loss, layer.weight), atol=1e-6)
    np.testing.assert_allclose(db, numeric_grad(loss, layer.bias), atol=1e-6)


def test_linear_gradient():
    np.random.seed(0)
    layer, x, seed = Linear(5, 4), np.random.randn(3, 5), np.random.randn(3, 4)

    def loss():
        return float((layer.forward(x) * seed).sum())

    loss()
    dx = layer.backward(seed)
    dW, db = layer.dW.copy(), layer.db.copy()
    np.testing.assert_allclose(dx, numeric_grad(loss, x), atol=1e-6)
    np.testing.assert_allclose(dW, numeric_grad(loss, layer.weight), atol=1e-6)
    np.testing.assert_allclose(db, numeric_grad(loss, layer.bias), atol=1e-6)


def test_relu_and_softmax_gradient():
    np.random.seed(0)
    relu, x, seed = ReLU(), np.random.randn(4, 6), np.random.randn(4, 6)
    relu.forward(x)
    np.testing.assert_allclose(
        relu.backward(seed), numeric_grad(lambda: float((relu.forward(x) * seed).sum()), x), atol=1e-6)

    head, logits, target = SoftmaxWithloss(), np.random.randn(4, 6), np.eye(6)[[0, 2, 5, 1]]
    head.forward(logits, target)
    np.testing.assert_allclose(
        head.backward(), numeric_grad(lambda: float(head.forward(logits, target)[1]), logits), atol=1e-6)


def test_conv2d_matches_pytorch():
    np.random.seed(0)
    layer = Conv2D(3, 5, kernel_size=3, stride=2, padding=1)
    x = np.random.randn(2, 3, 9, 9)
    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(layer.weight, requires_grad=True)
    tb = torch.tensor(layer.bias, requires_grad=True)
    ty = F.conv2d(tx, tw, tb, stride=2, padding=1)
    y = layer.forward(x)
    np.testing.assert_allclose(y, ty.detach().numpy(), atol=1e-10)

    seed = np.random.randn(*y.shape)
    ty.backward(torch.tensor(seed))
    np.testing.assert_allclose(layer.backward(seed), tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(layer.dW, tw.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(layer.db, tb.grad.numpy(), atol=1e-10)


def test_whole_network_gradient_on_sampled_weights():
    """整個網路有六百多萬個權重，每層抽 5 個做數值微分。"""
    np.random.seed(0)
    net = nets.Network()
    x, target = np.random.rand(2, 784), np.eye(20)[[3, 17]]
    net.forward(x, target)
    net.backward()
    rng = np.random.default_rng(0)
    for name in ("conv1", "conv2", "fc1", "fc2", "fc3"):
        layer = getattr(net, name)
        grad = layer.dW.copy()
        big = np.argsort(np.abs(grad), axis=None)[-200:]  # 只看梯度夠大的，避免比到捨入誤差
        for flat in rng.choice(big, 5, replace=False):
            i, eps = np.unravel_index(flat, grad.shape), 1e-6
            old = layer.weight[i]
            layer.weight[i] = old + eps
            up = net.forward(x, target)[1]
            layer.weight[i] = old - eps
            down = net.forward(x, target)[1]
            layer.weight[i] = old
            assert (up - down) / (2 * eps) == pytest.approx(grad[i], rel=1e-3), (name, i)


def test_small_init_makes_the_signal_vanish():
    """README 說的 bug：權重固定乘 0.01 時 logits 幾乎全是 0，loss 停在 ln 20；He 初始化則不會。"""
    np.random.seed(0)
    x, target = np.random.rand(8, 784), np.eye(20)[np.arange(8)]

    def logits_std(net):
        net.forward(x, target)
        return (net.fc3.x @ net.fc3.weight + net.fc3.bias).std()

    he = nets.Network()
    small = nets.Network()
    for name in ("conv1", "conv2", "fc1", "fc2", "fc3"):
        layer = getattr(small, name)
        layer.weight = np.random.randn(*layer.weight.shape) * 0.01
    assert logits_std(small) < 1e-3
    assert small.forward(x, target)[1] == pytest.approx(np.log(20), abs=1e-3)
    assert logits_std(he) > 0.1


def test_save_and_load_round_trip(tmp_path):
    np.random.seed(0)
    a, b = nets.Network(), nets.Network()
    x, target = np.random.rand(2, 784), np.eye(20)[[0, 1]]
    a.save(tmp_path / "w.npz")
    b.load(tmp_path / "w.npz")
    np.testing.assert_array_equal(a.forward(x, target)[0], b.forward(x, target)[0])
