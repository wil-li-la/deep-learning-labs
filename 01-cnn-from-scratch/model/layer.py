"""用 NumPy 寫的神經網路層。

`_Layer` 基底類別和各類別的介面是課程起始碼；Conv2D、Linear、ReLU、SoftmaxWithloss 的計算是我寫的。
"""
import numpy as np

class _Layer(object):
    """Base class for all layers"""

    def __init__(self):
        pass

    def forward(self, *args):
        """Define the forward propagation of this layer.
        Should be overridden by all subclasses.
        """
        raise NotImplementedError

    def backward(self, *args):
        """Define the backward propagation of this layer.
        Should be overridden by all subclasses.
        """
        raise NotImplementedError

    def update(self, lr):
        """Update the parameters of this layer, if any.
        Should be overridden by all subclasses that have parameters.
        """
        pass


class Conv2D(_Layer):
    """2D convolution layer, input/output shape is (N, C, H, W)"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # kernel weight 初始化為標準常態分佈,再乘以 sqrt(2/fan_in) 縮放 (He 初始化)
        # fan_in 是每個 kernel 看到的輸入數量 = in_channels * kernel_size * kernel_size
        # 這樣縮放才不會讓訊號 (跟梯度) 每經過一層就被壓縮到接近 0,固定乘 0.01 在層數多時會這樣
        fan_in = in_channels * kernel_size * kernel_size
        self.weight = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * np.sqrt(2.0 / fan_in)
        # bias 初始化為 0
        self.bias = np.zeros(out_channels)

    def forward(self, x):
        # N = batch size, C = in_channels, H = height, W = width
        N, C, H, W = x.shape
        KH = KW = self.kernel_size

        # 把每張圖片外圍加上 zero padding 的座標系統
        x_padded = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        # 計算輸出 feature map 的大小
        out_h = (H + 2 * self.padding - KH) // self.stride + 1
        out_w = (W + 2 * self.padding - KW) // self.stride + 1
        out = np.zeros((N, self.out_channels, out_h, out_w))

        # feature map 計算中
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * self.stride
                w_start = j * self.stride
                # x_slice 是一個 3x3 的小區塊
                x_slice = x_padded[:, :, h_start:h_start + KH, w_start:w_start + KW]
                # 做 x_slice 與 kernel 內積（convolution），加上 bias
                for oc in range(self.out_channels):
                    out[:, oc, i, j] = np.sum(x_slice * self.weight[oc], axis=(1, 2, 3)) + self.bias[oc]

        self.x_padded = x_padded
        return out

    def backward(self, out_grad):
        KH = KW = self.kernel_size
        # out_grad 的 shape 是 [N(batch size), out_channels, out_h, out_w]
        out_h, out_w = out_grad.shape[2], out_grad.shape[3]

        # 初始化 dx_padded 與 dW 為 0
        dx_padded = np.zeros_like(self.x_padded)
        dW = np.zeros_like(self.weight) # (8, 1, 3, 3) 大小的陣列 <-> Conv2D(1, 8, kernel_size=3)

        # 跟 forward 一樣,對每個輸出位置分別處理
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * self.stride
                w_start = j * self.stride
                x_slice = self.x_padded[:, :, h_start:h_start + KH, w_start:w_start + KW]

                for oc in range(self.out_channels):
                    grad_oc = out_grad[:, oc, i, j]
                    grad_oc = grad_oc.reshape(-1, 1, 1, 1)

                    # dW 要累加所有 batch 裡每張圖的貢獻
                    dW[oc] += np.sum(grad_oc * x_slice, axis=0)
                    # dx_padded 要累加所有 kernel 對每張圖的貢獻
                    dx_padded[:, :, h_start:h_start + KH, w_start:w_start + KW] += grad_oc * self.weight[oc]

        self.dW = dW # -> 輸出 8 層的話就有 8 組 kernel 的梯度
        self.db = out_grad.sum(axis=(0, 2, 3))
        #in_grad  ←  backward層  ←  out_grad

        # padding 是我們自己加上去的,backward 要把這塊裁掉,還原成原本輸入的大小
        if self.padding > 0:
            in_grad = dx_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            in_grad = dx_padded
        return in_grad

    def update(self, lr):
        self.weight -= lr * self.dW
        self.bias -= lr * self.db


class Flatten(_Layer):
    """Flattens (N, C, H, W) into (N, C*H*W)"""

    def __init__(self):
        pass

    def forward(self, x):
        # 將輸入展平
        self.input_shape = x.shape
        N = x.shape[0]
        return x.reshape(N, -1)

    def backward(self, out_grad):
        # 將梯度還原成輸入的形狀 -> 把二維梯度陣列轉回四維張量
        return out_grad.reshape(self.input_shape)


class Linear(_Layer):
    """Fully-connected layer"""

    def __init__(self, in_dim, out_dim):
        # weight 初始化為標準常態分佈,再乘以 sqrt(2/fan_in) 縮放 (He 初始化),fan_in = in_dim
        # 理由跟 Conv2D 一樣:縮放要跟著這一層的輸入數量調整,固定乘 0.01 在 fan_in 很小 (例如 128) 時會讓訊號消失
        self.weight = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.bias = np.zeros(out_dim)

    def forward(self, x):
        self.x = x
        # @ 是矩陣乘法運算子,對應到數學上的 x·W + b
        return x @ self.weight + self.bias

    def backward(self, out_grad):
        # 計算梯度
        self.dW = self.x.T @ out_grad
        self.db = out_grad.sum(axis=0)
        # in_grad 是上一層的梯度,對應到數學上的 dL/dx = dL/dy * dy/dx = out_grad * W^T
        in_grad = out_grad @ self.weight.T
        return in_grad

    def update(self, lr):
        self.weight -= lr * self.dW
        self.bias -= lr * self.db


class ReLU(_Layer):
    def __init__(self):
        pass

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, out_grad):
        # ReLU 的梯度是 1 當輸入大於 0, 否則是 0
        in_grad = out_grad * self.mask
        return in_grad


class SoftmaxWithloss(_Layer):
    """Combined softmax activation + cross-entropy loss."""

    def __init__(self):
        pass

    def forward(self, logits, target):
        '''Softmax'''
        shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted_logits)
        pred = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        '''Cross-entropy Loss'''
        N = logits.shape[0]
        # +1e-8 是避免 log(0)
        loss = -np.sum(target * np.log(pred + 1e-8)) / N

        self.pred = pred
        self.target = target
        return pred, loss

    def backward(self):
        # Softmax + Cross-Entropy 的梯度公式是 (pred - target) / N
        N = self.pred.shape[0]
        in_grad = (self.pred - self.target) / N
        return in_grad
