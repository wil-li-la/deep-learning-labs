"""兩層卷積 + 三層全連接的分類網路。save / load 的介面由課程指定，內容是我寫的。"""
import numpy as np

from .layer import Conv2D, Flatten, Linear, ReLU, SoftmaxWithloss

IMG_HEIGHT, IMG_WIDTH = 28, 28
NUM_CLASSES = 20


class Network(object):
    def __init__(self):
        self.conv1 = Conv2D(1, 8, kernel_size=3, stride=1, padding=1)
        self.relu1 = ReLU()

        self.conv2 = Conv2D(8, 16, kernel_size=3, stride=1, padding=1)
        self.relu2 = ReLU()

        self.flatten = Flatten()

        self.fc1 = Linear(16 * IMG_HEIGHT * IMG_WIDTH, 512)
        self.fc1_relu = ReLU()

        self.fc2 = Linear(512, 128)
        self.fc2_relu = ReLU()

        self.fc3 = Linear(128, NUM_CLASSES)

        self.softmax = SoftmaxWithloss()

    def forward(self, x, target):
        x = x.reshape(-1, 1, IMG_HEIGHT, IMG_WIDTH)

        out = self.conv1.forward(x)
        out = self.relu1.forward(out)

        out = self.conv2.forward(out)
        out = self.relu2.forward(out)

        out = self.flatten.forward(out)

        out = self.fc1.forward(out)
        out = self.fc1_relu.forward(out)

        out = self.fc2.forward(out)
        out = self.fc2_relu.forward(out)

        out = self.fc3.forward(out)

        pred, loss = self.softmax.forward(out, target)
        return pred, loss

    def backward(self):
        grad = self.softmax.backward()

        grad = self.fc3.backward(grad)

        grad = self.fc2_relu.backward(grad)
        grad = self.fc2.backward(grad)

        grad = self.fc1_relu.backward(grad)
        grad = self.fc1.backward(grad)

        grad = self.flatten.backward(grad)

        grad = self.relu2.backward(grad)
        grad = self.conv2.backward(grad)

        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)

    def update(self, lr):
        self.conv1.update(lr)
        self.conv2.update(lr)
        self.fc1.update(lr)
        self.fc2.update(lr)
        self.fc3.update(lr)

    def save(self, path):
        """Saves weights to make it possible to restore this exact model."""
        np.savez(
            path,
            conv1_w=self.conv1.weight, conv1_b=self.conv1.bias,
            conv2_w=self.conv2.weight, conv2_b=self.conv2.bias,
            fc1_w=self.fc1.weight, fc1_b=self.fc1.bias,
            fc2_w=self.fc2.weight, fc2_b=self.fc2.bias,
            fc3_w=self.fc3.weight, fc3_b=self.fc3.bias,
        )

    def load(self, path):
        """Restores weights"""
        checkpoint = np.load(path)
        self.conv1.weight = checkpoint["conv1_w"]
        self.conv1.bias = checkpoint["conv1_b"]
        self.conv2.weight = checkpoint["conv2_w"]
        self.conv2.bias = checkpoint["conv2_b"]
        self.fc1.weight = checkpoint["fc1_w"]
        self.fc1.bias = checkpoint["fc1_b"]
        self.fc2.weight = checkpoint["fc2_w"]
        self.fc2.bias = checkpoint["fc2_b"]
        self.fc3.weight = checkpoint["fc3_w"]
        self.fc3.bias = checkpoint["fc3_b"]
