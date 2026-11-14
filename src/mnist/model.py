from torch import nn


class NeuralNet(nn.Module):
    def __init__(self, hidden_sizes = [512, 128]):
        super().__init__()

        layers_list = [nn.Flatten()]
        prev_size = 28*28

        for size in hidden_sizes:
            layers_list.append(nn.Linear(prev_size, size))
            layers_list.append(nn.ReLU())
            prev_size = size

        layers_list.append(nn.Linear(prev_size, 10))

        self.net = nn.Sequential(
            *layers_list
        )

    def forward(self, x):
        x = self.net(x)
        return x


class ConvNet(nn.Module):
    def __init__(self, channels=[32,64], kernel=3, fc_size=64, padding_size=0):
        super().__init__()
        layers_list = []
        size_linear=28
        start_size = 1

        for channel in channels:
            layers_list.append(nn.Conv2d(start_size, channel, kernel_size=kernel, padding=padding_size))
            layers_list.append(nn.ReLU())
            layers_list.append(nn.MaxPool2d(2,2))
            start_size = channel
            size_linear = (size_linear+padding_size*2-kernel+1)//2
            if size_linear <= 0:
                raise TypeError("Too many conv layers")

        layers_list.append(nn.Flatten())
        layers_list.append(nn.Linear(size_linear*size_linear*start_size, fc_size))
        layers_list.append(nn.ReLU())
        layers_list.append(nn.Linear(fc_size, 10))

        self.conv = nn.Sequential(
            *layers_list
        )

    def forward(self, x):
        x = self.conv(x)
        return x
