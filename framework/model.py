from framework.layers import Conv2D, MaxPool2D, Flatten, Linear

class SimpleCNN:
    def __init__(self, num_classes):

        # Input assumed: (3, 32, 32)

        self.conv = Conv2D(in_channels=3, out_channels=4, kernel_size=3)
        self.pool = MaxPool2D(kernel_size=2)
        self.flatten = Flatten()

        # Compute size after conv + pool manually:
        # Conv: 32 - 3 + 1 = 30
        # Pool: 30 // 2 = 15
        # Output shape: (4, 15, 15)

        self.fc = Linear(4 * 15 * 15, num_classes)

    def __call__(self, x):

        x = self.conv(x)
        x = x.relu()
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x

    def parameters(self):
        return (
            self.conv.parameters()
            + self.fc.parameters()
        )
