import torch
from torch import nn


class SmallConNet(nn.Module):
    """Reduced ConNet: same conv layers, smaller FC (512→64→32→2).
    Params: ~35K vs ConNet ~81K  (~57% reduction).
    """

    def __init__(self):
        super(SmallConNet, self).__init__()

        self.conv_unit = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=2, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=1, padding=0),
            nn.Conv2d(4, 8, kernel_size=2, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=1, padding=0),
        )

        self.fc_unit = nn.Sequential(
            nn.Linear(8 * 32 * 2, 64),
            nn.Sigmoid(),
            nn.Linear(64, 32),
            nn.Sigmoid(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        batchsz = x.size(0)
        x = self.conv_unit(x)
        x = x.view(batchsz, 8 * 32 * 2)
        x = self.fc_unit(x)
        return x


def main():
    net = SmallConNet()
    tmp = torch.randn(2, 1, 64, 4)
    out = net(tmp)
    print('out shape:', out.shape)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print('params:', params)


if __name__ == '__main__':
    main()
