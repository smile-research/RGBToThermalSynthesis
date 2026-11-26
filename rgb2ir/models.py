import torch
from torch import nn
from torch.nn import functional as F


def downsample(in_channels, out_channels, batchnorm=True):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.LeakyReLU())
    return nn.Sequential(*layers)


def upsample(in_channels, out_channels, dropout=False):
    layers = [
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    ]
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.down_stack = nn.ModuleList([
            downsample(in_channels, 64, batchnorm=False), # 128x128
            downsample(64, 128), # 64x64
            downsample(128, 256), # 32x32
            downsample(256, 512), # 16x16
            downsample(512, 512), # 8x8
            downsample(512, 512), # 4x4
            downsample(512, 512), # 2x2
            downsample(512, 512, batchnorm=False), # 1x1
        ])
        self.up_stack = nn.ModuleList([
            upsample(512, 512, dropout=True),
            upsample(1024, 512, dropout=True),
            upsample(1024, 512, dropout=True),
            upsample(1024, 512),
            upsample(1024, 256),
            upsample(512, 128),
            upsample(256, 64),
        ])
        self.last = nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, rgb):
        x = rgb
        skips = []
        for down in self.down_stack:
            x = down(x)
            skips.append(x)

        for up, skip in zip(self.up_stack, reversed(skips[:-1])):
            x = torch.cat([up(x), skip], dim=1)

        return torch.tanh(self.last(x))


class Discriminator(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.down1 = downsample(in_channels, 64, batchnorm=False)
        self.down2 = downsample(64, 128)
        self.down3 = downsample(128, 256)
        self.conv = nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1)
        self.batchnorm = nn.BatchNorm2d(512)
        self.last = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, rgb, ir):
        x = torch.cat([rgb, ir], dim=1)
        x = self.down3(self.down2(self.down1(x)))
        x = F.leaky_relu(self.batchnorm(self.conv(x)), 0.2)
        return self.last(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)

        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        skip4 = self.enc4(self.pool(skip3))
        x = self.bottleneck(self.pool(skip4))

        x = self.dec4(torch.cat([self.up4(x), skip4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), skip3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), skip2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), skip1], dim=1))
        return self.out(x)
