import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2)
        self.conv = DoubleConv(cout * 2, cout)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))

class SmallUNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]      # 16, 32, 64, 128, 256
        self.enc1, self.enc2 = DoubleConv(3, c[0]), DoubleConv(c[0], c[1])
        self.enc3, self.enc4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.up4, self.up3 = Up(c[4], c[3]), Up(c[3], c[2])
        self.up2, self.up1 = Up(c[2], c[1]), Up(c[1], c[0])
        self.head = nn.Conv2d(c[0], 1, kernel_size=1)

    def forward(self, x):                       # x: B×3×120×160
        h = x.shape[-2]
        x = F.pad(x, (0, 0, 0, (-h) % 16), mode="replicate")       # pad bottom → height divisible by 16 (128)
        s1 = self.enc1(x)
        s2 = self.enc2(F.max_pool2d(s1, 2))
        s3 = self.enc3(F.max_pool2d(s2, 2))
        s4 = self.enc4(F.max_pool2d(s3, 2))
        b = self.bottleneck(F.max_pool2d(s4, 2))
        y = self.up1(self.up2(self.up3(self.up4(b, s4), s3), s2), s1)
        return self.head(y)[..., :h, :]          # logits B×1×120×160 (padding cropped)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PretrainedUNet(nn.Module):
    """U-Net whose encoder was pretrained on ImageNet (segmentation_models_pytorch).

    Same contract as SmallUNet: RGB in [0, 1] B×3×120×160 in, logits B×1×120×160 out.
    """

    def __init__(self, encoder="resnet34", pretrained=True):
        super().__init__()
        import segmentation_models_pytorch as smp     # only needed for this model
        self.net = smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                            in_channels=3, classes=1)
        # The pretrained filters expect ImageNet-normalised input; buffers move with .to(device) and are saved.
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @property
    def encoder(self):                           # used by train.py to give it its own (lower) LR
        return self.net.encoder

    def forward(self, x):
        h = x.shape[-2]
        x = (x - self.mean) / self.std
        x = F.pad(x, (0, 0, 0, (-h) % 32), mode="replicate")      # ResNet downsamples 32× → 120 padded to 128
        return self.net(x)[..., :h, :]


def build_model(train_cfg, pretrained=True):
    """train.model: "small_unet" or "unet_<encoder>", e.g. "unet_resnet34".

    pretrained=False skips the ImageNet download when the weights come from a checkpoint anyway.
    """
    name = train_cfg.get("model", "small_unet")    # runs saved before this option existed were small_unet
    if name == "small_unet":
        return SmallUNet(base=train_cfg["model_base"])
    if name.startswith("unet_"):
        return PretrainedUNet(encoder=name.removeprefix("unet_"), pretrained=pretrained)
    raise ValueError(f"unknown train.model '{name}' (use small_unet or unet_<encoder>, e.g. unet_resnet34)")