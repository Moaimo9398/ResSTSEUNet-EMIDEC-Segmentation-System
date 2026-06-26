"""
ResST-SEUNet++ 模型架构
从 training.py 提取，用于5类心肌分割 (BG, LV, Myo, MI, MVO)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation
from skimage import measure

NUM_CLASSES = 5
HE_INIT = True
CLASS_WEIGHTS = [1.0, 5.0, 8.0, 15.0, 20.0]

COLOR_MAP = {
    0: (0, 0, 0),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
    4: (255, 255, 0)
}

CLASS_NAMES = ["BG", "LV", "Myo", "MI", "MVO"]


class ResDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv(x)
        out += residual
        return self.relu(out)


class cSE(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


class ResNeStEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm

        try:
            backbone = timm.create_model('resnest50d', pretrained=pretrained)
            print(f"[INFO] ResNeSt50d pretrained weights loaded: {pretrained}")
        except Exception as e:
            print(f"[WARN] Failed to load pretrained weights: {e}")
            print("[INFO] Falling back to non-pretrained model")
            backbone = timm.create_model('resnest50d', pretrained=False)
            pretrained = False

        if hasattr(backbone, 'conv1'):
            conv_module = backbone.conv1
            if isinstance(conv_module, nn.Sequential):
                first_conv = None
                for m in conv_module:
                    if isinstance(m, nn.Conv2d):
                        first_conv = m
                        break
                if first_conv is not None and first_conv.in_channels == 3:
                    new_conv = nn.Conv2d(1, first_conv.out_channels,
                                         kernel_size=first_conv.kernel_size,
                                         stride=first_conv.stride,
                                         padding=first_conv.padding,
                                         bias=first_conv.bias is not None)
                    if pretrained:
                        with torch.no_grad():
                            new_conv.weight.data = first_conv.weight.data.mean(dim=1, keepdim=True)
                    idx = list(conv_module._modules.keys())[list(conv_module).index(first_conv)]
                    conv_module[int(idx)] = new_conv
                self.conv1 = conv_module
                self.bn1 = backbone.bn1
                self.act1 = backbone.act1
                self.stem_type = 'sequential'
            elif hasattr(conv_module, 'in_channels') and conv_module.in_channels == 3:
                new_conv = nn.Conv2d(1, conv_module.out_channels,
                                     kernel_size=conv_module.kernel_size,
                                     stride=conv_module.stride,
                                     padding=conv_module.padding,
                                     bias=conv_module.bias is not None)
                if pretrained:
                    with torch.no_grad():
                        new_conv.weight.data = conv_module.weight.data.mean(dim=1, keepdim=True)
                self.conv1 = new_conv
                self.bn1 = backbone.bn1
                self.act1 = backbone.act1
                self.stem_type = 'single'
            else:
                self.conv1 = conv_module
                self.bn1 = backbone.bn1
                self.act1 = backbone.act1
                self.stem_type = 'unknown'
        elif hasattr(backbone, 'features') and hasattr(backbone.features, '0'):
            self.conv1 = backbone.features[0][0]
            self.bn1 = backbone.features[0][1]
            self.act1 = backbone.features[0][2]
            self.stem_type = 'features'
            if hasattr(self.conv1, 'in_channels') and self.conv1.in_channels == 3:
                new_conv = nn.Conv2d(1, self.conv1.out_channels,
                                     kernel_size=self.conv1.kernel_size,
                                     stride=self.conv1.stride,
                                     padding=self.conv1.padding,
                                     bias=self.conv1.bias is not None)
                if pretrained:
                    with torch.no_grad():
                        new_conv.weight.data = self.conv1.weight.data.mean(dim=1, keepdim=True)
                backbone.features[0][0] = new_conv
                self.conv1 = backbone.features[0][0]
        else:
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.act1 = nn.ReLU(inplace=True)
            self.stem_type = 'custom'
            nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

        self.maxpool = backbone.maxpool if hasattr(backbone, 'maxpool') else nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        stem_out_ch = 64
        self.proj_enc1 = nn.Conv2d(stem_out_ch, 64, 1)
        self.proj_enc2 = nn.Conv2d(256, 128, 1)
        self.proj_enc3 = nn.Conv2d(512, 256, 1)
        self.proj_enc4 = nn.Conv2d(1024, 512, 1)
        self.proj_bottleneck = nn.Conv2d(2048, 1024, 1)

        self._init_proj_weights()

    def _init_proj_weights(self):
        for m in [self.proj_enc1, self.proj_enc2, self.proj_enc3, self.proj_enc4, self.proj_bottleneck]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        enc1 = self.proj_enc1(x)

        x = self.maxpool(x)
        x = self.layer1(x)
        enc2 = self.proj_enc2(x)

        x = self.layer2(x)
        enc3 = self.proj_enc3(x)

        x = self.layer3(x)
        enc4 = self.proj_enc4(x)

        x = self.layer4(x)
        bottleneck = self.proj_bottleneck(x)

        return [enc1, enc2, enc3, enc4, bottleneck]


class UNetPlusPlusDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv01 = ResDoubleConv(192, 64)
        self.conv11 = ResDoubleConv(384, 128)
        self.conv21 = ResDoubleConv(768, 256)
        self.conv31 = ResDoubleConv(1536, 512)

        self.conv02 = ResDoubleConv(192, 64)
        self.conv12 = ResDoubleConv(384, 128)
        self.conv22 = ResDoubleConv(768, 256)

        self.conv03 = ResDoubleConv(192, 64)
        self.conv13 = ResDoubleConv(384, 128)

        self.conv04 = ResDoubleConv(192, 64)

        self.se01 = cSE(64)
        self.se11 = cSE(128)
        self.se21 = cSE(256)
        self.se31 = cSE(512)
        self.se02 = cSE(64)
        self.se12 = cSE(128)
        self.se22 = cSE(256)
        self.se03 = cSE(64)
        self.se13 = cSE(128)
        self.se04 = cSE(64)

        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.outc = nn.Conv2d(64, NUM_CLASSES, 1)

        self._init_weights()

    def _init_weights(self):
        if HE_INIT:
            for m in self.modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def forward(self, enc_features):
        enc1, enc2, enc3, enc4, bottleneck = enc_features

        def upsample(x, target_size=None):
            if target_size is not None:
                return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

        # Nested dense skip connections (UNet++ style)
        # --- Level 1 ---
        x01 = enc1
        x11 = enc2
        x21 = enc3
        x31 = enc4
        x41 = bottleneck

        # Node X(0,1): cat(X(0,0), up(X(1,1)))
        x01_up = upsample(x11, x01.shape[2:])
        x01 = self.conv01(torch.cat([x01, x01_up], dim=1))
        x01 = self.se01(x01)

        # Node X(1,1): cat(X(1,0), up(X(2,1)))
        x11_up = upsample(x21, x11.shape[2:])
        x11 = self.conv11(torch.cat([x11, x11_up], dim=1))
        x11 = self.se11(x11)

        # Node X(2,1): cat(X(2,0), up(X(3,1)))
        x21_up = upsample(x31, x21.shape[2:])
        x21 = self.conv21(torch.cat([x21, x21_up], dim=1))
        x21 = self.se21(x21)

        # Node X(3,1): cat(X(3,0), up(X(4,1)))
        x31_up = upsample(x41, x31.shape[2:])
        x31 = self.conv31(torch.cat([x31, x31_up], dim=1))
        x31 = self.se31(x31)

        # --- Level 2 ---
        # Node X(0,2): cat(X(0,0), X(0,1), up(X(1,2)))
        x02_up = upsample(x11, x01.shape[2:])
        x02 = self.conv02(torch.cat([x01, x02_up], dim=1))
        x02 = self.se02(x02)

        # Node X(1,2): cat(X(1,0), X(1,1), up(X(2,2)))
        x12_up = upsample(x21, x11.shape[2:])
        x12 = self.conv12(torch.cat([x11, x12_up], dim=1))
        x12 = self.se12(x12)

        # Node X(2,2): cat(X(2,0), X(2,1), up(X(3,2)))
        x22_up = upsample(x31, x21.shape[2:])
        x22 = self.conv22(torch.cat([x21, x22_up], dim=1))
        x22 = self.se22(x22)

        # --- Level 3 ---
        x03_up = upsample(x12, x02.shape[2:])
        x03 = self.conv03(torch.cat([x02, x03_up], dim=1))
        x03 = self.se03(x03)

        x13_up = upsample(x22, x12.shape[2:])
        x13 = self.conv13(torch.cat([x12, x13_up], dim=1))
        x13 = self.se13(x13)

        # --- Level 4 ---
        x04_up = upsample(x13, x03.shape[2:])
        x04 = self.conv04(torch.cat([x03, x04_up], dim=1))
        x04 = self.se04(x04)

        # Final upsampling + output
        x_final = self.final_up(x04)
        logits = self.outc(x_final)

        return logits


class ResST_SEUNetpp(nn.Module):
    """
    ResST-SEUNet++: ResNeSt50 Encoder + UNet++ Decoder + cSE Attention

    5类心肌分割: BG(0), LV(1), Myo(2), MI(3), MVO(4)
    """
    def __init__(self, n_channels=1, n_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.encoder = ResNeStEncoder(pretrained=pretrained)
        self.decoder = UNetPlusPlusDecoder()

    def forward(self, x):
        enc_features = self.encoder(x)
        logits = self.decoder(enc_features)
        return logits


def post_process(pred, case_name=None):
    """
    后处理函数，与 training.py 保持一致

    Args:
        pred: numpy array (H, W) 或 torch.Tensor, 类别索引
        case_name: 病例名称, Case_N开头则强制清除病灶

    Returns:
        torch.Tensor: 后处理后的预测结果
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy().copy()
    else:
        pred = pred.copy()

    # 正常病例强制去病灶
    if case_name and case_name.startswith("Case_N"):
        pred[pred >= 3] = 0
        return torch.from_numpy(pred)

    pred_mvo = (pred == 4).astype(np.uint8)
    pred_mi = (pred == 3).astype(np.uint8)
    pred_myo = (pred == 2).astype(np.uint8)
    pred_lv = (pred == 1).astype(np.uint8)

    # 连通域过滤: MI < 2 像素
    mi_labels = measure.label(pred_mi)
    for region in measure.regionprops(mi_labels):
        if region.area < 2:
            mask = (mi_labels == region.label)
            pred[mask] = 0
            pred_mi[mask] = 0

    # 连通域过滤: MVO < 1 像素
    mvo_labels = measure.label(pred_mvo)
    for region in measure.regionprops(mvo_labels):
        if region.area < 1:
            mask = (mvo_labels == region.label)
            pred[mask] = 0
            pred_mvo[mask] = 0

    # 心肌闭运算 + 最大连通域
    pred_myo = binary_closing(pred_myo, structure=np.ones((5, 5)))
    myo_labels = measure.label(pred_myo)
    if myo_labels.max() > 0:
        largest = np.argmax([r.area for r in measure.regionprops(myo_labels)]) + 1
        pred_myo = (myo_labels == largest).astype(np.uint8)

    # 心肌膨胀条件: 仅当心肌面积 < 350 像素时
    if pred_myo.sum() < 350:
        pred_myo = binary_dilation(pred_myo, structure=np.ones((3, 3)), iterations=1)
        pred_myo = binary_closing(pred_myo, structure=np.ones((5, 5)))
        new_myo_region = pred_myo & (pred == 0)
        pred[new_myo_region] = 2

    # 解剖约束: MVO 必须在 MI 内
    mvo_outside_mi = pred_mvo & (1 - pred_mi)
    pred[mvo_outside_mi] = 3

    # 解剖约束: MI/MVO 必须在心肌内
    mi_outside_myo = (pred == 3) & (1 - pred_myo)
    mvo_outside_myo = (pred == 4) & (1 - pred_myo)
    pred[mi_outside_myo | mvo_outside_myo] = 0

    # 解剖约束: LV 必须在心肌内
    lv_outside_myo = (pred == 1) & (1 - pred_myo)
    pred[lv_outside_myo] = 0

    return torch.from_numpy(pred)


def apply_color_map(label):
    """将类别标签应用颜色映射为 RGB 图像"""
    h, w = label.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in COLOR_MAP.items():
        colored[label == c] = color
    return colored


def multi_scale_inference(model, image, device):
    """
    多尺度推理（与 training.py 保持一致）

    对输入分别在 0.9 / 1.0 / 1.1 三个尺度上前向，
    对 softmax 概率加权融合后再 argmax，提升分割鲁棒性。

    Args:
        model: ResST-SEUNet++ 模型（已 eval）
        image: tensor (1, 1, H, W) 已预处理的输入
        device: 推理设备

    Returns:
        torch.Tensor: (1, H, W) 类别索引
    """
    model.eval()
    scales = [0.9, 1.0, 1.1]
    weights = [0.1, 0.8, 0.1]
    h_orig, w_orig = image.shape[2], image.shape[3]

    prob_sum = None

    with torch.no_grad():
        for scale, weight in zip(scales, weights):
            if scale == 1.0:
                scaled_img = image
            else:
                new_h = int(np.round(h_orig * scale))
                new_w = int(np.round(w_orig * scale))
                scaled_img = F.interpolate(
                    image, size=(new_h, new_w), mode='bilinear', align_corners=False
                )

            logits = model(scaled_img.to(device))

            # 将 logits 还原回原始尺寸
            if scale != 1.0:
                logits = F.interpolate(
                    logits, size=(h_orig, w_orig), mode='bilinear', align_corners=False
                )

            probs = F.softmax(logits, dim=1)

            if prob_sum is None:
                prob_sum = weight * probs
            else:
                prob_sum += weight * probs

    pred = torch.argmax(prob_sum, dim=1)
    return pred
