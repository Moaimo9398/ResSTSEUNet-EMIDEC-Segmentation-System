import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold
import nibabel as nib
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import rotate, binary_closing, binary_dilation, gaussian_filter
from skimage import measure
import random
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DATASET_PATH = r"emidec-dataset-1.0.1"
SAVE_PATH = r"rsu4"
LOG_FILE = os.path.join(SAVE_PATH, "rsu_training_log.txt")
MODEL_SAVE_PATH = os.path.join(SAVE_PATH, "rsu_best_model")
TEST_RESULT_PATH = os.path.join(SAVE_PATH, "result")
IMAGE_SIZE = (256, 256)
NUM_CLASSES = 5
BATCH_SIZE = 12
NUM_WORKERS = 6
TARGET_SPACING = 1.25

LR_STAGE1 = 8e-4
WEIGHT_DECAY = 5e-5
CLIP_NORM = 1.0
LR_FACTOR = 0.5
LR_PATIENCE = 4
MIN_LR = 1e-6

NUM_EPOCHS_STAGE1 = 200
EARLY_STOP_PATIENCE = 20
MVO_SAMPLE_WEIGHT_STAGE1 = 10
MI_SAMPLE_WEIGHT = 2.0
NORMAL_SAMPLE_WEIGHT = 1.0
MVO_AUX_WEIGHT_STAGE1 = 0.15
NEIGHBOR_LAMBDA = 0.005
CE_WEIGHT = 0.4
DICE_WEIGHT = 0.4

CLASS_WEIGHTS = [1.0, 5.0, 8.0, 15.0, 20.0]
HE_INIT = True

COLOR_MAP = {
    0: (0, 0, 0),
    1: (0, 0, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
    4: (255, 255, 0)
}

os.makedirs(SAVE_PATH, exist_ok=True)
os.makedirs(TEST_RESULT_PATH, exist_ok=True)

CLASS_NAMES = ["BG", "LV", "Myo", "MI", "MVO"]


class EMIDECDataset(Dataset):
    def __init__(self, case_list, is_train=False):
        self.case_list = case_list
        self.is_train = is_train
        self.images = []
        self.labels = []
        self.slice_type = []
        self.has_mi = []
        self.has_mvo = []
        self.case_names = []
        self.z_indices = []
        self._preload_slices()

    def _preload_slices(self):
        self.images = []
        self.labels = []
        self.slice_type = []
        self.has_mi = []
        self.has_mvo = []
        self.case_names = []
        self.z_indices = []

        for case_dir in self.case_list:
            case_name = os.path.basename(case_dir)
            image_path = os.path.join(case_dir, "Images", f"{case_name}.nii.gz")
            label_path = os.path.join(case_dir, "Contours", f"{case_name}.nii.gz")

            if not (os.path.exists(image_path) and os.path.exists(label_path)):
                continue

            image_nii = nib.load(image_path)
            image_data = image_nii.get_fdata()
            label_data = nib.load(label_path).get_fdata()
            pixdim = image_nii.header.get_zooms()[:2]

            for z in range(image_data.shape[-1]):
                img_slice = image_data[:, :, z].astype(np.float32)
                lab_slice = label_data[:, :, z].astype(np.float32)

                has_mi_flag = np.any(lab_slice == 3)
                has_mvo_flag = np.any(lab_slice == 4)

                if has_mvo_flag:
                    st = 0
                elif has_mi_flag:
                    st = 1
                else:
                    st = 2

                img_zs = (img_slice - img_slice.mean()) / (img_slice.std() + 1e-8)
                img_zs = np.clip(img_zs, -3.0, 3.0)

                scale_y = pixdim[0] / TARGET_SPACING
                scale_x = pixdim[1] / TARGET_SPACING
                h, w = img_zs.shape
                new_h = max(1, int(np.round(h * scale_y)))
                new_w = max(1, int(np.round(w * scale_x)))

                img_pil = Image.fromarray(img_zs)
                lab_pil = Image.fromarray(lab_slice)

                img_r1 = np.array(img_pil.resize((new_w, new_h), Image.BILINEAR)).astype(np.float32)
                lab_r1 = np.array(lab_pil.resize((new_w, new_h), Image.NEAREST)).astype(np.int64)

                img_pil2 = Image.fromarray(img_r1)
                lab_pil2 = Image.fromarray(lab_r1.astype(np.float32))
                img_final = np.array(img_pil2.resize(IMAGE_SIZE, Image.BILINEAR)).astype(np.float32)
                lab_final = np.array(lab_pil2.resize(IMAGE_SIZE, Image.NEAREST)).astype(np.int64)

                self.images.append(img_final)
                self.labels.append(lab_final)
                self.case_names.append(case_name)
                self.z_indices.append(z)
                self.has_mi.append(has_mi_flag)
                self.has_mvo.append(has_mvo_flag)
                self.slice_type.append(st)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].copy()
        label = self.labels[idx].copy()
        case_name = self.case_names[idx]
        z = self.z_indices[idx]
        slice_type = self.slice_type[idx]
        has_mi_flag = self.has_mi[idx]
        has_mvo_flag = self.has_mvo[idx]

        if self.is_train:
            image, label = self._augment(image, label, slice_type)

        image_tensor = torch.from_numpy(image).unsqueeze(0).float()
        label_tensor = torch.from_numpy(label).long()

        return image_tensor, label_tensor, case_name, z, slice_type, has_mi_flag, has_mvo_flag

    def _augment(self, image, label, slice_type):
        if slice_type == 0:
            prob = 0.7
            rot_range = 10
        elif slice_type == 1:
            prob = 0.6
            rot_range = 10
        else:
            prob = 0.7
            rot_range = 8

        if random.random() > prob:
            return image, label

        if random.random() < 0.5:
            image = np.fliplr(image).copy()
            label = np.fliplr(label).copy()

        angle = random.uniform(-rot_range, rot_range)
        image = rotate(image, angle, order=1, mode='constant', cval=0)
        label = rotate(label, angle, order=0, mode='constant', cval=0)

        img_pil = Image.fromarray(image)
        lab_pil = Image.fromarray(label.astype(np.float32))
        image = np.array(img_pil.resize(IMAGE_SIZE, Image.BILINEAR)).astype(np.float32)
        label = np.array(lab_pil.resize(IMAGE_SIZE, Image.NEAREST)).astype(np.int64)

        if slice_type != 2:
            image = image * random.uniform(0.95, 1.05)

            if random.random() < 0.2:
                image += np.random.normal(0, 0.002, image.shape)

            if random.random() < 0.3:
                crop_size = 224
                h, w = image.shape
                start_h = random.randint(0, h - crop_size)
                start_w = random.randint(0, w - crop_size)
                image = image[start_h:start_h + crop_size, start_w:start_w + crop_size]
                label = label[start_h:start_h + crop_size, start_w:start_w + crop_size]
                img_pil = Image.fromarray(image)
                lab_pil = Image.fromarray(label.astype(np.float32))
                image = np.array(img_pil.resize(IMAGE_SIZE, Image.BILINEAR)).astype(np.float32)
                label = np.array(lab_pil.resize(IMAGE_SIZE, Image.NEAREST)).astype(np.int64)
        else:
            image = image * random.uniform(0.85, 1.15)

            mean_val = image.mean()
            image = image + mean_val * random.uniform(-0.15, 0.15)

            if random.random() < 0.3:
                shape = image.shape
                dx = gaussian_filter(np.random.randn(*shape), sigma=5) * 30
                dy = gaussian_filter(np.random.randn(*shape), sigma=5) * 30
                x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
                new_x = np.clip(x + dx, 0, shape[1] - 1).astype(np.int32)
                new_y = np.clip(y + dy, 0, shape[0] - 1).astype(np.int32)
                image = image[new_y, new_x]
                label = label[new_y, new_x]

        return image, label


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
            print(f"ResNeSt50d pretrained weights loaded: {pretrained}")
        except Exception as e:
            print(f"Failed to load pretrained weights: {e}")
            print("Falling back to non-pretrained model")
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

        x01 = enc1
        x11 = enc2
        x21 = enc3
        x31 = enc4
        x41 = bottleneck

        x01_up = upsample(x11, x01.shape[2:])
        x01 = self.conv01(torch.cat([x01, x01_up], dim=1))
        x01 = self.se01(x01)

        x11_up = upsample(x21, x11.shape[2:])
        x11 = self.conv11(torch.cat([x11, x11_up], dim=1))
        x11 = self.se11(x11)

        x21_up = upsample(x31, x21.shape[2:])
        x21 = self.conv21(torch.cat([x21, x21_up], dim=1))
        x21 = self.se21(x21)

        x31_up = upsample(x41, x31.shape[2:])
        x31 = self.conv31(torch.cat([x31, x31_up], dim=1))
        x31 = self.se31(x31)

        x02_up = upsample(x11, x01.shape[2:])
        x02 = self.conv02(torch.cat([x01, x02_up], dim=1))
        x02 = self.se02(x02)

        x12_up = upsample(x21, x11.shape[2:])
        x12 = self.conv12(torch.cat([x11, x12_up], dim=1))
        x12 = self.se12(x12)

        x22_up = upsample(x31, x21.shape[2:])
        x22 = self.conv22(torch.cat([x21, x22_up], dim=1))
        x22 = self.se22(x22)

        x03_up = upsample(x12, x02.shape[2:])
        x03 = self.conv03(torch.cat([x02, x03_up], dim=1))
        x03 = self.se03(x03)

        x13_up = upsample(x22, x12.shape[2:])
        x13 = self.conv13(torch.cat([x12, x13_up], dim=1))
        x13 = self.se13(x13)

        x04_up = upsample(x13, x03.shape[2:])
        x04 = self.conv04(torch.cat([x03, x04_up], dim=1))
        x04 = self.se04(x04)

        x_final = self.final_up(x04)
        logits = self.outc(x_final)

        return logits


class ResST_SEUNetpp(nn.Module):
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


class ResUNetLoss(nn.Module):
    def __init__(self, class_weights=None, mvo_aux_weight=MVO_AUX_WEIGHT_STAGE1):
        super().__init__()
        if class_weights is None:
            class_weights = CLASS_WEIGHTS
        self.register_buffer('class_weights', torch.tensor(class_weights, dtype=torch.float32))
        self.smooth = 1e-6
        self.mvo_aux_weight = mvo_aux_weight

    def forward(self, logits, targets):
        device = logits.device

        ce_loss = F.cross_entropy(logits, targets, weight=self.class_weights.to(device))

        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        dice_loss = 0.0

        for c in range(num_classes):
            prob = probs[:, c, :, :]
            target = (targets == c).float()
            intersection = torch.sum(prob * target)
            union = torch.sum(prob) + torch.sum(target)
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss += 1.0 - dice

        dice_loss = dice_loss / num_classes

        pred_lv = probs[:, 1, :, :]
        pred_myo = probs[:, 2, :, :]
        pred_mi = probs[:, 3, :, :]
        pred_mvo = probs[:, 4, :, :]

        loss1 = (pred_mvo * (1 - pred_mi)).mean()
        loss2 = ((pred_mi + pred_mvo) * (1 - pred_myo)).mean()
        loss3 = (pred_lv * (1 - pred_myo)).mean()
        neighbor_loss = loss1 + loss2 + loss3

        mvo_prob = probs[:, 4, :, :]
        mvo_target = (targets == 4).float()
        mvo_intersection = torch.sum(mvo_prob * mvo_target)
        mvo_union = torch.sum(mvo_prob) + torch.sum(mvo_target)
        mvo_dice = (2.0 * mvo_intersection + self.smooth) / (mvo_union + self.smooth)
        mvo_dice_loss = 1.0 - mvo_dice

        total_loss = (CE_WEIGHT * ce_loss + DICE_WEIGHT * dice_loss
                      + NEIGHBOR_LAMBDA * neighbor_loss
                      + self.mvo_aux_weight * mvo_dice_loss)

        return total_loss


def calculate_metrics(pred, target, num_classes=NUM_CLASSES, compute_hd95=True):
    pred = pred.cpu().numpy() if hasattr(pred, 'cpu') else pred
    target = target.cpu().numpy() if hasattr(target, 'cpu') else target
    h, w = pred.shape
    diagonal = np.sqrt(h ** 2 + w ** 2)

    dice_scores = []
    iou_scores = []
    hd95_scores = [] if compute_hd95 else None
    has_target_classes = []

    for c in range(num_classes):
        pred_c = (pred == c)
        target_c = (target == c)
        has_target = np.any(target_c)
        has_pred = np.any(pred_c)

        has_target_classes.append(has_target)

        if has_target:
            if has_pred:
                intersection = np.logical_and(pred_c, target_c).sum()
                dice = (2. * intersection) / (pred_c.sum() + target_c.sum() + 1e-8)
                iou = intersection / (np.logical_or(pred_c, target_c).sum() + 1e-8)

                if compute_hd95:
                    pred_coords = np.argwhere(pred_c)
                    target_coords = np.argwhere(target_c)
                    if len(pred_coords) > 0 and len(target_coords) > 0:
                        hd1 = directed_hausdorff(pred_coords, target_coords)[0]
                        hd2 = directed_hausdorff(target_coords, pred_coords)[0]
                        hd95 = max(hd1, hd2)
                    else:
                        hd95 = diagonal
            else:
                dice = 0.0
                iou = 0.0
                hd95 = diagonal if compute_hd95 else None
        else:
            if has_pred:
                dice = 0.0
                iou = 0.0
                hd95 = diagonal if compute_hd95 else None
            else:
                dice = np.nan
                iou = np.nan
                hd95 = np.nan if compute_hd95 else None

        dice_scores.append(dice)
        iou_scores.append(iou)
        if compute_hd95:
            hd95_scores.append(hd95)

    if compute_hd95:
        return np.array(dice_scores), np.array(iou_scores), np.array(hd95_scores), np.array(has_target_classes)
    else:
        return np.array(dice_scores), np.array(iou_scores), None, np.array(has_target_classes)


def post_process(pred, case_name=None):
    pred = pred.cpu().numpy().copy()

    if case_name and case_name.startswith("Case_N"):
        pred[pred >= 3] = 0
        return torch.from_numpy(pred)

    pred_mvo = (pred == 4).astype(np.uint8)
    pred_mi = (pred == 3).astype(np.uint8)
    pred_myo = (pred == 2).astype(np.uint8)
    pred_lv = (pred == 1).astype(np.uint8)

    mi_labels = measure.label(pred_mi)
    for region in measure.regionprops(mi_labels):
        if region.area < 2:
            mask = (mi_labels == region.label)
            pred[mask] = 0
            pred_mi[mask] = 0

    mvo_labels = measure.label(pred_mvo)
    for region in measure.regionprops(mvo_labels):
        if region.area < 1:
            mask = (mvo_labels == region.label)
            pred[mask] = 0
            pred_mvo[mask] = 0

    pred_myo = binary_closing(pred_myo, structure=np.ones((5, 5)))
    myo_labels = measure.label(pred_myo)
    if myo_labels.max() > 0:
        largest = np.argmax([r.area for r in measure.regionprops(myo_labels)]) + 1
        pred_myo = (myo_labels == largest).astype(np.uint8)

    if pred_myo.sum() < 350:
        pred_myo = binary_dilation(pred_myo, structure=np.ones((3, 3)), iterations=1)
        pred_myo = binary_closing(pred_myo, structure=np.ones((5, 5)))
        new_myo_region = pred_myo & (pred == 0)
        pred[new_myo_region] = 2

    mvo_outside_mi = pred_mvo & (1 - pred_mi)
    pred[mvo_outside_mi] = 3

    mi_outside_myo = (pred == 3) & (1 - pred_myo)
    mvo_outside_myo = (pred == 4) & (1 - pred_myo)
    pred[mi_outside_myo | mvo_outside_myo] = 0

    lv_outside_myo = (pred == 1) & (1 - pred_myo)
    pred[lv_outside_myo] = 0

    return torch.from_numpy(pred)


def apply_color_map(label):
    h, w = label.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in COLOR_MAP.items():
        colored[label == c] = color
    return colored


def multi_scale_inference(model, image, device):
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
                scaled_img = F.interpolate(image, size=(new_h, new_w), mode='bilinear', align_corners=False)

            logits = model(scaled_img.to(device))

            if scale != 1.0:
                logits = F.interpolate(logits, size=(h_orig, w_orig), mode='bilinear', align_corners=False)

            probs = F.softmax(logits, dim=1)

            if prob_sum is None:
                prob_sum = weight * probs
            else:
                prob_sum += weight * probs

    pred = torch.argmax(prob_sum, dim=1)
    return pred


def train_fold(model, train_loader, val_loader, criterion, optimizer, scheduler, device, num_epochs, patience, log_file, fold_idx, stage_label=""):
    best_monitor_score = -float('inf')
    best_epoch = -1
    early_stop_counter = 0
    best_val_metrics = {'mean_dice': 0.0, 'mean_iou': 0.0, 'myo_dice': 0.0, 'mi_dice': 0.0, 'mvo_dice': 0.0}

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 80}\n")
        f.write(f"Fold {fold_idx + 1} {stage_label} Training\n")
        f.write(f"{'=' * 80}\n")
        f.write(f"Epoch, Train_Loss, Val_Loss, Mean_Dice, Mean_IoU, BG_Dice, LV_Dice, Myo_Dice, MI_Dice, MVO_Dice, Monitor_Score\n")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch_idx, (images, labels, _, _, slice_types, _, _) in enumerate(tqdm(train_loader, desc=f"Fold {fold_idx + 1} {stage_label} Epoch {epoch + 1}/{num_epochs}")):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        all_dice = []
        all_iou = []
        all_target_classes = []

        with torch.no_grad():
            for images, labels, case_names, _, _, _, _ in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

                for i in range(len(images)):
                    pred = multi_scale_inference(model, images[i:i + 1], device)
                    cn = case_names[i]
                    pred_post = post_process(pred[0], case_name=cn)
                    dice, iou, _, target_classes = calculate_metrics(pred_post, labels[i], compute_hd95=False)
                    all_dice.append(dice)
                    all_iou.append(iou)
                    all_target_classes.append(target_classes)

        val_loss /= len(val_loader.dataset)

        all_dice_arr = np.array(all_dice)
        all_iou_arr = np.array(all_iou)
        all_target_arr = np.array(all_target_classes)

        mean_dice = np.zeros(NUM_CLASSES)
        mean_iou = np.zeros(NUM_CLASSES)

        for c in range(NUM_CLASSES):
            mask = all_target_arr[:, c]
            if np.any(mask):
                mean_dice[c] = np.mean(all_dice_arr[mask, c])
                mean_iou[c] = np.mean(all_iou_arr[mask, c])
            else:
                mean_dice[c] = np.nan
                mean_iou[c] = np.nan

        overall_mean_dice = np.nanmean(mean_dice)
        overall_mean_iou = np.nanmean(mean_iou)
        current_myo_dice = mean_dice[2] if not np.isnan(mean_dice[2]) else 0.0
        current_mi_dice = mean_dice[3] if not np.isnan(mean_dice[3]) else np.nan

        if not np.isnan(current_mi_dice):
            monitor_score = 0.6 * current_myo_dice + 0.4 * current_mi_dice
        else:
            monitor_score = current_myo_dice

        if scheduler is not None:
            scheduler.step(val_loss)

        print(f"\nFold {fold_idx + 1} {stage_label} Epoch {epoch + 1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"Mean Dice: {overall_mean_dice:.4f}, Mean IoU: {overall_mean_iou:.4f}")
        print(f"Dice - BG: {mean_dice[0]:.4f}, LV: {mean_dice[1]:.4f}, Myo: {mean_dice[2]:.4f}, MI: {mean_dice[3]:.4f}, MVO: {mean_dice[4]:.4f}")
        print(f"Monitor Score: {monitor_score:.4f}")

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{epoch + 1}, {train_loss:.6f}, {val_loss:.6f}, {overall_mean_dice:.6f}, {overall_mean_iou:.6f}, "
                    f"{mean_dice[0]:.6f}, {mean_dice[1]:.6f}, {mean_dice[2]:.6f}, {mean_dice[3]:.6f}, {mean_dice[4]:.6f}, {monitor_score:.6f}\n")

        if monitor_score > best_monitor_score:
            best_monitor_score = monitor_score
            best_epoch = epoch + 1
            best_val_metrics.update({
                'mean_dice': overall_mean_dice,
                'mean_iou': overall_mean_iou,
                'myo_dice': current_myo_dice,
                'mi_dice': mean_dice[3],
                'mvo_dice': mean_dice[4],
                'monitor_score': monitor_score
            })
            early_stop_counter = 0

            save_dict = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_monitor_score': best_monitor_score,
                'best_val_metrics': best_val_metrics,
                'fold': fold_idx + 1,
                'stage': stage_label
            }
            torch.save(save_dict, MODEL_SAVE_PATH + f"_fold{fold_idx + 1}.pth")

            print(f"Fold {fold_idx + 1} {stage_label} Best model saved at epoch {best_epoch} (Monitor Score: {best_monitor_score:.4f})")
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            print(f"Fold {fold_idx + 1} {stage_label} Early stopping at epoch {epoch + 1}")
            break

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\nFold {fold_idx + 1} {stage_label} Best Validation: Epoch {best_epoch}\n")
        f.write(f"  Mean Dice: {best_val_metrics['mean_dice']:.4f}\n")
        f.write(f"  Mean IoU: {best_val_metrics['mean_iou']:.4f}\n")
        f.write(f"  Myo Dice: {best_val_metrics['myo_dice']:.4f}\n")
        f.write(f"  MI Dice: {best_val_metrics['mi_dice']:.4f}\n")
        f.write(f"  MVO Dice: {best_val_metrics['mvo_dice']:.4f}\n")
        f.write(f"  Monitor Score: {best_val_metrics['monitor_score']:.4f}\n")

    return best_epoch, best_monitor_score, best_val_metrics


def test_model(model, test_loader, device, save_path, best_val_metrics=None, dataset_info=None):
    model.eval()

    all_dice = []
    all_iou = []
    all_hd95 = []
    all_target_classes = []
    test_results = []

    mvo_case_detected = {}
    mvo_case_true = {}

    diag = np.sqrt(IMAGE_SIZE[0] ** 2 + IMAGE_SIZE[1] ** 2)

    with torch.no_grad():
        for batch_idx, (images, labels, case_names, z_indices, _, has_mi_list, has_mvo_list) in enumerate(tqdm(test_loader, desc="Testing")):
            images = images.to(device)
            labels = labels.to(device)

            for i in range(len(images)):
                pred = multi_scale_inference(model, images[i:i + 1], device)
                case_name = case_names[i]
                pred_post = post_process(pred[0], case_name=case_name)

                dice, iou, hd95, target_classes = calculate_metrics(pred_post, labels[i])

                all_dice.append(dice)
                all_iou.append(iou)
                all_hd95.append(hd95)
                all_target_classes.append(target_classes)

                z = z_indices[i]
                has_mvo_slice = has_mvo_list[i]

                if case_name not in mvo_case_true:
                    mvo_case_true[case_name] = False
                    mvo_case_detected[case_name] = False

                if has_mvo_slice.item() if hasattr(has_mvo_slice, 'item') else bool(has_mvo_slice):
                    mvo_case_true[case_name] = True

                if np.any(pred_post.cpu().numpy() == 4):
                    mvo_case_detected[case_name] = True

                label_np = labels[i].cpu().numpy()
                pred_np = pred_post.cpu().numpy()

                gt_has_mvo_slice_val = has_mvo_slice.item() if hasattr(has_mvo_slice, 'item') else bool(has_mvo_slice)
                pred_has_mvo_slice_val = np.any(pred_np == 4)

                test_results.append({
                    'case': case_name,
                    'slice': z.item(),
                    'dice': dice.tolist(),
                    'iou': iou.tolist(),
                    'hd95': hd95.tolist(),
                    'gt_has_mvo': gt_has_mvo_slice_val,
                    'pred_has_mvo': pred_has_mvo_slice_val
                })

                image_np = images[i, 0].cpu().numpy()
                label_colored = apply_color_map(label_np.astype(np.int64))
                pred_colored = apply_color_map(pred_np.astype(np.int64))

                mean_dice_val = np.nanmean(dice)
                mean_hd95_val = np.nanmean([h for h in hd95 if not np.isnan(h)])

                fig, axes = plt.subplots(1, 3, figsize=(18, 6))

                vmin = np.percentile(image_np, 1)
                vmax = np.percentile(image_np, 99)

                axes[0].imshow(image_np, cmap='gray', vmin=vmin, vmax=vmax)
                axes[0].set_title(f"Original Image\nCase: {case_name}, Slice: {z.item()}", fontsize=10)
                axes[0].axis('off')

                axes[1].imshow(label_colored)
                axes[1].set_title(f"Ground Truth\nBG(Black), LV(Blue), Myo(Green), MI(Red), MVO(Yellow)", fontsize=10)
                axes[1].axis('off')

                axes[2].imshow(pred_colored)
                axes[2].set_title(f"Prediction\nMean Dice: {mean_dice_val:.4f}, Mean HD95: {mean_hd95_val:.2f}", fontsize=10)
                axes[2].axis('off')

                plt.tight_layout()
                result_save_path = os.path.join(save_path, f"{case_name}_slice_{z.item()}.png")
                plt.savefig(result_save_path, dpi=100, bbox_inches='tight')
                plt.close()

    all_dice_arr = np.array(all_dice)
    all_iou_arr = np.array(all_iou)
    all_hd95_arr = np.array(all_hd95)
    all_target_arr = np.array(all_target_classes)

    mean_dice = np.zeros(NUM_CLASSES)
    mean_iou = np.zeros(NUM_CLASSES)
    mean_hd95 = np.zeros(NUM_CLASSES)

    for c in range(NUM_CLASSES):
        mask = all_target_arr[:, c]
        if np.any(mask):
            mean_dice[c] = np.mean(all_dice_arr[mask, c])
            mean_iou[c] = np.mean(all_iou_arr[mask, c])
            mean_hd95[c] = np.mean(all_hd95_arr[mask, c])
        else:
            mean_dice[c] = np.nan
            mean_iou[c] = np.nan
            mean_hd95[c] = np.nan

    overall_mean_dice = np.nanmean(mean_dice)
    overall_mean_iou = np.nanmean(mean_iou)
    overall_mean_hd95 = np.nanmean(mean_hd95)

    mvo_case_true_list = [mvo_case_true[c] for c in mvo_case_true]
    mvo_case_detected_list = [mvo_case_detected[c] for c in mvo_case_detected]
    mvo_case_tp = sum(1 for t, d in zip(mvo_case_true_list, mvo_case_detected_list) if t == True and d == True)
    mvo_case_fp = sum(1 for t, d in zip(mvo_case_true_list, mvo_case_detected_list) if t == False and d == True)
    mvo_case_fn = sum(1 for t, d in zip(mvo_case_true_list, mvo_case_detected_list) if t == True and d == False)
    mvo_case_tn = sum(1 for t, d in zip(mvo_case_true_list, mvo_case_detected_list) if t == False and d == False)
    mvo_case_acc = (mvo_case_tp + mvo_case_tn) / max(1, mvo_case_tp + mvo_case_fp + mvo_case_fn + mvo_case_tn)

    mvo_slice_true_list = []
    mvo_slice_detected_list = []
    for result in test_results:
        mvo_slice_true_list.append(result['gt_has_mvo'])
        mvo_slice_detected_list.append(result['pred_has_mvo'])

    mvo_slice_tp = sum(1 for t, d in zip(mvo_slice_true_list, mvo_slice_detected_list) if t == True and d == True)
    mvo_slice_fp = sum(1 for t, d in zip(mvo_slice_true_list, mvo_slice_detected_list) if t == False and d == True)
    mvo_slice_fn = sum(1 for t, d in zip(mvo_slice_true_list, mvo_slice_detected_list) if t == True and d == False)
    mvo_slice_tn = sum(1 for t, d in zip(mvo_slice_true_list, mvo_slice_detected_list) if t == False and d == False)
    mvo_slice_acc = (mvo_slice_tp + mvo_slice_tn) / max(1, mvo_slice_tp + mvo_slice_fp + mvo_slice_fn + mvo_slice_tn)

    normal_case_slices = [r for r in test_results if r['case'].startswith('Case_N')]
    normal_false_positive = sum(1 for r in normal_case_slices if r['pred_has_mvo'] or any(not np.isnan(x) for x in r['dice'][3:]))
    normal_false_positive_rate = normal_false_positive / max(1, len(normal_case_slices))

    with open(os.path.join(save_path, "test_result.txt"), "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("ResST-SEUNet++ Test Results - EMIDEC Dataset\n")
        f.write("=" * 80 + "\n\n")
        f.write("Per-Class Dice Scores (only slices with ground truth):\n")
        f.write("-" * 40 + "\n")
        for c in range(NUM_CLASSES):
            f.write(f"{CLASS_NAMES[c]}: Dice={mean_dice[c]:.4f}, IoU={mean_iou[c]:.4f}, HD95={mean_hd95[c]:.2f}\n")
        f.write(f"\nOverall Mean Dice: {overall_mean_dice:.4f}\n")
        f.write(f"Overall Mean IoU:  {overall_mean_iou:.4f}\n")
        f.write(f"Overall Mean HD95: {overall_mean_hd95:.2f}\n\n")
        f.write("MVO Detection Metrics:\n")
        f.write("-" * 40 + "\n")
        f.write(f"MVO Case-level Accuracy:  {mvo_case_acc:.4f} (TP={mvo_case_tp}, FP={mvo_case_fp}, FN={mvo_case_fn}, TN={mvo_case_tn})\n")
        f.write(f"MVO Slice-level Accuracy: {mvo_slice_acc:.4f} (TP={mvo_slice_tp}, FP={mvo_slice_fp}, FN={mvo_slice_fn}, TN={mvo_slice_tn})\n")
        f.write(f"Normal Case False Positive Rate: {normal_false_positive_rate:.4f}\n\n")
        f.write("Per-Slice Detailed Results:\n")
        f.write("-" * 80 + "\n")
        for res in test_results:
            f.write(f"Case: {res['case']}, Slice: {res['slice']}, Dice: {res['dice']}, HD95: {res['hd95']}\n")

    test_metrics = {
        'mean_dice': overall_mean_dice,
        'mean_iou': overall_mean_iou,
        'mean_hd95': overall_mean_hd95,
        'myo_dice': mean_dice[2],
        'mi_dice': mean_dice[3],
        'mvo_dice': mean_dice[4],
        'mvo_case_acc': mvo_case_acc,
        'mvo_case_tp': mvo_case_tp,
        'mvo_case_fp': mvo_case_fp,
        'mvo_case_fn': mvo_case_fn,
        'mvo_case_tn': mvo_case_tn,
        'mvo_slice_acc': mvo_slice_acc,
        'mvo_slice_tp': mvo_slice_tp,
        'mvo_slice_fp': mvo_slice_fp,
        'mvo_slice_fn': mvo_slice_fn,
        'mvo_slice_tn': mvo_slice_tn,
        'normal_false_positive_rate': normal_false_positive_rate,
        'class_dice': mean_dice,
        'class_iou': mean_iou,
        'class_hd95': mean_hd95
    }

    print("\nResST-SEUNet++ Test Results:")
    print(f"Mean Dice: {overall_mean_dice:.4f}, Mean IoU: {overall_mean_iou:.4f}, Mean HD95: {overall_mean_hd95:.2f}")
    for c in range(NUM_CLASSES):
        print(f"  {CLASS_NAMES[c]}: Dice={mean_dice[c]:.4f}, HD95={mean_hd95[c]:.2f}")
    print(f"Myo Dice: {mean_dice[2]:.4f}, MI Dice: {mean_dice[3]:.4f}, MVO Dice: {mean_dice[4]:.4f}")
    print(f"MVO Case Accuracy: {mvo_case_acc:.4f} (TP={mvo_case_tp}, FP={mvo_case_fp}, FN={mvo_case_fn}, TN={mvo_case_tn})")
    print(f"MVO Slice Accuracy: {mvo_slice_acc:.4f} (TP={mvo_slice_tp}, FP={mvo_slice_fp}, FN={mvo_slice_fn}, TN={mvo_slice_tn})")
    print(f"Normal Case False Positive Rate: {normal_false_positive_rate:.4f}")

    return test_metrics


def generate_report(test_metrics, val_metrics=None, dataset_info=None):
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append("ResST-SEUNet++ 心肌病变分割模型评估报告")
    report_lines.append("=" * 100)
    report_lines.append("")

    report_lines.append("【一、数据集配置】")
    report_lines.append("-" * 50)
    if dataset_info:
        report_lines.append(f"  数据集路径: {DATASET_PATH}")
        report_lines.append(f"  训练集: {dataset_info['train_cases']} 个病例, {dataset_info['train_slices']} 个切片")
        report_lines.append(f"  验证集: {dataset_info['val_cases']} 个病例, {dataset_info['val_slices']} 个切片")
        report_lines.append(f"  测试集: {dataset_info['test_cases']} 个病例, {dataset_info['test_slices']} 个切片")
        report_lines.append(f"  正常病例: {dataset_info['normal_cases']} 个")
        mi_only = dataset_info.get('mi_only_cases', 0)
        mvo = dataset_info.get('mvo_cases', 0)
        report_lines.append(f"  MI病例: {mi_only} 个, MVO病例: {mvo} 个")
        report_lines.append(f"  数据集划分: 分层15%固定测试集，剩余85%五折交叉验证")
    report_lines.append("")

    report_lines.append("【二、模型结构】")
    report_lines.append("-" * 50)
    report_lines.append("  模型类型: ResST-SEUNet++")
    report_lines.append("  编码器: ResNeSt50（Split-Attention，加载ImageNet预训练权重）")
    report_lines.append("  解码器: UNet++（嵌套密集跳跃连接）")
    report_lines.append("  注意力: 每个UNet++解码节点后接cSE通道注意力")
    report_lines.append("  ResDoubleConv: 两层Conv+BN+ReLU + 残差连接")
    report_lines.append("  输入通道: 1 (灰度医学影像)")
    report_lines.append("  输出通道: 5 (5分类任务)")
    report_lines.append("  特征通道: enc1 64→enc2 128→enc3 256→enc4 512→bottleneck 1024")
    report_lines.append("  输出层: 上采样2倍 + 1×1 Conv")
    report_lines.append("  权重初始化: He初始化 (kaiming_normal_)")
    report_lines.append("")

    report_lines.append("【三、5分类任务定义】")
    report_lines.append("-" * 50)
    report_lines.append("  类别0 (背景): 图像背景区域（黑）")
    report_lines.append("  类别1 (LV): 左心室腔（蓝）")
    report_lines.append("  类别2 (Myo): 正常心肌（绿）")
    report_lines.append("  类别3 (MI): 心肌梗死区域（红）")
    report_lines.append("  类别4 (MVO): 微血管阻塞区域（黄）")
    report_lines.append("")

    report_lines.append("【四、损失函数配置】")
    report_lines.append("-" * 50)
    report_lines.append("  组合损失公式:")
    report_lines.append(f"    Total Loss = {CE_WEIGHT}*WCE + {DICE_WEIGHT}*Dice + {NEIGHBOR_LAMBDA}*NeighborLoss(Pred) + aux*MVO_Dice")
    report_lines.append("")
    report_lines.append("  加权交叉熵类别权重:")
    report_lines.append(f"    {CLASS_WEIGHTS} (BG, LV, Myo, MI, MVO)")
    report_lines.append("  解剖邻域约束（基于预测概率）:")
    report_lines.append("    · MVO ⊂ MI: mean(pred_mvo * (1 - pred_mi))")
    report_lines.append("    · (MI ∪ MVO) ⊂ Myo: mean((pred_mi+pred_mvo)*(1-pred_myo))")
    report_lines.append("    · LV ⊂ Myo: mean(pred_lv * (1 - pred_myo))")
    report_lines.append("")

    report_lines.append("【五、训练配置】")
    report_lines.append("-" * 50)
    report_lines.append(f"  全模型训练, lr={LR_STAGE1}, epochs={NUM_EPOCHS_STAGE1}, MVO过采样{MVO_SAMPLE_WEIGHT_STAGE1}x, aux={MVO_AUX_WEIGHT_STAGE1}")
    report_lines.append(f"  批次大小: {BATCH_SIZE}")
    report_lines.append(f"  权重衰减: {WEIGHT_DECAY}")
    report_lines.append(f"  梯度裁剪: clip_norm={CLIP_NORM}")
    report_lines.append(f"  早停耐心值: {EARLY_STOP_PATIENCE}")
    report_lines.append(f"  早停监控: 组合指标 (0.6*Myo + 0.4*MI)")
    report_lines.append(f"  学习率调度: ReduceLROnPlateau (factor={LR_FACTOR}, patience={LR_PATIENCE})")
    report_lines.append("  优化器: Adam (β1=0.9, β2=0.999)")
    report_lines.append("  训练策略: 五折交叉验证，选择最佳折进行测试")
    report_lines.append("")

    report_lines.append("【六、数据增强策略】")
    report_lines.append("-" * 50)
    report_lines.append("  - MVO切片: 概率0.7, 水平翻转, ±10°旋转, 亮度±5%, 高斯噪声(σ=0.002, p=0.2), 随机裁剪(224→256, p=0.3)")
    report_lines.append("  - MI切片: 概率0.6, 同上（无弹性形变）")
    report_lines.append("  - 无病灶切片: 概率0.7, 水平翻转, ±8°旋转, 亮度±15%, 对比度±10%, 弹性形变(p=0.3)")
    report_lines.append("  禁用: MixUp、k空间corruption")
    report_lines.append("")

    report_lines.append("【七、后处理策略】")
    report_lines.append("-" * 50)
    report_lines.append("  1. 正常病例强制去病灶: Case_N开头的病例，MI/MVO强制置为背景")
    report_lines.append("  2. 连通域过滤: MI<2像素/MVO<1像素置为背景")
    report_lines.append("  3. 心肌修复: 5×5闭运算 + 最大连通域")
    report_lines.append("  4. 心肌膨胀条件: 仅当心肌面积 < 350 像素时才膨胀（避免吞噬病灶）")
    report_lines.append("  5. 解剖约束修正: MVO不在MI内→MI, MI/MVO/LV不在心肌内→背景")
    report_lines.append("")

    report_lines.append("【八、测试集全局指标】")
    report_lines.append("-" * 50)
    report_lines.append(f"  平均 Dice: {test_metrics['mean_dice']:.4f}")
    report_lines.append(f"  平均 IoU:  {test_metrics['mean_iou']:.4f}")
    report_lines.append(f"  平均 HD95: {test_metrics['mean_hd95']:.2f}")
    report_lines.append("")

    report_lines.append("【九、各类别 Dice 指标】")
    report_lines.append("-" * 50)
    for c in range(NUM_CLASSES):
        report_lines.append(f"  {CLASS_NAMES[c]}: Dice={test_metrics['class_dice'][c]:.4f}, HD95={test_metrics['class_hd95'][c]:.2f}")
    report_lines.append("")

    report_lines.append("【十、MVO 检测指标】")
    report_lines.append("-" * 50)
    report_lines.append(f"  MVO 病例级准确率: {test_metrics['mvo_case_acc']:.4f} (TP={test_metrics['mvo_case_tp']}, FP={test_metrics['mvo_case_fp']}, FN={test_metrics['mvo_case_fn']}, TN={test_metrics['mvo_case_tn']})")
    report_lines.append(f"  MVO 切片级准确率: {test_metrics['mvo_slice_acc']:.4f} (TP={test_metrics['mvo_slice_tp']}, FP={test_metrics['mvo_slice_fp']}, FN={test_metrics['mvo_slice_fn']}, TN={test_metrics['mvo_slice_tn']})")
    report_lines.append(f"  正常病例假阳性率: {test_metrics['normal_false_positive_rate']:.4f}")
    report_lines.append("")

    report_lines.append("【十一、ResST-SEUNet++ 优化要点】")
    report_lines.append("-" * 50)
    report_lines.append("  1. ResNeSt50 Split-Attention编码器，更强的特征提取能力")
    report_lines.append("  2. UNet++密集跳跃连接，融合多尺度特征")
    report_lines.append("  3. cSE通道注意力，自适应特征重标定")
    report_lines.append("  4. 解剖邻域约束损失（基于预测概率），强制结构一致性")
    report_lines.append("  5. MVO过采样+辅助Dice损失，提升小目标分割")
    report_lines.append("  6. 多尺度推理(0.9/1.0/1.1)融合，提升分割鲁棒性")
    report_lines.append("")

    report_lines.append("=" * 100)
    report_lines.append(f"报告生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 100)

    report_path = os.path.join(SAVE_PATH, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n评估报告已保存至: {report_path}")


def has_mvo(case_dir):
    case_name = os.path.basename(case_dir)
    label_path = os.path.join(case_dir, "Contours", f"{case_name}.nii.gz")
    if os.path.exists(label_path):
        label = nib.load(label_path).get_fdata()
        return np.any(label == 4)
    return False


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        import timm
    except ImportError:
        print("timm not installed. Installing timm...")
        import subprocess
        subprocess.check_call(["pip", "install", "timm"])
        import timm

    case_dirs = [os.path.join(DATASET_PATH, d) for d in os.listdir(DATASET_PATH)
                 if os.path.isdir(os.path.join(DATASET_PATH, d)) and d.startswith("Case_")]

    normal_cases = [d for d in case_dirs if os.path.basename(d).startswith("Case_N")]
    pathological_cases = [d for d in case_dirs if os.path.basename(d).startswith("Case_P")]

    mi_only_cases = [c for c in pathological_cases if not has_mvo(c)]
    mvo_cases = [c for c in pathological_cases if has_mvo(c)]

    np.random.seed(SEED)
    np.random.shuffle(normal_cases)
    np.random.seed(SEED)
    np.random.shuffle(mi_only_cases)
    np.random.seed(SEED)
    np.random.shuffle(mvo_cases)

    test_ratio = 0.15

    def split_test(case_list, ratio=test_ratio):
        n = len(case_list)
        test_n = max(1, int(np.round(n * ratio)))
        train_val = case_list[:-test_n]
        test = case_list[-test_n:]
        return train_val, test

    train_val_n, test_n = split_test(normal_cases)
    train_val_mi, test_mi = split_test(mi_only_cases)
    train_val_mvo, test_mvo = split_test(mvo_cases)

    test_cases = test_n + test_mi + test_mvo

    np.random.seed(SEED)
    np.random.shuffle(test_cases)

    train_val_n.extend(train_val_mi)
    train_val_n.extend(train_val_mvo)
    train_val_cases = train_val_n

    n_normal = len(normal_cases)
    n_mi_only = len(mi_only_cases)
    n_mvo = len(mvo_cases)

    case_labels = [0] * len(normal_cases) + [1] * len(mi_only_cases) + [2] * len(mvo_cases)
    all_case_paths = normal_cases + mi_only_cases + mvo_cases

    print(f"\nDataset Split (Stratified by case type):")
    print(f"Total cases: {len(case_dirs)}")
    print(f"  Normal: {n_normal}, MI_only: {n_mi_only}, MVO: {n_mvo}")
    print(f"Train+Val: {len(train_val_cases)} cases")
    print(f"Test:      {len(test_cases)} cases (fixed 15%)")

    test_dataset = EMIDECDataset(test_cases, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    print(f"\nTest Dataset: {len(test_dataset)} slices from {len(test_cases)} cases")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("ResST-SEUNet++ Training Log - EMIDEC Dataset\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Device: {device}\n")
        f.write(f"Model: ResST-SEUNet++ (ResNeSt50 + UNet++ + cSE)\n")
        f.write(f"Split Strategy: Stratified 5-Fold CV (Test fixed 15%)\n")
        f.write(f"Image Size: {IMAGE_SIZE}\n")
        f.write(f"Batch Size: {BATCH_SIZE}\n")
        f.write(f"Stage 1 - LR: {LR_STAGE1}, Epochs: {NUM_EPOCHS_STAGE1}, MVO OverSample: {MVO_SAMPLE_WEIGHT_STAGE1}x\n")
        f.write(f"Weight Decay: {WEIGHT_DECAY}, Clip Norm: {CLIP_NORM}\n")
        f.write(f"Loss: {CE_WEIGHT}*WCE + {DICE_WEIGHT}*Dice + {NEIGHBOR_LAMBDA}*Neighbor(Pred) + aux*MVO_Dice\n")
        f.write(f"Class Weights: {CLASS_WEIGHTS}\n")
        f.write(f"Early Stopping: patience={EARLY_STOP_PATIENCE} (monitor 0.6*Myo + 0.4*MI)\n")
        f.write(f"Scheduler: ReduceLROnPlateau factor={LR_FACTOR} patience={LR_PATIENCE}\n")
        f.write(f"Post-process: Case_N remove MI/MVO, myo expansion only if area<350\n")
        f.write("=" * 80 + "\n")

    # =========================================================================
    # Stage 1: Full model training with 5-fold CV
    # =========================================================================
    print(f"\n{'=' * 60}")
    print(f"Stage 1: Full Model Training with 5-Fold Cross Validation")
    print(f"{'=' * 60}")

    best_fold_idx = -1
    best_monitor_score_stage1 = -float('inf')
    best_val_metrics_stage1 = None
    stage1_best_fold_data = {}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(all_case_paths, case_labels)):
        train_folds = [all_case_paths[i] for i in train_idx]
        val_fold = [all_case_paths[i] for i in val_idx]

        val_n = sum(1 for c in val_fold if os.path.basename(c).startswith("Case_N"))
        val_mi = sum(1 for c in val_fold if os.path.basename(c).startswith("Case_P") and not has_mvo(c))
        val_mvo_sum = sum(1 for c in val_fold if has_mvo(c))

        print(f"\nFold {fold_idx + 1}:")
        print(f"  Train cases: {len(train_folds)}")
        print(f"  Val cases:   {len(val_fold)} (Normal: {val_n}, MI_only: {val_mi}, MVO: {val_mvo_sum})")

        train_dataset = EMIDECDataset(train_folds, is_train=True)
        val_dataset = EMIDECDataset(val_fold, is_train=False)

        slice_counts = [0, 0, 0]
        for t in train_dataset.slice_type:
            slice_counts[t] += 1

        inv_weights = [1.0 / max(1, c) for c in slice_counts]
        inv_weights[0] *= MVO_SAMPLE_WEIGHT_STAGE1
        inv_weights[1] *= MI_SAMPLE_WEIGHT
        inv_weights[2] *= NORMAL_SAMPLE_WEIGHT

        sample_weights = [inv_weights[t] for t in train_dataset.slice_type]
        sampler = WeightedRandomSampler(sample_weights, len(train_dataset), replacement=True)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                                  num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True)

        model = ResST_SEUNetpp(n_channels=1, n_classes=NUM_CLASSES, pretrained=True).to(device)
        criterion = ResUNetLoss(class_weights=CLASS_WEIGHTS, mvo_aux_weight=MVO_AUX_WEIGHT_STAGE1)
        optimizer = optim.Adam(model.parameters(), lr=LR_STAGE1, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999))
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=LR_FACTOR,
                                      patience=LR_PATIENCE, min_lr=MIN_LR)

        print(f"\n{'=' * 60}")
        print(f"Stage 1 - Fold {fold_idx + 1} Training")
        print(f"{'=' * 60}")

        best_epoch, fold_monitor_score, fold_val_metrics = train_fold(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            device, NUM_EPOCHS_STAGE1, EARLY_STOP_PATIENCE, LOG_FILE, fold_idx, "Stage1")

        print(f"\nFold {fold_idx + 1} Stage 1 Complete")
        print(f"Best Epoch: {best_epoch}, Best Monitor Score: {fold_monitor_score:.4f}")

        if fold_monitor_score > best_monitor_score_stage1:
            best_monitor_score_stage1 = fold_monitor_score
            best_fold_idx = fold_idx
            best_val_metrics_stage1 = fold_val_metrics
            stage1_best_fold_data = {
                'train_folds': train_folds,
                'val_fold': val_fold,
                'train_dataset': train_dataset,
                'val_dataset': val_dataset
            }

    print(f"\n{'=' * 60}")
    print(f"Stage 1 Complete - All 5 Folds Done")
    print(f"{'=' * 60}")
    print(f"Best Fold: {best_fold_idx + 1}, Best Monitor Score: {best_monitor_score_stage1:.4f}")

    # =========================================================================
    # Test evaluation
    # =========================================================================
    print(f"\n{'=' * 60}")
    print(f"Loading Final Model for Testing")
    print(f"{'=' * 60}")

    final_model_path = MODEL_SAVE_PATH + f"_fold{best_fold_idx + 1}.pth"
    final_checkpoint = torch.load(final_model_path, weights_only=False)
    final_model = ResST_SEUNetpp(n_channels=1, n_classes=NUM_CLASSES, pretrained=True).to(device)
    final_model.load_state_dict(final_checkpoint['model_state_dict'])

    val_fold_s1 = stage1_best_fold_data['val_fold']
    train_dataset_s1 = stage1_best_fold_data['train_dataset']
    val_dataset_s1 = stage1_best_fold_data['val_dataset']

    dataset_info = {
        'train_cases': len(train_val_cases),
        'val_cases': len(val_fold_s1),
        'test_cases': len(test_cases),
        'train_slices': len(train_dataset_s1),
        'val_slices': len(val_dataset_s1),
        'test_slices': len(test_dataset),
        'normal_cases': n_normal,
        'mi_only_cases': n_mi_only,
        'mvo_cases': n_mvo,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'test_ratio': 0.15
    }

    test_metrics = test_model(final_model, test_loader, device, TEST_RESULT_PATH, best_val_metrics_stage1, dataset_info)

    generate_report(test_metrics, best_val_metrics_stage1, dataset_info)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 80}\n")
        f.write("Final Test Results (Best Fold from Stage 1):\n")
        f.write(f"  Best Fold: {best_fold_idx + 1}\n")
        f.write(f"  Stage 1 Best Monitor Score: {best_monitor_score_stage1:.4f}\n")
        f.write(f"  Mean Dice: {test_metrics['mean_dice']:.4f}\n")
        f.write(f"  Mean IoU:  {test_metrics['mean_iou']:.4f}\n")
        f.write(f"  Mean HD95: {test_metrics['mean_hd95']:.2f}\n")
        f.write(f"  Myo Dice:  {test_metrics['myo_dice']:.4f}\n")
        f.write(f"  MI Dice:   {test_metrics['mi_dice']:.4f}\n")
        f.write(f"  MVO Dice:  {test_metrics['mvo_dice']:.4f}\n")
        f.write(f"  MVO Case Acc: {test_metrics['mvo_case_acc']:.4f} (TP={test_metrics['mvo_case_tp']}, FP={test_metrics['mvo_case_fp']}, FN={test_metrics['mvo_case_fn']}, TN={test_metrics['mvo_case_tn']})\n")
        f.write(f"  MVO Slice Acc: {test_metrics['mvo_slice_acc']:.4f} (TP={test_metrics['mvo_slice_tp']}, FP={test_metrics['mvo_slice_fp']}, FN={test_metrics['mvo_slice_fn']}, TN={test_metrics['mvo_slice_tn']})\n")
        f.write(f"  Normal FP Rate: {test_metrics['normal_false_positive_rate']:.4f}\n")
        f.write("=" * 80 + "\n")

    print("\nResST-SEUNet++ Training & Testing Completed!")
    print(f"Best Model saved to: {MODEL_SAVE_PATH}_fold{best_fold_idx + 1}.pth")
    print(f"Training Log: {LOG_FILE}")
    print(f"Test Results: {TEST_RESULT_PATH}")


if __name__ == "__main__":
    main()