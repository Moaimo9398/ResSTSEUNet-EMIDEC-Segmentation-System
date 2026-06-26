"""
模型推理模块：单例模式加载 ResST-SEUNet++ 模型

推理流程与 training.py 完全一致：
  1. 预处理：z-score 归一化 -> clip[-3,3] -> pixdim 两步 resize -> 256x256
  2. 多尺度推理（0.9 / 1.0 / 1.1 加权融合）
  3. 后处理：post_process（连通域过滤 / 解剖约束 / Case_N 强制去病灶）
"""
import torch
import numpy as np
import cv2
from .model import ResST_SEUNetpp, post_process, multi_scale_inference
from utils.config import settings


class SegmentationPredictor:
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._model is None:
            self.load_model()

    def load_model(self):
        """加载模型权重（单例模式，只加载一次）"""
        try:
            model_path = settings.MODEL_PATH
            print(f"[INFO] Loading model from: {model_path}")

            # 推理时无需下载 ImageNet 预训练权重：
            # 训练好的 checkpoint state_dict 会完全覆盖编码器权重，
            # 设 pretrained=False 避免无网/慢网环境下卡在 HuggingFace 下载。
            self._model = ResST_SEUNetpp(
                n_channels=1,
                n_classes=settings.NUM_CLASSES,
                pretrained=False
            )

            checkpoint = torch.load(model_path, map_location=settings.DEVICE, weights_only=False)
            # 支持完整 checkpoint 或纯 state_dict
            if 'model_state_dict' in checkpoint:
                self._model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self._model.load_state_dict(checkpoint)
            self._model.to(settings.DEVICE)
            self._model.eval()

            print("[INFO] Model loaded successfully")

        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            raise

    def preprocess(self, image_slice, pixdim=None):
        """
        预处理单张切片（与 training.py 数据集预处理完全一致）

        步骤：
          1. z-score 归一化（先于 resize，与训练一致）
          2. clip 到 [-3, 3]
          3. pixdim 两步 resize：
             - 先按像素间距缩放到物理空间 1.25mm
             - 再 resize 到模型输入尺寸 256x256
          4. 转 tensor (1, 1, H, W)

        Args:
            image_slice: 2D numpy array 原始切片
            pixdim: tuple (y_spacing, x_spacing) 来自 NIfTI header get_zooms()[:2]
        """
        if isinstance(image_slice, torch.Tensor):
            image_slice = image_slice.cpu().numpy()

        img = image_slice.astype(np.float32)

        # 1. z-score 归一化（训练时在 resize 之前做）
        mean = np.mean(img)
        std = np.std(img)
        img = (img - mean) / (std + 1e-8)
        img = np.clip(img, -3.0, 3.0)

        # 2. pixdim 两步 resize（匹配 training.py）
        if pixdim is not None and len(pixdim) >= 2:
            scale_y = pixdim[0] / settings.TARGET_SPACING
            scale_x = pixdim[1] / settings.TARGET_SPACING
            h, w = img.shape
            new_h = max(1, int(np.round(h * scale_y)))
            new_w = max(1, int(np.round(w * scale_x)))
            # cv2.resize dsize = (width, height)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 3. 最终 resize 到 256x256
        img = cv2.resize(img, settings.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

        # 4. 转 tensor (1, 1, H, W)
        img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
        return img_tensor

    def predict(self, image_slice, pixdim=None, case_name=None):
        """
        对单张切片进行预测

        Args:
            image_slice: 2D numpy 原始切片
            pixdim: tuple (y_spacing, x_spacing)，None 时跳过物理空间缩放
            case_name: 病例名，Case_N 开头会强制清除病灶

        Returns:
            numpy.ndarray: (256, 256) 类别索引 0-4
        """
        with torch.no_grad():
            input_tensor = self.preprocess(image_slice, pixdim=pixdim).to(settings.DEVICE)
            # 多尺度推理 -> argmax (1, H, W)
            pred = multi_scale_inference(self._model, input_tensor, settings.DEVICE)
            # 后处理（连通域过滤 + 解剖约束 + Case_N 强制去病灶）
            pred = post_process(pred[0], case_name=case_name)
            return pred.numpy()

    def warmup(self):
        """模型预热"""
        dummy = np.random.randn(256, 256).astype(np.float32)
        _ = self.predict(dummy)
        print("[INFO] Model warmup completed")


# 全局预测器实例（延迟加载）
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        predictor = SegmentationPredictor()
    return predictor
