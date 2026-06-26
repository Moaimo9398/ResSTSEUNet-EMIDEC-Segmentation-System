"""
图像生成与指标计算模块

5类分割: BG(0), LV(1), Myo(2), MI(3), MVO(4)
病变比例 = (MI + MVO) / (Myo + MI + MVO) * 100
"""
import numpy as np
from PIL import Image
import cv2
import os
from scipy.ndimage import binary_dilation
from utils.config import settings


class ImageGenerator:
    # 5类颜色映射（与 training.py COLOR_MAP 一致）
    COLORS = np.array([
        [0, 0, 0],       # 0: Background - 黑色
        [0, 0, 255],     # 1: LV cavity - 蓝色
        [0, 255, 0],     # 2: Normal myocardium - 绿色
        [255, 0, 0],     # 3: MI (心肌梗死) - 红色
        [255, 255, 0]    # 4: MVO (微血管阻塞) - 黄色
    ], dtype=np.uint8)

    # 供前端使用的颜色定义
    COLOR_MAP = {
        "background": {"rgb": [0, 0, 0], "label": "背景"},
        "lv_cavity":  {"rgb": [0, 0, 255], "label": "LV心腔"},
        "myocardium": {"rgb": [0, 255, 0], "label": "正常心肌"},
        "mi":         {"rgb": [255, 0, 0], "label": "MI梗死"},
        "mvo":        {"rgb": [255, 255, 0], "label": "MVO阻塞"}
    }

    @staticmethod
    def _normalize_to_uint8(data: np.ndarray) -> np.ndarray:
        """将任意范围的浮点数组归一化到 [0, 255] uint8"""
        min_val, max_val = data.min(), data.max()
        if max_val > min_val:
            normalized = (data - min_val) / (max_val - min_val) * 255.0
        else:
            normalized = np.zeros_like(data)
        return normalized.astype(np.uint8)

    @staticmethod
    def crop_content(original: np.ndarray, pred: np.ndarray) -> tuple:
        """
        检测原图非零区域边界，裁剪 original 和 pred，再 resize 回 256x256。
        返回 (cropped_original, cropped_pred)，都是 256x256。
        """
        mask = original > 0
        rows = np.any(mask, axis=1)
        cols_mask = np.any(mask, axis=0)

        if not np.any(rows) or not np.any(cols_mask):
            return original, pred

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols_mask)[0][[0, -1]]

        # 加 2px 边距
        rmin = max(0, rmin - 2)
        rmax = min(original.shape[0] - 1, rmax + 2)
        cmin = max(0, cmin - 2)
        cmax = min(original.shape[1] - 1, cmax + 2)

        cropped_orig = original[rmin:rmax + 1, cmin:cmax + 1]
        cropped_pred = pred[rmin:rmax + 1, cmin:cmax + 1]

        # resize 回 256x256
        target = settings.IMAGE_SIZE  # (256, 256)
        cropped_orig = cv2.resize(
            cropped_orig.astype(np.float32), target, interpolation=cv2.INTER_LINEAR
        )
        cropped_pred = cv2.resize(
            cropped_pred.astype(np.float32), target, interpolation=cv2.INTER_NEAREST
        )

        return cropped_orig, cropped_pred.astype(np.int32)

    @staticmethod
    def save_original(original: np.ndarray, case_id: str, slice_idx: int) -> str:
        """保存原始灰度图"""
        filename = f"{case_id}_slice{slice_idx:03d}_orig.png"
        save_path = os.path.join(settings.BASE_DIR, settings.IMAGES_DIR, filename)

        img = Image.fromarray(ImageGenerator._normalize_to_uint8(original), mode='L')
        img.save(save_path)

        return filename

    @staticmethod
    def save_prediction(prediction: np.ndarray, case_id: str, slice_idx: int) -> str:
        """保存纯彩色预测图"""
        filename = f"{case_id}_slice{slice_idx:03d}_pred.png"
        save_path = os.path.join(settings.BASE_DIR, settings.IMAGES_DIR, filename)

        pred_color = ImageGenerator.COLORS[prediction.astype(np.int32)]
        img = Image.fromarray(pred_color, mode='RGB')
        img.save(save_path)

        return filename

    @staticmethod
    def save_overlay(original: np.ndarray, prediction: np.ndarray, case_id: str,
                     slice_idx: int) -> str:
        """保存轮廓线叠加图（原图 + 分割区域边界线）"""
        filename = f"{case_id}_slice{slice_idx:03d}_overlay.png"
        save_path = os.path.join(settings.BASE_DIR, settings.IMAGES_DIR, filename)

        # 原图归一化后转 RGB
        orig_normalized = ImageGenerator._normalize_to_uint8(original)
        orig_rgb = np.stack([orig_normalized, orig_normalized, orig_normalized], axis=-1)
        overlay = orig_rgb.copy()

        # 对每个非背景类别，提取轮廓并画线
        for label_id in [1, 2, 3, 4]:
            mask = (prediction == label_id).astype(np.uint8)
            if mask.sum() == 0:
                continue
            # 用形态学梯度提取边界：膨胀 - 原始
            dilated = binary_dilation(mask, iterations=1).astype(np.uint8)
            boundary = dilated - mask
            # 将边界像素设为该类别颜色
            color = ImageGenerator.COLORS[label_id]
            overlay[boundary == 1] = color

        img = Image.fromarray(overlay, mode='RGB')
        img.save(save_path)

        return filename

    @staticmethod
    def calculate_metrics(pred: np.ndarray) -> dict:
        """
        计算分割指标

        病变 = MI (标签3) + MVO (标签4)
        病变占比 = (MI + MVO) / (Myo + MI + MVO) * 100
        """
        mi_area = int(np.sum(pred == 3))
        mvo_area = int(np.sum(pred == 4))
        myo_area = int(np.sum(pred == 2))
        lv_area = int(np.sum(pred == 1))

        lesion_area = mi_area + mvo_area
        total_myo_area = myo_area + lesion_area

        if total_myo_area > 0:
            lesion_ratio = round(lesion_area / total_myo_area * 100, 2)
        else:
            lesion_ratio = 0.0

        return {
            "lesion_area": lesion_area,
            "mi_area": mi_area,
            "mvo_area": mvo_area,
            "myo_area": myo_area,
            "lv_area": lv_area,
            "total_myo_area": total_myo_area,
            "lesion_ratio": lesion_ratio,
            "has_lesion": lesion_ratio > 0
        }
