"""
NIfTI 文件处理模块

负责加载 .nii.gz 文件，提取 2D 切片和像素间距（pixdim）。
返回原始切片（未归一化、未 resize），预处理交由 SegmentationPredictor 完成，
以保持与 training.py EMIDECDataset._preload_slices 完全一致的流程。
"""
import nibabel as nib
import numpy as np
import cv2
from typing import Generator, Tuple
from utils.config import settings


class NIIProcessor:
    @staticmethod
    def load_nii_file(file_path: str) -> nib.Nifti1Image:
        """加载 NIfTI 文件"""
        try:
            img = nib.load(file_path)
            print(f"[INFO] Loaded NIfTI file: {file_path}, shape: {img.shape}")
            return img
        except Exception as e:
            print(f"[ERROR] Failed to load NIfTI file: {e}")
            raise

    @staticmethod
    def get_slices(img: nib.Nifti1Image) -> np.ndarray:
        """
        从 3D MRI 中提取所有 2D 切片

        EMIDEC 数据格式: (H, W, Slices)，转置为 (Slices, H, W)

        Returns:
            numpy array: shape (n_slices, height, width)
        """
        data = img.get_fdata()

        if data.ndim != 3:
            raise ValueError(f"Expected 3D data, got {data.ndim}D")

        # EMIDEC 数据格式: (H, W, Slices)，转置为 (Slices, H, W)
        if data.shape[2] < data.shape[0] and data.shape[2] < data.shape[1]:
            data = np.transpose(data, (2, 0, 1))

        print(f"[INFO] Extracted {data.shape[0]} slices, each {data.shape[1]}x{data.shape[2]}")
        return data

    @staticmethod
    def get_pixdim(img: nib.Nifti1Image) -> tuple:
        """
        获取面内像素间距（用于训练一致的两步 resize）

        返回 header.get_zooms()[:2]，对应原始数据前两维 (H, W) 的物理间距。
        注意：须在转置前获取，保证 pixdim[0] 对应行(H)、pixdim[1] 对应列(W)。
        """
        return tuple(img.header.get_zooms()[:2])

    @staticmethod
    def resize_for_display(slice_data: np.ndarray) -> np.ndarray:
        """将原始切片 resize 到 256x256 仅用于前端展示（不参与模型推理）"""
        return cv2.resize(
            slice_data.astype(np.float32),
            settings.IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

    @staticmethod
    def process_nii_file(file_path: str) -> Generator[Tuple[int, np.ndarray, tuple], None, None]:
        """
        处理 NIfTI 文件，生成所有原始切片 + pixdim

        Yields:
            tuple: (slice_index, raw_slice_data, pixdim)
                - raw_slice_data: 原始浮点切片（未归一化），shape (H, W)
                - pixdim: (y_spacing, x_spacing)
        """
        img = NIIProcessor.load_nii_file(file_path)
        slices = NIIProcessor.get_slices(img)
        pixdim = NIIProcessor.get_pixdim(img)

        for idx, slice_data in enumerate(slices):
            yield idx, slice_data, pixdim

    @staticmethod
    def count_slices(file_path: str) -> int:
        """返回切片数量"""
        img = nib.load(file_path)
        data = img.get_fdata()
        if data.ndim != 3:
            raise ValueError(f"Expected 3D data, got {data.ndim}D")
        if data.shape[2] < data.shape[0] and data.shape[2] < data.shape[1]:
            return data.shape[2]
        return data.shape[0]
