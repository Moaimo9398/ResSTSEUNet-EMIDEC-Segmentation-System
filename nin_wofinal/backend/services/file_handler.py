from fastapi import UploadFile, HTTPException
from utils.config import settings
import aiofiles
import os
from pathlib import Path
from datetime import datetime


class FileHandler:
    @staticmethod
    def validate_filename(filename: str) -> bool:
        """验证文件扩展名"""
        if not filename:
            return False
        if filename.endswith('.nii.gz'):
            return True
        return False

    @staticmethod
    async def save_upload_file(upload_file: UploadFile) -> tuple[str, str]:
        """
        保存上传文件

        Returns:
            tuple: (file_path, case_id)
        """
        if not FileHandler.validate_filename(upload_file.filename):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file format. Only .nii.gz files are accepted."
            )

        # 生成唯一 case_id
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        original_name = Path(upload_file.filename).stem
        if original_name.endswith('.nii'):
            original_name = original_name[:-4]
        case_id = f"{original_name}_{timestamp}"

        # 保存文件
        upload_dir = os.path.join(settings.BASE_DIR, settings.UPLOAD_DIR)
        file_path = os.path.join(upload_dir, f"{case_id}.nii.gz")

        async with aiofiles.open(file_path, 'wb') as f:
            content = await upload_file.read()

            if len(content) > settings.MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB"
                )

            await f.write(content)

        print(f"[INFO] File saved: {file_path}")
        return file_path, case_id

    @staticmethod
    def cleanup_upload_file(file_path: str):
        """清理上传的临时文件"""
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"[INFO] Cleaned up: {file_path}")
        except Exception as e:
            print(f"[WARNING] Failed to cleanup {file_path}: {e}")
