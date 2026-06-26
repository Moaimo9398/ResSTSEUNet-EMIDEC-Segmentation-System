import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # API 配置
    APP_NAME: str = "心肌MRI分割系统 API (5类)"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    # 服务端口（浏览器访问端口）
    PORT: int = 8080

    # 文件配置
    MAX_UPLOAD_SIZE: int = 200 * 1024 * 1024  # 200MB
    ALLOWED_EXTENSIONS: set = {".nii.gz"}

    # 路径配置
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_DIR: str = "Back-end/uploads"
    IMAGES_DIR: str = "Back-end/images"

    # 项目根目录（backend 的上一级）
    PROJECT_ROOT: str = os.path.dirname(BASE_DIR)

    # 前端静态文件目录（由 FastAPI 同源托管）
    FRONTEND_DIR: str = os.path.join(PROJECT_ROOT, "frontend")

    # 模型路径：指向项目根目录下的 model&result
    MODEL_PATH: str = os.path.join(PROJECT_ROOT, "model&result", "rsu_best_model_fold5.pth")

    # CORS 配置（同源访问时无需 CORS，此处保留以便外部工具调用）
    CORS_ORIGINS: list = ["*"]

    # 模型配置
    DEVICE: str = "cpu"
    IMAGE_SIZE: tuple = (256, 256)
    NUM_CLASSES: int = 5
    TARGET_SPACING: float = 1.25  # 训练时物理空间目标间距，用于 pixdim 两步 resize

    # 类别名称
    CLASS_NAMES: list = ["BG", "LV", "Myo", "MI", "MVO"]

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
