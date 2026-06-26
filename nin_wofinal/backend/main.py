from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel
from typing import List, Optional
from utils.config import settings
from services.file_handler import FileHandler
from services.nii_processor import NIIProcessor
from services.image_generator import ImageGenerator
from models.predict import get_predictor
import os
import time
import mimetypes
from pathlib import Path

# 创建必要目录
os.makedirs(os.path.join(settings.BASE_DIR, settings.UPLOAD_DIR), exist_ok=True)
os.makedirs(os.path.join(settings.BASE_DIR, settings.IMAGES_DIR), exist_ok=True)

# 初始化应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS 中间件（同源访问无需 CORS，保留以便跨域工具调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Pydantic 数据模型 ----

class SliceResult(BaseModel):
    slice_index: int
    original_url: str
    prediction_url: str
    overlay_url: str
    metrics: dict


class PredictionResponse(BaseModel):
    success: bool
    case_id: str
    total_slices: int
    slices: List[SliceResult]
    processing_time_ms: float
    message: Optional[str] = None


# ---- 异常处理器 ----

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"success": False, "message": "Validation error", "detail": exc.errors()}
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "message": exc.detail}
    )


# ---- 请求监控中间件 ----

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    print(f"[INFO] {request.method} {request.url.path} - Status: {response.status_code} - Time: {process_time:.2f}ms")
    return response


# ---- 路由 ----

@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/api/status")
async def api_status():
    """API 状态信息"""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "num_classes": settings.NUM_CLASSES,
        "classes": settings.CLASS_NAMES,
        "model_loaded": get_predictor()._model is not None
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_segmentation(file: UploadFile = File(...)):
    """
    上传 .nii.gz 文件进行5类心肌分割预测

    - **file**: .nii.gz 格式的 MRI 图像文件
    - **returns**: 包含所有切片预测结果的 JSON

    推理流程与 training.py 完全一致：
      1. 提取原始切片 + pixdim
      2. z-score 归一化 -> pixdim 两步 resize -> 256x256
      3. 多尺度推理 (0.9 / 1.0 / 1.1)
      4. post_process 后处理（连通域过滤 / 解剖约束 / Case_N 强制去病灶）
    """
    start_time = time.time()
    temp_file_path = None

    try:
        # 1. 保存上传文件
        temp_file_path, case_id = await FileHandler.save_upload_file(file)

        # 提取原始病例名（用于后处理判断 Case_N 等）
        orig_name = Path(file.filename).stem
        if orig_name.endswith('.nii'):
            orig_name = orig_name[:-4]
        case_name = orig_name

        # 2. 获取预测器（延迟加载模型）
        predictor = get_predictor()

        # 3. 处理所有切片
        slices_results = []

        for slice_idx, raw_slice, pixdim in NIIProcessor.process_nii_file(temp_file_path):
            # 模型推理（含多尺度推理 + 后处理，与 training.py 一致）
            pred = predictor.predict(raw_slice, pixdim=pixdim, case_name=case_name)

            # 计算指标（在后处理后的预测上计算）
            metrics = ImageGenerator.calculate_metrics(pred)

            # 生成展示用原图（resize 到 256x256，不参与推理）
            display_slice = NIIProcessor.resize_for_display(raw_slice)

            # 裁剪黑边，resize 回 256x256（只影响输出图像展示）
            display_slice, pred = ImageGenerator.crop_content(display_slice, pred)

            # 生成三张独立图像
            orig_filename = ImageGenerator.save_original(display_slice, case_id, slice_idx)
            pred_filename = ImageGenerator.save_prediction(pred, case_id, slice_idx)
            overlay_filename = ImageGenerator.save_overlay(display_slice, pred, case_id, slice_idx)

            slices_results.append(SliceResult(
                slice_index=slice_idx,
                original_url=f"/api/images/{orig_filename}",
                prediction_url=f"/api/images/{pred_filename}",
                overlay_url=f"/api/images/{overlay_filename}",
                metrics=metrics
            ))

        # 4. 计算处理时间
        processing_time = (time.time() - start_time) * 1000

        # 5. 清理临时文件
        FileHandler.cleanup_upload_file(temp_file_path)

        return PredictionResponse(
            success=True,
            case_id=case_id,
            total_slices=len(slices_results),
            slices=slices_results,
            processing_time_ms=round(processing_time, 2)
        )

    except HTTPException:
        if temp_file_path:
            FileHandler.cleanup_upload_file(temp_file_path)
        raise

    except Exception as e:
        print(f"[ERROR] Prediction error: {str(e)}")
        if temp_file_path:
            FileHandler.cleanup_upload_file(temp_file_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    批量处理多个 .nii.gz 文件

    - **files**: 多个 .nii.gz 文件
    - **returns**: 每个文件的预测结果列表
    """
    results = []
    for file in files:
        try:
            result = await predict_segmentation(file)
            results.append(result)
        except Exception as e:
            print(f"[ERROR] Failed to process {file.filename}: {e}")
            results.append(PredictionResponse(
                success=False,
                case_id=file.filename,
                total_slices=0,
                slices=[],
                processing_time_ms=0,
                message=f"Processing failed: {str(e)}"
            ))
    return results


@app.get("/api/images/{filename}")
async def get_image(filename: str):
    """获取生成的切片图像"""
    file_path = os.path.join(settings.BASE_DIR, settings.IMAGES_DIR, filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Image not found")

    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        mime_type = "image/png"

    return FileResponse(
        path=file_path,
        media_type=mime_type,
        headers={"Content-Disposition": f"inline; filename={filename}"}
    )


# ---- 前端静态文件托管（同源访问，必须放在所有 API 路由之后）----
# 浏览器访问 http://localhost:8080/ 即可打开前端页面
app.mount("/", StaticFiles(directory=settings.FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=settings.PORT, reload=True)
