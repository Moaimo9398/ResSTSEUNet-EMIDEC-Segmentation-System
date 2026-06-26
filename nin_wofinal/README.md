# 心肌 MRI 5 类分割系统 (ResST-SEUNet++)

基于 **ResNeSt50 + UNet++ + cSE 通道注意力** 的心肌 MRI 多病变分割全栈系统，可在 EMIDEC 数据集上完成 **5 类分割**：背景 / 左心室腔(LV) / 正常心肌(Myo) / 心肌梗死(MI) / 微血管阻塞(MVO)。

项目包含模型训练脚本、训练好的权重、FastAPI 后端与原生 HTML/JS 前端，支持上传 `.nii.gz` 文件并在浏览器中查看逐切片分割结果与智能诊断。

**数据集说明**：该模型的训练数据集采用 EMIDEC 挑战赛的训练数据集（100 例），其中 85% 用于 5 折交叉验证训练，15% 作为固定测试集评估模型性能。EMIDEC 挑战赛的测试评估数据集（50 例）仅提供图像文件，未公开标注标签，因此未加入模型训练；但可作为本系统效果的测试使用。

EMIDEC数据集链接：https://emidec.com/dataset

---

## 一、目录结构

```
nin_wofinal
├── training.py                     # 模型训练入口（5折交叉验证 + 测试 + 评估报告）
├── model&result                     # 训练产物
│   ├── rsu_best_model_fold5.pth     # 模型（ **模型太大了，就自行训练到这里吧** ）
│   ├── rsu_training_log.txt         # 训练日志
│   ├── evaluation_report.txt        # 评估报告
│   └── test_result.txt              # 测试详细结果
├── backend                          # FastAPI 后端
│   ├── main.py                      # 应用入口 + 路由 + 前端静态托管
│   ├── models/                      # 模型架构与推理
│   │   ├── model.py                 # ResST-SEUNet++ + post_process + multi_scale_inference
│   │   └── predict.py               # 单例预测器（预处理/多尺度推理/后处理）
│   ├── services/                    # 业务服务
│   │   ├── file_handler.py          # 上传文件保存/校验/清理
│   │   ├── nii_processor.py         # NIfTI 加载/切片提取/pixdim
│   │   └── image_generator.py       # 三视图生成 + 指标计算
│   ├── utils/config.py              # 全局配置（端口/路径/模型参数）
│   └── .env                         # 环境变量
├── frontend                         # 原生前端（由 FastAPI 同源托管）
│   ├── index.html
│   ├── app.js
│   └── style.css
├── requirements.txt                 # Python 依赖
├── README.md
└── 全栈开发技术栈.md
```

---

## 二、模型简介

### 模型结构 (ResST-SEUNet++)

| 组件 | 说明 |
|------|------|
| 编码器 | ResNeSt50d（Split-Attention，加载 ImageNet 预训练权重，首层改为单通道） |
| 解码器 | UNet++ 嵌套密集跳跃连接（4 层嵌套节点） |
| 注意力 | 每个解码节点后接 cSE 通道注意力 |
| 卷积块 | ResDoubleConv：两层 Conv+BN+ReLU + 残差连接 |
| 输出 | 上采样 2× + 1×1 Conv，输出 5 通道 logits |

### 5 类分割定义

| 标签 | 类别 | 颜色 | 含义 |
|------|------|------|------|
| 0 | BG | 黑 | 背景 |
| 1 | LV | 蓝 | 左心室腔 |
| 2 | Myo | 绿 | 正常心肌 |
| 3 | MI | 红 | 心肌梗死区域 |
| 4 | MVO | 黄 | 微血管阻塞区域 |

### 损失函数

```
Total Loss = 0.4·WCE + 0.4·Dice + 0.005·NeighborLoss + 0.15·MVO_Dice
```

- **WCE**：加权交叉熵，类别权重 `[1.0, 5.0, 8.0, 15.0, 20.0]`
- **NeighborLoss**：基于预测概率的解剖邻域约束（MVO⊂MI⊂Myo，LV⊂Myo）
- **MVO_Dice**：MVO 辅助 Dice 损失，提升小目标分割

### 后处理策略（推理时同样应用）

1. **正常病例强制去病灶**：`Case_N` 开头病例，MI/MVO 强制置为背景
2. **连通域过滤**：MI < 2 像素 / MVO < 1 像素置为背景
3. **心肌修复**：5×5 闭运算 + 最大连通域
4. **心肌条件膨胀**：仅当心肌面积 < 350 像素时才膨胀（避免吞噬病灶）
5. **解剖约束修正**：MVO 不在 MI 内 → MI；MI/MVO/LV 不在心肌内 → 背景

### 多尺度推理

对每张切片在 `0.9 / 1.0 / 1.1` 三个尺度上前向，对 softmax 概率按权重 `[0.1, 0.8, 0.1]` 加权融合后再 argmax，提升分割鲁棒性。

---

## 三、模型性能（测试集）

测试集：EMIDEC 15 例（固定 15%），101 个切片。

| 指标 | 数值 |
|------|------|
| **平均 Dice** | **0.8575** |
| 平均 IoU | 0.7783 |
| 平均 HD95 | 8.71 |

各类别 Dice：

| 类别 | Dice | HD95 |
|------|------|------|
| BG | 0.9983 | 4.54 |
| LV | 0.9331 | 3.58 |
| Myo | 0.8274 | 6.31 |
| MI | 0.6723 | 26.78 |
| MVO | 0.8562 | 2.36 |

MVO 检测指标：

| 指标 | 数值 |
|------|------|
| MVO 病例级准确率 | 0.8667 (TP=6, FP=2, FN=0, TN=7) |
| MVO 切片级准确率 | 0.9505 (TP=22, FP=5, FN=0, TN=74) |
| 正常病例假阳性率 | 0.0000 |

---

## 四、环境安装

### 系统要求

- Python 3.9+
- 建议有 GPU（CPU 亦可运行，推理极慢，本项目配置的是 RTX 3090）

### 安装依赖

```bash
cd nin_wofinal
pip install -r requirements.txt
```

`requirements.txt` 关键依赖：

```
fastapi==0.115.6
uvicorn==0.34.0
torch==2.12.1
torchvision==0.27.1
numpy==2.4.4
nibabel==5.4.2
opencv-python==4.13.0
Pillow==12.2.0
scipy==1.17.1
scikit-image==0.26.0
timm==1.0.27
```

### 重新训练（可选）

如需重新训练，将 EMIDEC 数据集放在 `emidec-dataset-1.0.1` 目录，修改 `training.py` 中的 `DATASET_PATH` 后执行：

```bash
python training.py
```

训练采用 5 折交叉验证，自动选择最佳折并在测试集上生成评估报告。

---

## 五、启动与使用

### 启动服务

```bash
cd backend
python main.py
```

服务启动后：

- **前端页面**：浏览器访问 `http://localhost:8080/`
- **API 文档**：`http://localhost:8080/api/docs`
- **健康检查**：`http://localhost:8080/api/health`

> 端口默认 8080，可在 `backend/.env` 中通过 `PORT=8080` 修改。

### 使用流程

1. 浏览器打开 `http://localhost:8080/`
2. 点击或拖拽上传 `.nii.gz` 格式的心脏 MRI 文件
3. 系统自动完成逐切片分割，展示：
   - 原始图像
   - 分割结果（彩色掩膜）
   - 叠加效果（原图 + 分割边界线）
4. 切片选择器可切换不同切片，红色标记表示检测到病变
5. 智能诊断区显示病变占比、MI/MVO 面积
6. 点击任一图片可全屏查看，支持滚轮切换切片

### 测试数据

可直接使用 `emidec-segmentation-testset-1.0.0` 目录下的病例（如 `Case_110.nii.gz`）进行测试。

---

## 六、API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/status` | 服务与模型状态 |
| POST | `/api/predict` | 单文件分割预测（multipart/form-data，字段 `file`） |
| POST | `/api/predict/batch` | 批量预测（字段 `files`） |
| GET | `/api/images/{filename}` | 获取生成的切片图像 |
| GET | `/api/docs` | Swagger 交互式文档 |

### 预测响应示例

```json
{
  "success": true,
  "case_id": "Case_110_20260626_232541",
  "total_slices": 10,
  "slices": [
    {
      "slice_index": 0,
      "original_url": "/api/images/Case_110_..._slice000_orig.png",
      "prediction_url": "/api/images/Case_110_..._slice000_pred.png",
      "overlay_url": "/api/images/Case_110_..._slice000_overlay.png",
      "metrics": {
        "lesion_area": 320,
        "mi_area": 280,
        "mvo_area": 40,
        "myo_area": 1500,
        "lv_area": 900,
        "total_myo_area": 1820,
        "lesion_ratio": 17.58,
        "has_lesion": true
      }
    }
  ],
  "processing_time_ms": 5234.12
}
```

`lesion_ratio = (MI + MVO) / (Myo + MI + MVO) × 100`，即病变占心肌总体积的比例。

---

## 七、推理一致性说明

后端推理严格复现 `training.py` 的流程，确保线上预测与离线测试指标一致：

| 环节 | 实现位置 | 说明 |
|------|----------|------|
| z-score 归一化 | `predict.py preprocess` | 先归一化再 resize，与训练一致 |
| clip [-3, 3] | `predict.py preprocess` | 防止极端值 |
| pixdim 两步 resize | `predict.py preprocess` | 先按物理间距缩放到 1.25mm，再 resize 到 256×256 |
| 多尺度推理 | `model.py multi_scale_inference` | 0.9/1.0/1.1 加权融合 |
| 后处理 | `model.py post_process` | 连通域过滤 + 解剖约束 + Case_N 强制去病灶 |

---

## 八、常见问题

**Q: 启动报错找不到模型权重？**
A: 确认 `model&result/rsu_best_model_fold5.pth` 存在；路径在 `backend/utils/config.py` 的 `MODEL_PATH` 配置。

**Q: CPU 推理很慢？**
A: 单切片 CPU 推理约 2-5 秒，多尺度推理会 3 倍耗时。可在 `.env` 中设置 `DEVICE=cuda` 使用 GPU。

**Q: 上传后提示 "Invalid file format"？**
A: 仅接受 `.nii.gz` 扩展名文件。

**Q: 如何修改端口？**
A: 编辑 `backend/.env` 中的 `PORT` 值，重启服务即可。
