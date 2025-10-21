# CatBoost GPU 加速配置指南

## 快速使用

在 `gen_classfi_data.py` 文件最后部分，设置：

```python
USE_GPU = True  # 启用GPU
USE_GPU = False # 使用CPU
```

## GPU 加速优势

使用GPU可以显著加速CatBoost训练：
- **训练速度**: 通常快 5-20 倍
- **大数据集**: 对于大量样本和深树特别有效
- **SMOTE增强后**: 您的训练集从18K增长到77K样本，GPU加速效果明显

## 安装要求

### 1. NVIDIA GPU 和 CUDA

确保您的系统有：
- NVIDIA GPU（支持CUDA的显卡）
- CUDA Toolkit 11.x 或 12.x

检查GPU和CUDA：
```bash
# 检查NVIDIA GPU
nvidia-smi

# 检查CUDA版本
nvcc --version
```

### 2. 安装支持GPU的CatBoost

```bash
# 激活conda环境
conda activate ml

# 卸载CPU版本（如果已安装）
pip uninstall catboost

# 安装GPU版本
pip install catboost-gpu

# 或者直接安装（会自动选择合适版本）
pip install catboost
```

## GPU 参数说明

### 当前配置
```python
catboost_params = {
    'task_type': 'GPU',      # 使用GPU
    'devices': '0',          # 使用第一块GPU
    'iterations': 5000,      # 迭代次数
    'depth': 6,              # 树深度
    'learning_rate': 0.1,    # 学习率
}
```

### 多GPU配置
如果您有多块GPU：
```python
'devices': '0:1'  # 使用GPU 0和GPU 1
'devices': '0'    # 只使用GPU 0
```

### GPU内存不足
如果遇到GPU内存不足，可以调整：
```python
'gpu_ram_part': 0.5  # 只使用50%的GPU内存
```

## 故障排除

### 1. GPU不可用自动回退
代码已经包含自动回退机制：
- 尝试使用GPU失败时会自动切换到CPU
- 不会中断训练过程

### 2. CUDA版本不兼容
错误信息：`CUDA driver version is insufficient`

解决方案：
```bash
# 更新NVIDIA驱动
# 或安装匹配的CUDA版本
conda install cudatoolkit=11.8 -c conda-forge
```

### 3. CatBoost未找到GPU
错误信息：`Can't use GPU`

解决方案：
```bash
# 重新安装GPU版本
pip uninstall catboost
pip install catboost --upgrade

# 或明确安装GPU版本
pip install catboost-gpu
```

### 4. 内存溢出
错误信息：`out of memory`

解决方案：
```python
# 方法1: 减少GPU内存使用
'gpu_ram_part': 0.3

# 方法2: 减少数据量（降低SMOTE过采样）
# 在apply_smote_sampling中调整strategy参数

# 方法3: 回退到CPU
USE_GPU = False
```

## 性能对比

### CPU模式（示例）
- 训练时间: ~15-20分钟
- 内存使用: 4-8GB RAM

### GPU模式（示例）
- 训练时间: ~2-5分钟
- 显存使用: 2-4GB VRAM
- **加速比**: 约 4-8x

## 验证GPU正在使用

运行时会看到以下信息：
```
[GPU Mode] Attempting to use GPU acceleration

CatBoost classifier parameters:
  task_type: GPU
  devices: 0
  ...
```

在训练过程中可以用 `nvidia-smi` 监控：
```bash
# 另开一个终端
watch -n 1 nvidia-smi
```

应该能看到：
- GPU利用率接近100%
- 显存使用在增加
- Python进程占用GPU

## 推荐配置

### 开发/调试阶段
```python
USE_GPU = False  # 使用CPU，方便调试
COMPARE_ALL_METHODS = False  # 只训练一个模型
```

### 正式训练阶段
```python
USE_GPU = True  # 使用GPU，快速训练
COMPARE_ALL_METHODS = True  # 比较所有方法
```

### 生产环境
```python
USE_GPU = True  # 如果有GPU
'iterations': 5000  # 更多迭代
'early_stopping_rounds': 1000  # 更耐心的早停
```

## 其他优化建议

1. **批量大小**: GPU模式下CatBoost会自动优化
2. **树深度**: GPU对深树支持更好，可以尝试 `depth=8-10`
3. **学习率**: GPU模式下可以稍微提高学习率加快训练

## 常见问题

**Q: 我没有GPU怎么办？**
A: 设置 `USE_GPU = False`，使用CPU模式。虽然慢一些，但功能完全相同。

**Q: GPU加速对所有阶段都有效吗？**
A: GPU只加速CatBoost训练。数据加载、SMOTE、特征提取仍在CPU上。

**Q: 需要修改其他代码吗？**
A: 不需要，只需设置 `USE_GPU = True` 即可。

**Q: 如何选择最佳参数？**
A: 先用小参数在GPU上快速实验，找到好的配置后再增加迭代次数。

