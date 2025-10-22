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

聪明的GPT啊，请详细列举catboost的全部参数，并说明每个参数的具体总用，最后再总结20个常用的参数及推荐一下该如何设置它们
ChatGPT 说：
已思考 52s

下面这份清单按 CatBoost 官方文档把训练/推理相关超参数分组罗列，并给出每个参数的用途说明；最后我再给出20 个最常用参数的实战推荐设置（含二分类/回归/排序、CPU/GPU、小样本/大样本、强类不平衡、重类别特征等场景）。为确保最新与完整性，我已核对官方参数页与相关小节。
catboost.ai
+3
catboost.ai
+3
catboost.ai
+3

一、通用训练参数（Common）

loss_function（别名 objective）：训练优化的目标函数，同时决定任务类型（回归/分类/多分类/排序等）。许多 metric 支持内联参数，如 AUC:type=Classic。
catboost.ai

custom_metric：额外监控但不优化的度量（可多选）。
catboost.ai

eval_metric：用于早停与最佳模型选择的度量，支持内联参数格式 <Metric>:param=value;...。
catboost.ai

iterations（别名 n_estimators/num_boost_round/num_trees）：最多建树数。
catboost.ai

learning_rate（别名 eta）：学习率/步长缩放。
catboost.ai

random_seed（别名 random_state）：随机种子。
catboost.ai

l2_leaf_reg（别名 reg_lambda）：叶子值的 L2 正则系数。
catboost.ai

采样/Bagging 相关：

bootstrap_type：采样方式（如 Bayesian、Poisson、Bernoulli 等）。

bagging_temperature：Bayesian bootstrap 温度（越大越“保守/多样”）。

subsample：行采样比例。

sampling_frequency：抽样频率（按对象/按权重）。

sampling_unit：抽样单位（Object/Group 等）。

mvs_reg：在重要性采样与伯努利采样间平衡的系数。
catboost.ai

模型选择/过拟合控制：

use_best_model：保存验证集最优迭代数的前缀模型。

best_model_min_trees：最优模型的最少树数下限。
catboost.ai

树结构/复杂度：

depth（别名 max_depth）：树深。

grow_policy：树生长策略（如 SymmetricTree，Lossguide 等）。

min_data_in_leaf（别名 min_child_samples）：每叶最少样本数。

max_leaves（Lossguide 独有）：每棵树最大叶子数。
catboost.ai

特征选择/随机性：

ignored_features：忽略的特征索引/名。

one_hot_max_size：小基数类别特征直接 One-Hot 的上限。

has_time：遵循输入顺序（启用 ordered boosting，不打乱）。

rsm（别名 colsample_bylevel）：按层特征子抽样比例。

random_strength：分裂评分中的随机噪声强度，用于抗过拟合。
catboost.ai

缺失值与量化：

nan_mode：缺失值处理模式。

input_borders/output_borders：自定义量化边界读/写。
catboost.ai

叶子值估计：

leaf_estimation_method：叶值估计（Newton / Gradient 等）。

leaf_estimation_iterations：每棵树叶估计迭代步数。

leaf_estimation_backtracking：叶估计回溯策略。
catboost.ai

折分/近似：

fold_len_multiplier、approx_on_full_history：折分长度与近似计算策略。
catboost.ai

类别权重与不平衡：

class_weights：各类别权重。

auto_class_weights：自动权重（Balanced/SqrtBalanced）。

scale_pos_weight：二分类中正类权重放大。
catboost.ai

推进方式与不确定性：

boosting_type：boosting 方案（含 ordered）。

boost_from_average：以最佳常数初始化近似。

langevin/diffusion_temperature/posterior_sampling：SGLB/扩散温度/后验抽样以输出不确定性更友好的估计。
catboost.ai

约束与惩罚：

score_function：分裂打分类型。

monotone_constraints：对数值特征施加单调性约束（-1/0/1）。

feature_weights：分裂打分的特征乘权。

first_feature_use_penalties / per_object_feature_penalties / penalties_coefficient：首次使用或按对象使用的特征惩罚项总括系数。

fixed_binary_splits：固定某些二值特征置于树顶层。

model_shrink_rate / model_shrink_mode：整体模型随迭代衰减策略。
catboost.ai

二、CTR / 类别特征高级设置

simple_ctr：单一类别特征的目标统计（含阈值/平滑等描述）。

combinations_ctr：类别特征组合的 CTR 统计设置。

per_feature_ctr：对某些特征施加与众不同的 CTR 描述。

ctr_target_border_count：目标量化边界数（用于 CTR）。

counter_calc_method：Counter CTR 的计算模式。

max_ctr_complexity：可组合的最多特征数。

ctr_leaf_count_limit：带类别的叶子上限（超出会丢弃部分叶）。

store_all_simple_ctr：在排除候选时是否保留所有 simple CTR。

final_ctr_computation_mode：最终 CTR 的计算时机/模式。
catboost.ai

三、量化（数值特征离散化）

target_border：将回归目标二值化的边界（便于使用某些分类损失）。

border_count（别名 max_bin）：数值特征分桶个数。

feature_border_type：量化方式（如 Median, Uniform, GreedyLogSum 等）。

per_float_feature_quantization：对特定数值特征的量化描述。
catboost.ai

四、文本特征（仅 Python/CLI）

tokenizers：分词器配置。

dictionaries：词典配置。

feature_calcers：文本衍生特征计算器（如 BoW, BM25, NaiveBayes 等）。

text_processing：JSON 打包上述三类配置的一揽子说明。
catboost.ai

五、过拟合检测/早停

early_stopping_rounds：直接以 Iter 模式的早停回合数。

od_type：IncToDec / Iter 两种早停器。

od_pval：IncToDec 模式下的阈值（>0 启用）。

od_wait：到最优点后继续训练的容忍迭代数（含两种模式下不同语义）。
catboost.ai
+2
catboost.ai
+2

六、性能/设备

thread_count：CPU 训练线程数。

used_ram_limit：尝试限制 CPU 内存用量。

task_type：CPU / GPU。

devices：使用的 GPU 编号。

gpu_ram_part：单机训练占用的 GPU 显存比例。

pinned_memory_size：每 GPU 的锁页内存大小。

gpu_cat_features_storage：GPU 上类别特征存储模式。

data_partition：多 worker 下数据划分策略。
catboost.ai

七、输出/日志/快照

logging_level：日志级别。

metric_period：每隔多少迭代计算一次度量（可加速）。

verbose（别名 verbose_eval）：是否打印迭代日志/频率。

train_dir：训练产生文件的目录。

model_size_reg：模型体积正则，仅对含类别特征的模型常用。

allow_writing_files：是否允许写分析/快照文件。

save_snapshot / snapshot_file / snapshot_interval：断点续训快照。

roc_file：ROC 曲线点的输出文件名。
catboost.ai

八、多分类设置

classes_count：最大类别标签 +1（确定类别数）。

（CLI 专属）class_names：类别名称重映射。
catboost.ai

九、指标/目标的选择参考（速览）

官方“Objectives and metrics”页面列出了分类、回归、多分类、排序等任务可用的损失与评估（如 Logloss, CrossEntropy, RMSE, MAE, Quantile, AUC, MAP, NDCG, YetiRank 等），多数支持可选参数（阈值/平均方式/类型）。实际选择应与你的任务及早停度量一致。
catboost.ai
+2
catboost.ai
+2

十、（CLI 专属）输入文件相关参数（简列）

--learn-set、--test-set、--column-description、--learn-pairs、--test-pairs、--learn-group-weights、--test-group-weights、--learn-baseline、--test-baseline、--delimiter、--has-header、--params-files 等。Python/R 一般不直接用到。
catboost.ai

✅ 20 个最常用参数与推荐设置（含理由）

注：以下为经验性默认，请结合验证集网格/贝叶斯/Optuna 再细化。官方调参指南也推荐“大迭代 + 早停 + 保存最优”的套路。
catboost.ai

loss_function

二分类：Logloss（校准好）或 CrossEntropy；不平衡可配合 AUC 做 eval_metric。

回归：RMSE（默认）、对鲁棒误差用 MAE/Quantile:alpha=0.9。

排序：YetiRank/YetiRankPairwise/PairLogit. 
catboost.ai
+1

eval_metric

与任务一致：如二分类用 AUC/Logloss，回归用 RMSE/R2，排序用 NDCG:top=10。用于早停与 use_best_model。
catboost.ai

iterations：2000–10000（配合早停）。理由：给足搜索空间，早停裁剪到最佳前缀。
catboost.ai

early_stopping_rounds：100–500（小数据 100，大数据 200–500）。简单直接启用 Iter 模式。
catboost.ai

use_best_model：True（有验证集时）。输出仅含前 k 棵最优子模型。
catboost.ai

learning_rate：

首调：0.03（经典稳健）；

大样本或高噪声：0.02；

小样本：可以略大 0.05，但需要更强正则与早停。
catboost.ai

depth：

CPU：6–10 常见；

GPU：8 起步；

高维稠密数值特征可偏深（8–10），极多类别/高噪可降到 6 控制方差。
catboost.ai

l2_leaf_reg：

起点 3–5；过拟合上升到 8–20。越大越强正则。
catboost.ai

random_strength：

1–5 常见；若验证曲线与训练严重偏离，适当增大以防过拟合。
catboost.ai

bagging_temperature（bootstrap_type=Bayesian 默认）

0.2–1.0：中等随机性；

极不平衡/噪声大：1–2。
catboost.ai

subsample（若用 Poisson/Bernoulli 等）

0.7–0.9；样本巨大且噪声高可降到 0.5–0.7。
catboost.ai

rsm（列抽样）

0.8–1.0；高相关/高维时取 0.5–0.8 有益。
catboost.ai

one_hot_max_size

小基数类别多时取 10–50；其余走 CTR 更稳。
catboost.ai

border_count（数值特征分桶）

默认够用；强非线性数值多可试 128–255；超大取值域且噪声高可降到 64。
catboost.ai

nan_mode

有真实缺失：Min（缺失走最小侧）通常稳；量化前请保留 NaN。
catboost.ai

class_weights / auto_class_weights / scale_pos_weight（二分类不平衡）

快速法：auto_class_weights='Balanced'；

更可控：手工给 class_weights=[w0,w1] 或 scale_pos_weight≈N_neg/N_pos。
catboost.ai

grow_policy

默认对称树即可；

大特征+稀疏/排序任务可试 Lossguide 并配 max_leaves=31–255。
catboost.ai

leaf_estimation_method

二分类/回归：Newton 通常收敛快；噪声大或梯度不稳定用 Gradient 更稳。
catboost.ai

早停细化：od_type + od_wait / od_pval

简单：只用 early_stopping_rounds；

进阶：od_type='Iter', od_wait=200 或 od_type='IncToDec', od_pval=0.01, od_wait=50。
catboost.ai

设备与并行：task_type / devices / thread_count

GPU 可显著提速（NVIDIA Driver ≥ 450.x），多 GPU 用 devices='0,1'；CPU 下把 thread_count 设为物理核心数或略小于之。
catboost.ai

小结（如何落地一套“稳妥默认模板”）

二分类（中等规模、类别特征较多，GPU 可用）

CatBoostClassifier(
    loss_function="Logloss", eval_metric="AUC",
    iterations=8000, learning_rate=0.03, depth=8,
    l2_leaf_reg=8, random_strength=2,
    bootstrap_type="Bayesian", bagging_temperature=0.5,
    one_hot_max_size=20, rsm=0.9, nan_mode="Min",
    auto_class_weights="Balanced",
    task_type="GPU", devices="0",
    early_stopping_rounds=200, use_best_model=True, verbose=200
)


回归（数值特征主导，CPU 环境）
loss_function="RMSE", iterations=5000, lr=0.03, depth=8, l2_leaf_reg=5, rsm=0.8, border_count=128, early_stopping_rounds=200, thread_count=<物理核>, use_best_model=True。

Learning-to-Rank（有组/对信息）
loss_function="YetiRank", eval_metric="NDCG:top=10", iterations=10000, lr=0.03, depth=8, grow_policy="Lossguide", max_leaves=63, early_stopping_rounds=300，并正确提供 GroupId/Pairs。
catboost.ai

想要更系统化调参，可按官方建议：固定较小 learning_rate（0.02–0.03）+ 拉高 iterations（几千）+ 开早停 + 打开 use_best_model，再在 {depth, l2_leaf_reg, random_strength, bagging_temperature, rsm, border_count} 上做网格/贝叶斯搜索。
catboost.ai

如果你告诉我你的任务类型/数据规模（样本数×特征数）/类别特征比例与基数/是否 GPU，我可以直接给出一份参数字典与Optuna 搜索空间，贴到你的训练脚本即可跑。

您说：
现在我是一个多分类的任务（9分类），每个样本的特征维度为76，我觉得这些特征仍然不够，请帮我在你所给出的小结设置下开个catboost的自动特征衍生。

    catboost_params = {
        'iterations': 5000,
        'depth': 9,
        'learning_rate': 0.01,
        'loss_function': 'MultiClass',
        'random_seed': random_state,
        'verbose': 100,
        'early_stopping_rounds': 1000,
    }
    
ChatGPT 说：

好的！CatBoost 里“自动特征衍生”主要体现在两块：

类别/文本特征派生：通过 CTR（目标统计）与类别组合、文本特征计算器自动生成高阶特征；

树内交互：通过更深的对称树与更细的数值分桶自动捕捉数值特征之间的非线性交互（虽然不是显式造新列，但等价于大量交互特征）。

你给的是 9 类多分类、76 维特征。下面给你三套“直接可用”的参数与用法（按你现有的 catboost_params 直接增补即可），分别对应：只有数值特征 / 有类别特征 / 有文本特征。你按你的数据情况选其一（或组合）。

A) 仅“数值特征”的自动派生（靠更细分桶 + 更深树捕获交互）
catboost_params = {
    'iterations': 5000,
    'depth': 10,                      # 稍加深，提升高阶交互容量
    'learning_rate': 0.01,
    'loss_function': 'MultiClass',
    'classes_count': 9,               # 明确类别数
    'random_seed': random_state,
    'verbose': 100,
    'early_stopping_rounds': 1000,

    # 让数值特征的离散化更“细”，间接增加可用的派生分割
    'border_count': 254,              # 数值分桶更细（默认一般128）
    'feature_border_type': 'GreedyLogSum',

    # 适度列/行随机化，增加结构多样性（相当于衍生更多不同的分裂组合）
    'rsm': 0.9,                       # 列采样
    'bootstrap_type': 'Bayesian',
    'bagging_temperature': 0.5,

    # 抗过拟合的轻正则
    'l2_leaf_reg': 6,
    'random_strength': 2,
}


说明：对纯数值数据，CatBoost 本身不会显式造“多项式/比值”这类新列，但更细的分桶 + 更深的对称树会自动形成大量“阈值×阈值”的高阶交互路径，效果等价于自动特征交互。

B) 有“类别特征”的自动派生（CTR + 类别组合是关键）

1）先把类别列索引告知 Pool（这一步必不可少，否则不会触发 CTR 派生）：

from catboost import Pool, CatBoostClassifier

cat_features = [idx1, idx2, ...]     # 你的类别特征列索引
train_pool = Pool(X_train, y_train, cat_features=cat_features)
valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)


2）在你的参数上开启/增强 CTR 与组合 CTR（无需手写组合，CatBoost 会按复杂度上限自动尝试）：

catboost_params = {
    'iterations': 5000,
    'depth': 9,
    'learning_rate': 0.01,
    'loss_function': 'MultiClass',
    'classes_count': 9,
    'random_seed': random_state,
    'verbose': 100,
    'early_stopping_rounds': 1000,

    # —— 自动特征衍生的关键：CTR 与类别组合 ——
    'one_hot_max_size': 20,           # 小基数直接 OHE，其余走 CTR 更稳定
    'max_ctr_complexity': 3,          # 允许到三元组合（1/2/3元组合自动尝试）
    'ctr_target_border_count': 2,     # 目标离散的边界数（多分类建议>1）
    # 可选：限制叶子计数防爆内存（大类目时有用）
    # 'ctr_leaf_count_limit': 1000000,

    # 数值侧也细一点分桶，配合树去捕捉交互
    'border_count': 254,
    'feature_border_type': 'GreedyLogSum',

    # 轻正则 + 多样性
    'bootstrap_type': 'Bayesian',
    'bagging_temperature': 0.5,
    'rsm': 0.9,
    'l2_leaf_reg': 6,
    'random_strength': 2,
}


3）训练：

model = CatBoostClassifier(**catboost_params)
model.fit(train_pool, eval_set=valid_pool, use_best_model=True)


说明：

max_ctr_complexity=3 会让 CatBoost 自动尝试单特征 CTR + 二元组合 CTR + 三元组合 CTR，这就是“自动特征衍生”的核心来源之一。

one_hot_max_size 将小基数做 OHE，其余交给 CTR，能得到平滑且抗过拟合的类别派生特征。

记得一定通过 Pool(..., cat_features=...) 声明类别列，否则以上 CTR 设置不会生效。

C) 有“文本特征”的自动派生（BoW / BM25 / NaiveBayes 等）

1）同样先用 Pool 标注 text_features：

text_features = [tidx1, tidx2, ...]
train_pool = Pool(X_train, y_train, text_features=text_features)
valid_pool = Pool(X_valid, y_valid, text_features=text_features)


2）开启文本派生计算器（自动从文本造特征，再与树/类别一并使用）：

catboost_params = {
    'iterations': 5000,
    'depth': 9,
    'learning_rate': 0.01,
    'loss_function': 'MultiClass',
    'classes_count': 9,
    'random_seed': random_state,
    'verbose': 100,
    'early_stopping_rounds': 1000,

    # 文本派生：常用计算器
    'text_processing': {
        'tokenizers': [{'name': 'Space', 'tokenizer_id': 'Space'}],
        'dictionaries': [{'dictionary_id': 'Unigram', 'max_dictionary_size': 50000}],
        'feature_calcers': [
            {'calcer_type': 'BoW'},
            {'calcer_type': 'BM25'},
            {'calcer_type': 'NaiveBayes'}
        ]
    },

    # 数值侧分桶 + 常规正则
    'border_count': 254,
    'feature_border_type': 'GreedyLogSum',
    'bootstrap_type': 'Bayesian',
    'bagging_temperature': 0.5,
    'rsm': 0.9,
    'l2_leaf_reg': 6,
    'random_strength': 2,
}

额外小贴士（多分类稳健度量 & 训练细节）

eval_metric 建议设为 'MultiClass' 或 TotalF1（若类别失衡更关心宏平均）：

catboost_params['eval_metric'] = 'MultiClass'  # 或 'TotalF1:average=Macro'


有明显类不平衡时再加：auto_class_weights='Balanced'。

如果显存/内存允许，iterations 可以更大（如 8000–10000）+ 早停，让自动派生的组合有更大搜索空间。

若你有 GPU：加上 task_type='GPU', devices='0'，多分类 CTR/组合会更快。

如果你告诉我哪些列是类别 / 文本（给出列名或索引），我可以把上面 B/C 套件直接填好为一份可运行的完整训练脚本（含 Pool 构造、eval_metric、模型保存与推理范例），再顺手给一个 Optuna 搜索空间 专门去调 depth / l2_leaf_reg / max_ctr_complexity / bagging_temperature / rsm / border_count。