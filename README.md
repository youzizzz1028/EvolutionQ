# 题目质量评估系统

这是一个用于评估数学题目质量的系统，支持多种大模型对题目进行质量评估和分类。

## 系统概述

本系统包含两个主要模块：
- **题目评估器** (`question_critic.py`)：调用大模型评估题目质量
- **结果分析器** (`result_analyzer.py`)：分析评估结果并生成报告

## 文件结构

```
src/
├── question_critic.py      # 题目评估器
├── result_analyzer.py      # 结果分析器
├── patch_evaluation_data.py # 数据补丁程序
├── batch_evaluate_models.ps1 # 批量评估脚本
└── llm.py                 # LLM服务接口

data/
├── items.jsonl           # 原始真题数据
├── items_pos.jsonl       # 高质量合成题目
├── items_neg.jsonl       # 低质量合成题目
└── critic/               # 评估结果目录
    ├── {model_name}_evaluations.jsonl  # 评估结果数据
    ├── {model_name}_metrics.md         # 单个模型报告
    ├── comparison_report.md            # 模型比较报告
    └── defect_analysis.md              # 缺陷类型分析
```

## 使用方法

### 1. 单个模型评估

```bash
cd src

# 评估单个模型
python question_critic.py --model gpt-4o --workers 5

# 生成分析报告
python result_analyzer.py --model gpt-4o
```

### 2. 批量模型评估（推荐）

使用PowerShell脚本批量评估多个模型：

```powershell
cd src

# 运行批量评估（默认参数）
.\batch_evaluate_models.ps1

# 指定工作线程数
.\batch_evaluate_models.ps1 -Workers 10

# 指定自定义目录
.\batch_evaluate_models.ps1 -DataDir "../data" -CriticDir "../data/critic"
```

### 3. 支持的模型

当前支持的模型：
- `gpt-4o` (已测试)
- `gemini-3-flash-preview`
- `claude-opus-4-5-20251101-c`
- `glm-4.5`
- `deepseek-chat`

### 4. 数据补丁

如果现有评估数据缺少类型字段，可以运行补丁程序：

```bash
cd src
python patch_evaluation_data.py
```

## 输出文件说明

### 评估结果文件 (`{model_name}_evaluations.jsonl`)
- 包含每个题目的详细评估结果
- 格式：JSON Lines格式，每行一条记录

### 单个模型报告 (`{model_name}_metrics.md`)
- 总体评估指标（准确率、F1分数、Kappa系数）
- 分类评估效果（真题、高质量合成、低质量合成）
- 详细分类指标（Precision、Recall、TP、FP、FN）

### 比较报告 (`comparison_report.md`)
- 所有模型的性能比较
- 包含总体指标和分类指标对比

### 缺陷分析报告 (`defect_analysis.md`)
- 分析被识别为非真题的题目的缺陷类型分布

## 评估指标说明

### 分类标签
- **真实标签**：1=真题，0=非真题（合成题目）
- **预测标签**：1=模型认为是真题，0=模型认为是非真题

### 评估维度
1. **逻辑严密性**：题目逻辑是否完整、无矛盾
2. **情境契合度**：情境是否内嵌（必须理解情境才能解题）
3. **知识点适配度**：考察知识点是否准确
4. **素养适配度**：是否达到标注的素养要求
5. **年级适配度**：是否适合目标年级

### 缺陷类型
- 逻辑死循环
- 条件缺失
- 答案错误
- 考察知识点不准确
- 素养不一致
- 情境和问题不相关

## 注意事项

### 1. 环境要求
- Python 3.7+
- 必要的Python包：`scikit-learn`, `tqdm`
- PowerShell 5.0+（用于批量脚本）

### 2. 数据准备
确保以下数据文件存在：
- `data/items.jsonl`：原始真题数据
- `data/items_pos.jsonl`：高质量合成题目
- `data/items_neg.jsonl`：低质量合成题目

### 3. API配置
确保在 `src/llm.py` 中正确配置了各个模型的API密钥和访问方式。

### 4. 性能优化
- 使用多线程加速评估过程（默认5个线程）
- 支持断点重续，避免重复评估
- 批量评估时建议按模型性能顺序排列

## 故障排除

### 常见问题

1. **F1分数为0**
   - 可能是类别不平衡导致，已修复计算逻辑
   - 运行补丁程序更新现有数据

2. **模型评估失败**
   - 检查API密钥配置
   - 确认模型名称正确
   - 检查网络连接

3. **文件不存在错误**
   - 确认数据文件路径正确
   - 运行前创建必要的目录

### 日志查看
所有操作都有详细的日志输出，可以查看控制台输出了解执行状态。

## 扩展开发

### 添加新模型
在 `src/llm.py` 中添加新模型的支持，然后在批量脚本中更新模型列表。

### 自定义评估维度
修改 `question_critic.py` 中的 `generate_critic_prompt` 方法来自定义评估维度。

### 添加新指标
在 `result_analyzer.py` 的 `calculate_metrics` 方法中添加新的评估指标计算。
