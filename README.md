# AI Miner｜大模型辅助地质找矿

面向地质图像与矿产知识分析的多模态原型项目。项目以 **Qwen2.5-VL-72B-Instruct** 为视觉语言模型，结合地质知识图谱，对输入地质图像进行特征提取、相关知识检索和辅助推理，并提供知识图谱可视化及 Gradio 演示界面。

> 本项目用于研究与演示，不构成正式地质勘查或矿产资源评价结论。模型生成内容需要由具备资质的地质专业人员复核。

## 功能概览

- **多模态地质图像分析**：从图像中提取地质代号、岩性和构造等线索。
- **地质知识图谱**：从地质文本中抽取实体关系，支持写入 Neo4j；Neo4j 不可用时可使用 NetworkX 内存图。
- **图谱增强推理**：根据图像提取的关键词查询图谱，将相关三元组与视觉信息结合，生成辅助分析结果。
- **LoRA/QLoRA 微调流程**：提供训练数据转换和 Qwen2.5-VL 4-bit LoRA 微调脚本。
- **图谱可视化和交互演示**：导出 PyVis HTML 图谱，并通过 Gradio 提供图像分析界面。

## 处理流程

```text
地质文本 / 图文数据 ──> 数据整理 ──> Qwen2.5-VL LoRA 微调（可选）
                                           │
                                           v
地质图像 ──> 视觉线索提取 ──> 知识图谱检索 ──> 多模态分析结果
                                      │
                                      └── Neo4j / NetworkX
```

## 目录结构

```text
.
├── src/
│   ├── 0_prepare_lora_data.py   # 整理 NER 与 CGS 图文数据为训练格式
│   ├── 1_train_lora.py          # Qwen2.5-VL LoRA/QLoRA 微调
│   ├── 2_knowledge_graph.py     # 地质关系抽取、图谱构建与 JSON 导出
│   ├── 3_visualize_kg.py        # 将 JSON 图谱生成 PyVis HTML
│   ├── 4_multimodal_fusion.py   # 图像线索、图谱检索与融合推理
│   ├── 5_webapp.py              # Gradio 交互演示
│   └── test_*.py                # 模型、Neo4j 等实验脚本
├── .gitattributes               # GitHub 语言统计配置（Python）
└── .gitignore
```

## 环境要求

- Python 3.10 或更新版本
- NVIDIA GPU、CUDA 及兼容的 PyTorch / bitsandbytes 环境（模型推理与训练使用 4-bit 量化）
- 运行图谱数据库模式时需要 Neo4j；也可以不安装 Neo4j，使用脚本中的 NetworkX 内存模式
- 本项目使用的 72B 模型规模很大，实际显存需求取决于量化、视觉模块、CPU offload 和输入分辨率。单卡运行可能较慢；请根据硬件评估，不要将 README 中的量化配置理解为任意显卡均可运行。

## 获取代码与模型

```bash
git clone https://github.com/4RSENALZ/AIMiner.git
cd AIMiner
```

仓库**不包含** Qwen2.5-VL-72B 模型权重、训练数据集或微调 checkpoint。将经授权获取的模型文件放在项目根目录的 `QwenQwen2.5-VL-72B-Instruct/`，或修改相关脚本中的 `model_path`。模型目录需要包含 Transformers 可识别的配置、权重和处理器文件。脚本默认从项目根目录读取该路径，不会自动下载大模型。

如需训练，还需按 `src/0_prepare_lora_data.py` 中的路径准备数据：

```text
datasets/
├── NERdata-QA.jsonl
└── cgs地质图数据/
    ├── *.json
    └── cgs_images/
        └── 与 JSON 文件同名的图像
```

数据集未随仓库发布。请按数据来源的授权与隐私要求自行准备，并确认数据格式与脚本读取字段一致。

## 安装依赖

仓库目前未提供锁定版本的 `requirements.txt`。建议先根据目标 CUDA 版本安装匹配的 PyTorch，再安装项目依赖；以下为主要 Python 包示例，具体版本需要结合 CUDA、驱动和 Transformers 模型支持情况验证：

```bash
pip install transformers datasets peft accelerate bitsandbytes
pip install torch pillow networkx pyvis gradio neo4j
```

若仅使用 NetworkX 内存图，可不安装 Neo4j Python Driver；若运行 `src/2_knowledge_graph.py` 并连接数据库，则需安装 Neo4j 并启动服务。

Neo4j 连接配置通过环境变量提供：

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USER='neo4j'
export NEO4J_PASSWORD='替换为你的密码'
```

Windows PowerShell 可使用 `$env:NEO4J_URI`、`$env:NEO4J_USER`、`$env:NEO4J_PASSWORD` 设置对应环境变量。请勿将真实密码提交到 Git。

## 运行方式

### 启动 Gradio 演示

在项目根目录执行：

```bash
python src/5_webapp.py
```

首次启动会从本地模型目录加载 Qwen2.5-VL-72B，加载耗时和资源占用较高。启动后按照终端输出的本地地址访问界面，并上传待分析的地质图像。

### 构建地质知识图谱

准备好脚本所需地质文本及模型后执行：

```bash
python src/2_knowledge_graph.py
```

脚本会抽取地质实体关系，并将图谱结果导出至 `src/knowledge_graph.json`；连接 Neo4j 时同时写入 Neo4j，否则使用 NetworkX 内存图。

### 生成图谱可视化

在 `src/knowledge_graph.json` 已生成后执行：

```bash
python src/3_visualize_kg.py
```

默认生成 `src/knowledge_graph_vis.html`，可用浏览器打开查看。

### 可选：准备训练数据与 LoRA 微调

```bash
python src/0_prepare_lora_data.py
python src/1_train_lora.py
```

数据转换脚本默认读取前文所示 `datasets/` 文件，训练脚本默认读取本地 72B 模型和 `datasets/lora_train_data.jsonl`，并将 LoRA 权重写入 `checkpoints/qwen2.5-vl-72b-lora/`。训练需要大量 GPU 显存、磁盘空间和运行时间；训练不是启动推理演示的必要步骤。

## 重要说明

- 模型权重、训练数据和 checkpoint 体积较大或受许可限制，因此不包含在 Git 仓库中。
- 仓库中的实验脚本可能含有针对特定服务器的本地路径或实验参数。正式运行前请检查并改为自己的模型、图像和数据路径。
- 默认 Neo4j 密码仅为本地示例配置，请通过环境变量设置安全密码。
- 地质图像识别、关系抽取及找矿推理可能产生遗漏或错误；结果应结合原始资料、现场信息及专业人员判断。

## 技术栈

Python、PyTorch、Transformers、Qwen2.5-VL、PEFT/LoRA、bitsandbytes、Neo4j、NetworkX、PyVis、Gradio。

## License

本仓库暂未附加开源许可证文件。使用、修改或再分发前，请先确认代码、数据集及 Qwen 模型各自适用的许可条款。
