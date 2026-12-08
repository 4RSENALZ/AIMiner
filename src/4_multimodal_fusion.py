import os
# 设置环境变量以优化显存分配
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import torch
import re
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

# 尝试导入 neo4j
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False

# Neo4j 配置
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687") 
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def load_llm(model_path):
    print(f"正在加载模型: {model_path}")
    n_gpus = torch.cuda.device_count()
    print(f"检测到 {n_gpus} 张显卡可用")

    enable_cpu_offload = True
    if n_gpus > 1:
        print("多显卡模式: 关闭 CPU offload，全速运行！")
        enable_cpu_offload = False
    else:
        print("单显卡模式: 开启 CPU offload 以节省显存。")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=enable_cpu_offload,
        llm_int8_skip_modules=["visual"]
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True
    )

    # 尝试加载 LoRA 权重
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lora_path = os.path.join(base_dir, "checkpoints", "qwen2.5-vl-72b-lora")
    if os.path.exists(lora_path):
        try:
            model = PeftModel.from_pretrained(model, lora_path)
            print("LoRA 权重加载成功！")
        except Exception as e:
            print(f"LoRA 加载失败: {e}")
    else:
        print("未检测到 LoRA 权重，使用原始模型。")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor

def query_knowledge_graph(keywords):
    """基于关键词查询 Neo4j 知识图谱"""
    if not NEO4J_AVAILABLE:
        return "（未连接 Neo4j，无法检索知识）", []
    
    knowledge_snippets = []
    triples = []
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as session:
            for keyword in keywords:
                if len(keyword) < 2: 
                    continue
                result = session.run(
                    """
                    MATCH (n:Entity)-[r]-(neighbor)
                    WHERE n.name CONTAINS $keyword
                    RETURN n.name AS head,
                           coalesce(r.type, type(r)) AS relation,
                           neighbor.name AS tail
                    LIMIT 5
                    """,
                    keyword=keyword
                )
                for record in result:
                    head = record['head']
                    rel  = record['relation']   # 优先返回属性 r.type，否则返回关系类型
                    tail = record['tail']
                    rel_str = f"{head} --[{rel}]--> {tail}"
                    knowledge_snippets.append(rel_str)
                    triples.append({"head": head, "relation": rel, "tail": tail})
        driver.close()
    except Exception as e:
        print(f"  [KG错误] 查询失败: {e}")
        return "", []
    
    return "\n".join(knowledge_snippets), triples

def extract_visual_text(model, processor, image):
    """识别图像中的所有文字"""
    prompt = "请识别这张地质图中的所有文字，并完整输出。"
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]}
    ]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text_input, images=image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=65536)
    input_len = inputs.input_ids.shape[1]
    output_text = processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0]

    print("\n【DEBUG: 模型识别到的文字】\n")
    print(output_text)
    return output_text

def mineral_reasoning_pipeline(model, processor, image_input):
    # 加载图片
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    else:
        image = image_input.convert("RGB")

    # Stage 1: 识别文字
    visual_text = extract_visual_text(model, processor, image)

    # Stage 2: 拆分文字作为关键词
    raw_keywords = re.split(r'[\s,.;:()\[\]<>\"“”]+', visual_text)
    search_keywords = [kw for kw in raw_keywords if len(kw) >= 2]
    search_keywords = list(set(search_keywords))
    print(f"正在基于识别文字检索知识图谱: {search_keywords[:20]}...")

    # Stage 3: 图谱检索
    kg_context, kg_triples = query_knowledge_graph(search_keywords)
    if not kg_context:
        kg_context = "(未检索到相关图谱知识，将仅依赖视觉信息)"

    # Stage 4: 融合推理
    final_prompt = f"""
    你是一个资深找矿专家。请结合“视觉识别文字”和“地质知识库”进行综合推断。

    【视觉识别文字】
    {visual_text}

    【知识图谱检索】
    {kg_context}

    【任务】
    请撰写一份《成矿潜力预测报告》，并在分析中显式引用知识图谱中的三元组信息。
    **第一部分：基本信息**
    请首先识别并输出以下地图元数据（如果图中可见）：
    - **图幅名称**
    - **比例尺**
    - **经纬度范围**
    
    **第二部分：地质背景与成矿分析**
    1. **地质背景分析**：
       - 结合视觉看到的分布和图谱中的地层/岩性描述。
       - **必须具体引用**：例如“图中识别出的 K1 地层，在知识图谱中被描述为...”
    2. **成矿有利度**：
       - 分析图中的构造（如断裂）与图谱中提到的矿产（如“包含矿物”）的空间关联。
       - **必须具体引用**：例如“图谱显示花岗岩通常包含磁铁矿，而图中花岗岩区域发育了多条断裂...”
    3. **预测结论**：
       - 该区域最可能存在什么矿产？潜力如何？
    
    请逻辑严密，**务必在分析中显式引用【知识图谱检索】中的具体三元组信息**，不要泛泛而谈。
    """
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": final_prompt}
        ]}
    ]
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text_input, images=image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=5000)
    input_len = inputs.input_ids.shape[1]
    final_report = processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0]

    return final_report, kg_triples

def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "QwenQwen2.5-VL-72B-Instruct")

    # 自动查找图片
    image_dir = os.path.join(base_dir, "datasets", "cgs地质图数据", "cgs_images")
    if not os.path.exists(image_dir):
        image_dir = os.path.join(base_dir, "datasets", "cgs地质图数据")

    image_path = None
    potential_path = os.path.join(image_dir, "J4706.JPG")
    if os.path.exists(potential_path):
        image_path = potential_path
    else:
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".JPG") or file.endswith(".png"):
                    image_path = os.path.join(root, file)
                    break
            if image_path: break

    if not image_path:
        print("错误: 未找到任何图片文件。")
        return

    print(f"目标图片: {image_path}")
    model, processor = load_llm(model_path)

    report, _ = mineral_reasoning_pipeline(model, processor, image_path)

    print("\n" + "="*50)
    print("《智能找矿预测报告》")
    print("="*50)
    print(report)

    output_file = os.path.join(os.path.dirname(__file__), 'final_mineral_prediction_v3.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n报告已保存至: {output_file}")

if __name__ == "__main__":
    main()
