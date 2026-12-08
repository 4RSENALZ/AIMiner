import os
# 设置环境变量以优化显存分配
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import torch
import re
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

def load_llm(model_path, lora_path=None):
    print(f"正在加载基座模型: {model_path}")
    
    # 检测显卡数量
    n_gpus = torch.cuda.device_count()
    print(f"检测到 {n_gpus} 张显卡可用")
    
    # 如果有多张显卡，关闭 CPU offload 以提高速度
    enable_cpu_offload = True
    if n_gpus > 1:
        print("多显卡模式: 关闭 CPU offload，全速运行！")
        enable_cpu_offload = False
    else:
        print("单显卡模式: 开启 CPU offload 以节省显存。")

    # 使用 BitsAndBytes 进行 4-bit 在线量化加载
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=enable_cpu_offload,
        llm_int8_skip_modules=["visual"] # 关键：跳过视觉模块量化以避免 meta tensor 错误
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    if lora_path:
        print(f"DEBUG: 正在检查 LoRA 路径: {lora_path}")
        if not os.path.exists(lora_path):
            print(f"DEBUG: 相对路径未找到: {lora_path}")
            # 尝试硬编码的绝对路径 (适配用户环境)
            alt_path = "/root/data1/data/wxy/AIminer/checkpoints/qwen2.5-vl-72b-lora"
            if os.path.exists(alt_path):
                print(f"DEBUG: 找到绝对路径: {alt_path}")
                lora_path = alt_path
            else:
                print("DEBUG: 绝对路径也不存在，将使用原始模型。")
                lora_path = None

    if lora_path and os.path.exists(lora_path):
        print(f"正在加载 LoRA 适配器: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        print("LoRA 权重加载成功！")
    else:
        print("使用原始基座模型。")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor

def extract_visual_cues(model, processor, image):
    """第一阶段：视觉解析，提取地质代号和关键特征"""
    print("正在进行第一阶段：视觉特征提取...")
    
    # 优化 Prompt：更直接、更简单的指令，并给出具体的 JSON 示例格式
    prompt = """
    请分析这张地质图。
    
    任务：
    1. 识别图中出现的地质代号（如 K1, J2, Q4, γδ 等）。
    2. 识别图例或图中的岩性名称（如 花岗岩, 砂岩, 石灰岩）。
    3. 识别构造特征（如 断层, 褶皱）。
    
    请直接输出一个 JSON 对象，不要包含 Markdown 标记（如 ```json）。
    格式示例：
    {
        "codes": ["K1", "J2"],
        "lithology": ["花岗岩", "砂岩"],
        "structures": ["断层"]
    }
    """
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text_input, images=image, return_tensors="pt").to(model.device)
    
    # 增加 repetition_penalty 防止重复，增加 temperature 增加多样性
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=1024,  # 增加长度以防截断
            repetition_penalty=1.2, # 惩罚重复
            temperature=0.7,      # 降低随机性，但保持一定灵活性
            do_sample=True        # 启用采样
        )
    
    input_len = inputs.input_ids.shape[1]
    output_text = processor.batch_decode(generated_ids[:, input_len:], skip_special_tokens=True)[0]
    
    print("\n" + "="*30)
    print("【DEBUG: 视觉模型原始输出】")
    print(output_text)
    print("="*30 + "\n")

    # 增强解析逻辑
    cues = {"codes": [], "lithology": [], "structures": []}
    try:
        # 1. 尝试提取 JSON
        # 寻找最外层的 {}
        json_match = re.search(r'\{[\s\S]*\}', output_text)
        if json_match:
            json_str = json_match.group()
            # 修复常见的 JSON 错误
            json_str = json_str.replace('，', ',').replace('“', '"').replace('”', '"')
            # 尝试修复未闭合的列表 (如果被截断)
            if json_str.count('[') > json_str.count(']'):
                json_str += ']}'
            if json_str.count('{') > json_str.count('}'):
                json_str += '}'
                
            try:
                cues = json.loads(json_str)
            except json.JSONDecodeError:
                print("  [警告] JSON 解析失败，尝试手动提取字段...")
                # 手动正则提取 lithology 列表内容
                lith_match = re.search(r'"lithology":\s*\[(.*?)\]', json_str, re.DOTALL)
                if lith_match:
                    lith_content = lith_match.group(1)
                    # 分割字符串，去除引号
                    items = re.findall(r'"([^"]*)"', lith_content)
                    if items: cues["lithology"] = items
                
                code_match = re.search(r'"codes":\s*\[(.*?)\]', json_str, re.DOTALL)
                if code_match:
                    code_content = code_match.group(1)
                    items = re.findall(r'"([^"]*)"', code_content)
                    if items: cues["codes"] = items

        else:
            # 2. 如果没有 JSON，尝试用正则暴力提取
            # 提取大写字母+数字的代号 (如 K1, J2)
            codes = re.findall(r'\b[A-Z][a-z]?\d?\b', output_text)
            # 过滤掉常见的非代号单词
            codes = [c for c in codes if len(c) < 4 and c not in ["The", "In", "Of", "And", "To"]]
            if codes: cues["codes"] = list(set(codes))
            
            # 扩展岩性关键词列表
            common_rocks = [
                "花岗岩", "砂岩", "灰岩", "页岩", "玄武岩", "闪长岩", "片麻岩", "大理岩", 
                "粘土", "亚砂土", "砾石", "沉积物", "泥岩", "白云岩", "安山岩", "流纹岩"
            ]
            found_rocks = [r for r in common_rocks if r in output_text]
            if found_rocks: cues["lithology"] = list(set(found_rocks))
            
    except Exception as e:
        print(f"  [警告] 视觉解析完全失败: {e}")
    
    return cues, output_text

def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "QwenQwen2.5-VL-72B-Instruct")
    lora_path = os.path.join(base_dir, "checkpoints", "qwen2.5-vl-72b-lora")
    
    # 自动查找图片
    image_dir = os.path.join(base_dir, "datasets", "cgs地质图数据", "cgs_images")
    if not os.path.exists(image_dir):
        image_dir = os.path.join(base_dir, "datasets", "cgs地质图数据")
    
    image_path = None
    # 优先找 J4706.JPG
    potential_path = os.path.join(image_dir, "J4706.JPG")
    if os.path.exists(potential_path):
        image_path = potential_path
    else:
        # 随便找一张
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
    
    # 加载模型 (带 LoRA)
    model, processor = load_llm(model_path, lora_path)
    
    # 加载图片
    image = Image.open(image_path).convert("RGB")
    # 缩放图片
    max_dimension = 1280
    if max(image.size) > max_dimension:
        scale = max_dimension / max(image.size)
        new_size = (int(image.width * scale), int(image.height * scale))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    # 执行视觉提取
    cues, raw_text = extract_visual_cues(model, processor, image)
    
    print("\n" + "="*50)
    print("《视觉识别结果》")
    print("="*50)
    print(json.dumps(cues, ensure_ascii=False, indent=4))

if __name__ == "__main__":
    main()
