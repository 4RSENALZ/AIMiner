from PIL import Image
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig

# 本地模型路径
local_model_path = "/root/data1/data/wxy/AIminer/QwenQwen2.5-VL-72B-Instruct"

# -----------------------------------------------------------------------------
# 方案调整说明：
# 由于检测到该路径下是全量模型（非 GPTQ 预量化版），vLLM 无法直接以 gptq 模式加载。
# 为了在单卡 A6000 (48G) 上运行此 72B 模型，我们改用 transformers + bitsandbytes
# 进行在线 4-bit 量化加载。
# -----------------------------------------------------------------------------

# 配置 4-bit 量化参数
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True # 允许部分卸载到 CPU 以防显存溢出
)

print(f"正在加载模型: {local_model_path}")
print("正在使用 BitsAndBytes 进行 4-bit 在线量化加载 (适配单卡 A6000)...")

# 加载模型
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    local_model_path,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True
)

# 加载处理器
processor = AutoProcessor.from_pretrained(local_model_path, trust_remote_code=True)

# 准备输入数据
image_path = "/root/data1/data/wxy/AIminer/outerwilds.png"
try:
    input_image = Image.open(image_path).convert("RGB")
except FileNotFoundError:
    print(f"错误: 找不到图片文件 {image_path}")
    exit(1)

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": input_image},
            {"type": "text", "text": "描述这张图片的内容"},
        ],
    }
]

# 准备 prompt
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

# 处理输入数据
inputs = processor(text=text, images=input_image, return_tensors="pt").to("cuda")

print("开始生成...")
# 生成输出
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=512)

# 解码输出
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)
]
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"生成结果: {generated_text}")
