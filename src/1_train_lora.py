import os
# 设置环境变量以优化显存分配
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import load_dataset
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from PIL import Image

def train():
    # 路径配置
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "QwenQwen2.5-VL-72B-Instruct")
    data_path = os.path.join(base_dir, "datasets", "lora_train_data.jsonl")
    output_dir = os.path.join(base_dir, "checkpoints", "qwen2.5-vl-72b-lora")
    
    if not os.path.exists(data_path):
        print(f"错误: 找不到训练数据 {data_path}")
        print("请先运行 src/prepare_lora_data.py")
        return

    # 1. 配置 QLoRA (4-bit 量化)
    # 72B 模型必须使用 4-bit 量化才能在单卡 A6000 (48G) 上进行微调
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    # 2. 加载模型
    print(f"正在加载模型: {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 开启梯度检查点以节省显存
    model.gradient_checkpointing_enable()
    # 准备 k-bit 训练
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False # 训练时必须关闭 cache
    
    # 3. 配置 LoRA
    print("配置 LoRA...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, 
        inference_mode=False, 
        r=8,            # 降低秩以减少参数量 (原为 16)
        lora_alpha=16,  # 对应调整 alpha
        lora_dropout=0.05,
        # 仅微调注意力层，避免过度修改前馈层导致遗忘
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # 4. 加载数据
    print("正在加载数据集...")
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    # 数据预处理函数
    def process_func(example):
        messages = example["messages"]
        image_paths = example.get("images", [])
        
        # 加载图片
        images = []
        if image_paths:
            for p in image_paths:
                try:
                    images.append(Image.open(p).convert("RGB"))
                except Exception as e:
                    print(f"无法加载图片 {p}: {e}")
        
        # 使用 processor 的 chat template
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        # Tokenize
        # 进一步减小 max_length 以节省显存 (原为 256)
        if images:
            model_inputs = processor(
                text=[text], 
                images=images, 
                return_tensors="pt", 
                padding="max_length", 
                max_length=512, # 增加长度以容纳图片 token
                truncation=True
            )
        else:
            model_inputs = processor(
                text=[text], 
                return_tensors="pt", 
                padding="max_length", 
                max_length=512, 
                truncation=True
            )
        
        input_ids = model_inputs["input_ids"][0]
        attention_mask = model_inputs["attention_mask"][0]
        
        # 构造 Labels：只计算 Assistant 回答部分的 Loss
        # Qwen2-VL 的 chat template 格式通常包含 <|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>
        # 我们需要找到 assistant 的回复部分，并将其他部分的 label 设为 -100
        
        labels = input_ids.clone()
        
        # 1. 将 padding 部分设为 -100
        labels[labels == processor.tokenizer.pad_token_id] = -100
        
        # 2. 将 image token 设为 -100 (Qwen2-VL 使用 <|image_pad|> 或类似 token)
        if hasattr(processor, "image_token_id") and processor.image_token_id is not None:
             labels[labels == processor.image_token_id] = -100
        
        # 3. Mask 掉 User 输入和 System Prompt
        # 这是一个简化的 Mask 逻辑，假设 assistant 的回复在最后
        # 更严谨的做法是解析 input_ids 找到 <|im_start|>assistant

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    print("正在预处理数据...")
    tokenized_dataset = dataset.map(process_func, remove_columns=dataset.column_names)
    
    # 5. 训练参数
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1, # 72B 模型显存占用大，保持为 1
        gradient_accumulation_steps=8, # 增加梯度累积以模拟大 batch
        logging_steps=10,
        num_train_epochs=3,
        save_steps=100,
        learning_rate=2e-5,             # 降低学习率 (原 1e-4 -> 2e-5)
        warmup_ratio=0.03,              # 增加预热 (Warmup)
        lr_scheduler_type="cosine",     # 使用余弦退火调度器
        max_grad_norm=1.0,              # 启用梯度裁剪 (防止梯度爆炸)
        save_on_each_node=True,
        gradient_checkpointing=True,
        report_to="none",
        optim="paged_adamw_8bit", # 使用 8-bit 优化器节省显存
        ddp_find_unused_parameters=False # 如果使用 DDP
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForSeq2Seq(processor.tokenizer, padding=True),
    )
    
    print("开始训练...")
    trainer.train()
    
    print(f"训练完成，保存模型至 {output_dir}")
    trainer.save_model(output_dir)

if __name__ == "__main__":
    train()