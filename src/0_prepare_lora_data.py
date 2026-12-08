import json
import os
import glob

def convert_data():
    # 输入和输出路径
    base_dir = os.path.dirname(os.path.dirname(__file__))
    ner_input_path = os.path.join(base_dir, 'datasets', 'NERdata-QA.jsonl')
    cgs_dir = os.path.join(base_dir, 'datasets', 'cgs地质图数据')
    cgs_images_dir = os.path.join(cgs_dir, 'cgs_images')
    output_path = os.path.join(base_dir, 'datasets', 'lora_train_data.jsonl')
    
    print(f"正在转换数据...")
    print(f"  NER数据: {ner_input_path}")
    print(f"  CGS数据目录: {cgs_dir}")
    
    all_entries = []

    # 1. 处理 NERdata-QA.jsonl
    if os.path.exists(ner_input_path):
        with open(ner_input_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    instruction = data.get('instruction', '')
                    output = data.get('output', '')
                    
                    if isinstance(output, dict):
                        output_str = json.dumps(output, ensure_ascii=False)
                    else:
                        output_str = str(output)
                    
                    entry = {
                        "messages": [
                            {"role": "system", "content": "你是一个地质领域的专家，擅长从文本中提取地质实体。"},
                            {"role": "user", "content": instruction},
                            {"role": "assistant", "content": output_str}
                        ],
                        "images": [] # 无图片
                    }
                    all_entries.append(entry)
                except Exception as e:
                    print(f"跳过 NER 数据错误行: {e}")
    else:
        print(f"警告: 找不到 NER 数据文件 {ner_input_path}")

    # 2. 处理 CGS 地质图数据
    if os.path.exists(cgs_dir):
        json_files = glob.glob(os.path.join(cgs_dir, "*.json"))
        for json_file in json_files:
            filename = os.path.basename(json_file)
            if filename == "dataset_info.json": continue
            
            # 寻找对应的图片
            # 假设图片名与 json 文件名一致 (忽略大小写后缀)
            base_name = os.path.splitext(filename)[0]
            image_path = None
            
            # 尝试常见后缀
            for ext in ['.JPG', '.jpg', '.png', '.PNG']:
                potential_path = os.path.join(cgs_images_dir, base_name + ext)
                if os.path.exists(potential_path):
                    image_path = potential_path
                    break
            
            if not image_path:
                print(f"警告: 找不到 {filename} 对应的图片，跳过。")
                continue
                
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    content = json.load(f)
                    
                # content 应该是一个列表，包含对话对象
                if isinstance(content, list):
                    for item in content:
                        if "messages" in item:
                            msgs = item["messages"]
                            # 处理 <image> 标签
                            # Qwen-VL 训练时通常只需要提供图片路径，并在文本中保留 <image> 占位符
                            
                            entry = {
                                "messages": msgs,
                                "images": [image_path] # 记录图片绝对路径
                            }
                            all_entries.append(entry)
            except Exception as e:
                print(f"处理 CGS 文件 {filename} 出错: {e}")

    # 写入输出文件
    with open(output_path, 'w', encoding='utf-8') as f_out:
        for entry in all_entries:
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
                
    print(f"数据转换完成，共处理 {len(all_entries)} 条数据。")
    print(f"训练数据已保存至: {output_path}")

if __name__ == "__main__":
    convert_data()
