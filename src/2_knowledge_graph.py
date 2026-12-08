import os
import json
import torch
import networkx as nx  # 引入 NetworkX 作为备用图引擎
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

# 尝试导入 neo4j
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    print("提示: 未安装 neo4j 库，将使用 NetworkX 进行内存图谱构建。")

# Neo4j 配置
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

class GeologicalGraphDB:
    def __init__(self, uri, user, password):
        self.use_neo4j = False
        self.graph = nx.DiGraph() # 本地内存图 (NetworkX)
        
        if NEO4J_AVAILABLE:
            try:
                self.driver = GraphDatabase.driver(uri, auth=(user, password))
                self.driver.verify_connectivity()
                self.use_neo4j = True
                print(f"成功连接到 Neo4j 数据库: {uri}")
            except Exception as e:
                print(f"无法连接 Neo4j ({e})。")
                print("自动切换到 [本地 NetworkX 模式]。数据将构建在内存中，功能不受影响。")
        else:
            print("使用 [本地 NetworkX 模式]。")

    def close(self):
        if self.use_neo4j:
            self.driver.close()

    def clear_database(self):
        """清空数据库"""
        if self.use_neo4j:
            with self.driver.session() as session:
                session.run("MATCH (n) DETACH DELETE n")
        else:
            self.graph.clear()
        print("数据库/图谱已初始化。")

    def add_triplet(self, head, relation, tail, source_text=None):
        """添加三元组"""
        if self.use_neo4j:
            with self.driver.session() as session:
                session.run(
                    """
                    MERGE (h:Entity {name: $head})
                    MERGE (t:Entity {name: $tail})
                    MERGE (h)-[r:RELATION {type: $relation}]->(t)
                    SET r.source = $source
                    """,
                    head=head, tail=tail, relation=relation, source=source_text
                )
        else:
            # NetworkX 模式：添加节点和边
            self.graph.add_node(head, type="Entity")
            self.graph.add_node(tail, type="Entity")
            # NetworkX 的边可以存储属性
            self.graph.add_edge(head, tail, relation=relation, source=source_text)

    def query_multihop(self, entity_name, hops=2):
        """多跳查询：查找指定实体周围 N 跳的子图路径"""
        paths = []
        
        if self.use_neo4j:
            with self.driver.session() as session:
                result = session.run(
                    f"""
                    MATCH path = (start:Entity {{name: $name}})-[*1..{hops}]-(end)
                    RETURN path LIMIT 20
                    """,
                    name=entity_name
                )
                for record in result:
                    # 这里简化处理，直接转字符串
                    paths.append(str(record["path"]))
        else:
            # NetworkX 模式：模拟多跳查询
            if entity_name not in self.graph:
                return []
            
            # 获取 entity_name 周围 hops 跳内的所有节点
            # 使用 shortest_path 找到路径
            try:
                # 找到所有距离在 hops 以内的节点
                targets = nx.single_source_shortest_path_length(self.graph, entity_name, cutoff=hops)
                
                for target, dist in targets.items():
                    if dist == 0: continue
                    # 获取一条路径
                    path_nodes = nx.shortest_path(self.graph, entity_name, target)
                    
                    # 格式化路径字符串: (A)-[rel]->(B)
                    path_str = ""
                    for i in range(len(path_nodes)-1):
                        u = path_nodes[i]
                        v = path_nodes[i+1]
                        edge_data = self.graph.get_edge_data(u, v)
                        rel = edge_data.get('relation', 'RELATED') if edge_data else 'RELATED'
                        
                        seg = f"({u})-[{rel}]->({v})"
                        path_str += seg if i == 0 else f" -> {seg}"
                    
                    paths.append(path_str)
            except Exception as e:
                print(f"查询出错: {e}")

        return paths[:20]

    def export_to_json(self, filepath):
        """导出图谱数据到 JSON 文件，供可视化使用"""
        data = {"relations": []}
        
        if self.use_neo4j:
            try:
                with self.driver.session() as session:
                    result = session.run("MATCH (h)-[r]->(t) RETURN h.name, r.type, t.name")
                    for record in result:
                        data["relations"].append({
                            "head": record["h.name"],
                            "relation": record["r.type"], # 这里改用属性
                            "tail": record["t.name"]
                        })
            except Exception as e:
                print(f"从 Neo4j 导出失败: {e}")
        else:
            for u, v, attrs in self.graph.edges(data=True):
                data["relations"].append({
                    "head": u,
                    "relation": attrs.get("relation", "RELATED"),
                    "tail": v
                })
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"图谱数据已导出至: {filepath}")
        except Exception as e:
            print(f"导出文件失败: {e}")


def load_llm():
    """加载 Qwen2.5-VL 模型 (支持 LoRA)"""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "QwenQwen2.5-VL-72B-Instruct")
    # 如果有微调后的 LoRA 权重，可以在这里加载
    lora_path = os.path.join(base_dir, "checkpoints", "qwen2.5-vl-72b-lora")
    
    print(f"正在加载模型: {model_path}")
    torch.cuda.empty_cache() # 尝试清理显存
    
    # 检测显卡数量
    n_gpus = torch.cuda.device_count()
    print(f"检测到 {n_gpus} 张显卡可用")
    
    # 如果有多张显卡，关闭 CPU offload 以提高速度
    # 如果只有一张，开启 CPU offload 以防爆显存
    enable_cpu_offload = True
    if n_gpus > 1:
        print("多显卡模式: 关闭 CPU offload，全速运行！")
        enable_cpu_offload = False
    else:
        print("单显卡模式: 开启 CPU offload 以节省显存。")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,       # 开启双重量化节省显存
        llm_int8_enable_fp32_cpu_offload=enable_cpu_offload, # 动态调整
        llm_int8_skip_modules=["visual"]       # 关键修复：跳过视觉模块的量化
    )
    
    # 显式指定 device_map，避免 auto 策略在 meta tensor 上出错
    # 注意：这里不再使用 "auto"，而是让 accelerate 自动处理，但需要配合 max_memory
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto", 
        trust_remote_code=True,
        low_cpu_mem_usage=True # 必须开启
    )
    
    if os.path.exists(lora_path):
        print(f"检测到 LoRA 权重，正在加载: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
    
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    # 修复：批量生成时必须使用左侧填充 (Left Padding)，否则生成结果会错乱
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
        
    return model, processor

import re
import ast

def load_ner_entities():
    """加载步骤1提取的实体列表"""
    entity_file = os.path.join(os.path.dirname(__file__), 'entity_list.json')
    if not os.path.exists(entity_file):
        print("提示: 未找到 entity_list.json，将不使用预提取实体辅助。")
        return {}
    
    with open(entity_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def construct_prompt(text, ner_entities=None):
    """构建提示词"""
    entity_hint = ""
    if ner_entities:
        found_entities = []
        for label, names in ner_entities.items():
            for name in names:
                if name in text and len(name) > 1:
                    found_entities.append(f"{name}({label})")
        if found_entities:
            entity_hint = f"\n【参考实体】(文中已识别出以下实体，请优先使用):\n{', '.join(found_entities[:50])}"

    prompt = f"""
    你是一个地质专家。请从以下文本中提取地质实体关系（三元组）。
    
    目标：构建一个紧密连接的知识图谱，拒绝碎片化。
    
    【重要原则】：
    1. **拒绝泛化**：尽量不要提取 "A 属于 岩石" 这种简单分类关系，除非文中没有其他信息。
    2. **挖掘交互**：重点寻找实体间的相互作用（侵入、赋存、共生、切穿）。
    
    【关系定义指南】(优先使用以下具体关系):
    - 岩石 <-> 岩石: "侵入"、"被侵入"、"互层"、"捕获"
    - 矿体 -> 岩石/地层: "赋存于" (Hosted in)
    - 岩石 -> 矿物: "包含" (Contains)
    - 矿物 <-> 矿物: "共生" (Associated with) - 如果文中提到多种矿物在一起
    - 岩石 -> 构造: "受控于" (Controlled by) 或 "发育" (Develops)
    - 岩石 -> 时代: "形成于"
    - 实体 -> 地点: "位于"
    {entity_hint}
    
    要求：
    1. 仅输出一个 JSON 列表，不要包含任何解释。
    2. 严格使用双引号 "。
    3. 格式：[{{"head": "实体A", "relation": "关系", "tail": "实体B"}}, ...]
    4. 禁止自指 (A->A)。
    
    文本: "{text}"
    
    JSON 输出:
    """
    return prompt

def parse_llm_output(output_text):
    """解析模型输出"""
    try:
        start_index = output_text.find('[')
        if start_index != -1:
            json_part = output_text[start_index:]
            end_index = json_part.rfind(']')
            if end_index != -1:
                json_candidate = json_part[:end_index+1]
            else:
                json_candidate = json_part
            
            def parse_and_validate(s):
                data = json.loads(s)
                if isinstance(data, list):
                    valid_triplets = []
                    for item in data:
                        if not isinstance(item, dict): continue
                        if 'head' not in item or 'relation' not in item or 'tail' not in item: continue
                        if item['head'] == item['tail']: continue
                        valid_triplets.append(item)
                    return valid_triplets
                return []

            try: return parse_and_validate(json_candidate)
            except: pass
            
            try:
                data = ast.literal_eval(json_candidate)
                if isinstance(data, list):
                    valid_triplets = []
                    for item in data:
                        if not isinstance(item, dict): continue
                        if 'head' not in item or 'relation' not in item or 'tail' not in item: continue
                        if item['head'] == item['tail']: continue
                        valid_triplets.append(item)
                    return valid_triplets
            except: pass

            try:
                last_brace = json_candidate.rfind('}')
                if last_brace != -1:
                    truncated_json = json_candidate[:last_brace+1] + ']'
                    return parse_and_validate(truncated_json)
            except: pass
        
        # print(f"解析失败，原始输出: {output_text[:100]}...")
            
    except Exception as e:
        print(f"处理出错: {e}")
    
    return []

def batch_extract_relations(texts, model, processor, ner_entities=None):
    """批量提取关系"""
    if not texts: return []
    
    prompts = [construct_prompt(t, ner_entities) for t in texts]
    
    batch_messages = [[{"role": "user", "content": p}] for p in prompts]
    
    text_inputs = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in batch_messages
    ]
    
    inputs = processor(text=text_inputs, return_tensors="pt", padding=True).to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=1024)
    
    input_len = inputs.input_ids.shape[1]
    new_tokens = generated_ids[:, input_len:]
    output_texts = processor.batch_decode(new_tokens, skip_special_tokens=True)
    
    results = [parse_llm_output(out) for out in output_texts]
    return results

def main_old():
    # 1. 连接 Neo4j
    try:
        kg_db = GeologicalGraphDB(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        kg_db.clear_database() # 重新构建时清空
    except Exception as e:
        print(f"连接 Neo4j 失败: {e}")
        print("请确保 Neo4j 服务已启动，并配置正确的 URI/用户/密码。")
        return

    # 2. 加载模型
    model, processor = load_llm()
    
    # 3. 加载 NER 实体列表
    ner_entities = load_ner_entities()
    if ner_entities:
        print(f"已加载 NER 实体库，包含 {sum(len(v) for v in ner_entities.values())} 个实体。")
    
    # 4. 读取数据并抽取
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'NERdata-QA.jsonl')
    print(f"开始处理数据: {dataset_path}")
    
    count = 0
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if count >= 10: break # 演示模式：只处理前 10 条，避免太慢
            
            data = json.loads(line)
            # 仅使用 output 字段进行提取，因为 instruction 往往是问题，output 才是答案/知识
            output_content = data.get('output', '')
            
            # 如果 output 是结构化数据，转成字符串
            if isinstance(output_content, (dict, list)):
                output_content = json.dumps(output_content, ensure_ascii=False)
            
            # 如果 output 太短，可能没啥知识，跳过
            if len(str(output_content)) < 5:
                continue
                
            full_text = str(output_content)
            
            print(f"正在分析第 {count+1} 条数据...")
            # print(f"DEBUG: 输入文本前50字: {full_text[:50]}...") 
            
            triplets = extract_relations_with_llm(full_text, model, processor, ner_entities)
            
            # 确保 triplets 是列表
            if not isinstance(triplets, list):
                # print(f"DEBUG: 模型未返回列表: {triplets}")
                continue
            
            # --- 增加简单的推理规则 (Heuristic Inference) ---
            # 收集本条数据中出现的各类实体
            rocks = set()
            strata = set()
            times = set()
            locations = set()
            
            for t in triplets:
                if not isinstance(t, dict): continue
                if 'head' not in t or 'relation' not in t or 'tail' not in t: continue
                
                h, r, tail_node = t['head'], t['relation'], t['tail']
                
                if r == "属于":
                    if tail_node == "岩石": rocks.add(h)
                    elif tail_node == "地层单位": strata.add(h)
                    elif tail_node == "成矿时代": times.add(h)
                    elif tail_node == "矿体空间位置": locations.add(h)

            # 规则1: 如果只有一个岩石和一个地层，推断 "产出于"
            if len(rocks) == 1 and len(strata) == 1:
                r_node = list(rocks)[0]
                s_node = list(strata)[0]
                # 检查是否已存在该关系，避免重复
                exists = any(t['head'] == r_node and t['tail'] == s_node for t in triplets)
                if not exists:
                    print(f"  [推理] 发现潜在关系: {r_node} --[产出于]--> {s_node}")
                    triplets.append({"head": r_node, "relation": "产出于", "tail": s_node})

            # 规则2: 如果只有一个岩石和一个时代，推断 "形成于"
            if len(rocks) == 1 and len(times) == 1:
                r_node = list(rocks)[0]
                t_node = list(times)[0]
                exists = any(t['head'] == r_node and t['tail'] == t_node for t in triplets)
                if not exists:
                    print(f"  [推理] 发现潜在关系: {r_node} --[形成于]--> {t_node}")
                    triplets.append({"head": r_node, "relation": "形成于", "tail": t_node})
            
            # 规则3: 如果只有一个地点和一个地层，推断 "分布于"
            if len(locations) == 1 and len(strata) == 1:
                l_node = list(locations)[0]
                s_node = list(strata)[0]
                exists = any(t['head'] == l_node and t['tail'] == s_node for t in triplets)
                if not exists:
                    print(f"  [推理] 发现潜在关系: {l_node} --[分布于]--> {s_node}")
                    triplets.append({"head": l_node, "relation": "分布于", "tail": s_node})

            # 规则4: 矿物共生 (Mineral Association)
            # 如果一个岩石包含多个矿物，这些矿物之间往往是共生的
            rock_minerals = {}
            for t in triplets:
                if t['relation'] in ["包含", "包含矿物"]:
                    if t['head'] not in rock_minerals: rock_minerals[t['head']] = []
                    rock_minerals[t['head']].append(t['tail'])
            
            for r, mins in rock_minerals.items():
                if len(mins) > 1:
                    # 限制数量，避免完全图爆炸，只连前几个
                    for i in range(len(mins)):
                        for j in range(i+1, min(len(mins), i+4)): 
                            m1, m2 = mins[i], mins[j]
                            # 避免重复
                            if not any(x['head'] == m1 and x['tail'] == m2 and x['relation'] == '共生' for x in triplets):
                                triplets.append({"head": m1, "relation": "共生", "tail": m2})
                                print(f"  [推理] 发现矿物共生: {m1} --[共生]--> {m2}")

            # 规则5: 构造控制 (Structural Control)
            # 如果出现 "断裂" 或 "褶皱" 且有矿体/岩石，建立联系
            structures = [t['head'] for t in triplets if "构造" in t['tail'] or "断裂" in t['head']]
            targets = [t['head'] for t in triplets if t['relation'] in ["赋存于", "产出于", "形成于"]]
            
            if len(structures) == 1 and len(targets) > 0:
                s = structures[0]
                for tg in targets:
                    if not any(x['head'] == tg and x['tail'] == s for x in triplets):
                        triplets.append({"head": tg, "relation": "受控于", "tail": s})
                        print(f"  [推理] 发现构造控制: {tg} --[受控于]--> {s}")
            # ------------------------------------------------

            if len(triplets) == 0:
                print("  (未提取到关系)")

            for t in triplets:
                # 过滤掉非字典元素 (例如 Ellipsis ...)
                if not isinstance(t, dict):
                    continue
                    
                if 'head' in t and 'relation' in t and 'tail' in t:
                    # 过滤掉示例数据 "实体A"
                    if t['head'] == "实体A" or t['tail'] == "实体B":
                        continue
                        
                    print(f"  发现关系: {t['head']} --[{t['relation']}]--> {t['tail']}")
                    # 修复：使用 output_content 作为 source_text，因为 instruction 可能为空
                    source_snippet = str(output_content)[:50] if output_content else "Unknown Source"
                    kg_db.add_triplet(t['head'], t['relation'], t['tail'], source_text=source_snippet)
            
            count += 1
            
    print("知识图谱构建完成！")
    
    # 4. 演示多跳推理查询
    test_entity = "花岗岩"
    
    # 尝试从数据库中获取一个真实存在的实体
    if kg_db.use_neo4j:
        with kg_db.driver.session() as session:
            result = session.run("MATCH (n:Entity) RETURN n.name LIMIT 1")
            record = result.single()
            if record:
                test_entity = record["n.name"]
    elif len(kg_db.graph.nodes) > 0:
        test_entity = list(kg_db.graph.nodes)[0]
        
    print(f"\n演示多跳推理: 查询 '{test_entity}' 的 2 跳邻居")
    paths = kg_db.query_multihop(test_entity, hops=2)
    
    if not paths:
        print("  (未找到相关路径，可能是该实体是孤立节点或数据量太少)")
    else:
        for p in paths:
            print(f"  路径: {p}")

    # 导出数据供可视化
    export_path = os.path.join(os.path.dirname(__file__), 'knowledge_graph.json')
    kg_db.export_to_json(export_path)

    kg_db.close()

def process_single_result(triplets, output_content, kg_db):
    # 确保 triplets 是列表
    if not isinstance(triplets, list):
        return
    
    # --- 增加简单的推理规则 (Heuristic Inference) ---
    # 收集本条数据中出现的各类实体
    rocks = set()
    strata = set()
    times = set()
    locations = set()
    
    for t in triplets:
        if not isinstance(t, dict): continue
        if 'head' not in t or 'relation' not in t or 'tail' not in t: continue
        
        h, r, tail_node = t['head'], t['relation'], t['tail']
        
        if r == "属于":
            if tail_node == "岩石": rocks.add(h)
            elif tail_node == "地层单位": strata.add(h)
            elif tail_node == "成矿时代": times.add(h)
            elif tail_node == "矿体空间位置": locations.add(h)

    # 规则1: 如果只有一个岩石和一个地层，推断 "产出于"
    if len(rocks) == 1 and len(strata) == 1:
        r_node = list(rocks)[0]
        s_node = list(strata)[0]
        # 检查是否已存在该关系，避免重复
        exists = any(t['head'] == r_node and t['tail'] == s_node for t in triplets)
        if not exists:
            print(f"  [推理] 发现潜在关系: {r_node} --[产出于]--> {s_node}")
            triplets.append({"head": r_node, "relation": "产出于", "tail": s_node})

    # 规则2: 如果只有一个岩石和一个时代，推断 "形成于"
    if len(rocks) == 1 and len(times) == 1:
        r_node = list(rocks)[0]
        t_node = list(times)[0]
        exists = any(t['head'] == r_node and t['tail'] == t_node for t in triplets)
        if not exists:
            print(f"  [推理] 发现潜在关系: {r_node} --[形成于]--> {t_node}")
            triplets.append({"head": r_node, "relation": "形成于", "tail": t_node})
    
    # 规则3: 如果只有一个地点和一个地层，推断 "分布于"
    if len(locations) == 1 and len(strata) == 1:
        l_node = list(locations)[0]
        s_node = list(strata)[0]
        exists = any(t['head'] == l_node and t['tail'] == s_node for t in triplets)
        if not exists:
            print(f"  [推理] 发现潜在关系: {l_node} --[分布于]--> {s_node}")
            triplets.append({"head": l_node, "relation": "分布于", "tail": s_node})

    # 规则4: 矿物共生 (Mineral Association)
    # 如果一个岩石包含多个矿物，这些矿物之间往往是共生的
    rock_minerals = {}
    for t in triplets:
        if t['relation'] in ["包含", "包含矿物"]:
            if t['head'] not in rock_minerals: rock_minerals[t['head']] = []
            rock_minerals[t['head']].append(t['tail'])
    
    for r, mins in rock_minerals.items():
        if len(mins) > 1:
            # 限制数量，避免完全图爆炸，只连前几个
            for i in range(len(mins)):
                for j in range(i+1, min(len(mins), i+4)): 
                    m1, m2 = mins[i], mins[j]
                    # 避免重复
                    if not any(x['head'] == m1 and x['tail'] == m2 and x['relation'] == '共生' for x in triplets):
                        triplets.append({"head": m1, "relation": "共生", "tail": m2})
                        print(f"  [推理] 发现矿物共生: {m1} --[共生]--> {m2}")

    # 规则5: 构造控制 (Structural Control)
    # 如果出现 "断裂" 或 "褶皱" 且有矿体/岩石，建立联系
    structures = [t['head'] for t in triplets if "构造" in t['tail'] or "断裂" in t['head']]
    targets = [t['head'] for t in triplets if t['relation'] in ["赋存于", "产出于", "形成于"]]
    
    if len(structures) == 1 and len(targets) > 0:
        s = structures[0]
        for tg in targets:
            if not any(x['head'] == tg and x['tail'] == s for x in triplets):
                triplets.append({"head": tg, "relation": "受控于", "tail": s})
                print(f"  [推理] 发现构造控制: {tg} --[受控于]--> {s}")
    # ------------------------------------------------

    if len(triplets) == 0:
        print("  (未提取到关系)")

    for t in triplets:
        # 过滤掉非字典元素 (例如 Ellipsis ...)
        if not isinstance(t, dict):
            continue
            
        if 'head' in t and 'relation' in t and 'tail' in t:
            # 过滤掉示例数据 "实体A"
            if t['head'] == "实体A" or t['tail'] == "实体B":
                continue
                
            print(f"  发现关系: {t['head']} --[{t['relation']}]--> {t['tail']}")
            # 修复：使用 output_content 作为 source_text，因为 instruction 可能为空
            source_snippet = str(output_content)[:50] if output_content else "Unknown Source"
            kg_db.add_triplet(t['head'], t['relation'], t['tail'], source_text=source_snippet)

def main():
    # 1. 连接 Neo4j
    try:
        kg_db = GeologicalGraphDB(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        # kg_db.clear_database() # 重新构建时清空
    except Exception as e:
        print(f"连接 Neo4j 失败: {e}")
        print("请确保 Neo4j 服务已启动，并配置正确的 URI/用户/密码。")
        return

    # 2. 加载模型
    model, processor = load_llm()
    
    # 3. 加载 NER 实体列表
    ner_entities = load_ner_entities()
    if ner_entities:
        print(f"已加载 NER 实体库，包含 {sum(len(v) for v in ner_entities.values())} 个实体。")
    
    # 4. 读取数据并抽取
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'datasets', 'NERdata-QA.jsonl')
    print(f"开始处理数据: {dataset_path}")
    
    BATCH_SIZE = 8 # 批量大小，可根据显存调整
    batch_buffer = []
    batch_sources = []
    
    count = 0
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            # if count >= 20: break # 演示模式：处理前 20 条
            
            data = json.loads(line)
            output_content = data.get('output', '')
            
            if isinstance(output_content, (dict, list)):
                output_content = json.dumps(output_content, ensure_ascii=False)
            
            if len(str(output_content)) < 5:
                continue
                
            full_text = str(output_content)
            
            batch_buffer.append(full_text)
            batch_sources.append(output_content)
            
            if len(batch_buffer) >= BATCH_SIZE:
                print(f"正在批量分析 {len(batch_buffer)} 条数据...")
                batch_results = batch_extract_relations(batch_buffer, model, processor, ner_entities)
                
                for i, triplets in enumerate(batch_results):
                    src = batch_sources[i]
                    process_single_result(triplets, src, kg_db)
                
                count += len(batch_buffer)
                batch_buffer = []
                batch_sources = []
        
        # 处理剩余数据
        if batch_buffer:
            print(f"正在批量分析剩余 {len(batch_buffer)} 条数据...")
            batch_results = batch_extract_relations(batch_buffer, model, processor, ner_entities)
            for i, triplets in enumerate(batch_results):
                src = batch_sources[i]
                process_single_result(triplets, src, kg_db)
            count += len(batch_buffer)
            
    print("知识图谱构建完成！")
    
    # 4. 演示多跳推理查询
    test_entity = "花岗岩"
    if kg_db.use_neo4j:
        with kg_db.driver.session() as session:
            result = session.run("MATCH (n:Entity) RETURN n.name LIMIT 1")
            record = result.single()
            if record:
                test_entity = record["n.name"]
    elif len(kg_db.graph.nodes) > 0:
        test_entity = list(kg_db.graph.nodes)[0]
        
    print(f"\\n演示多跳推理: 查询 '{test_entity}' 的 2 跳邻居")
    paths = kg_db.query_multihop(test_entity, hops=2)
    
    if not paths:
        print("  (未找到相关路径，可能是该实体是孤立节点或数据量太少)")
    else:
        for p in paths:
            print(f"  路径: {p}")

    # 导出数据供可视化
    export_path = os.path.join(os.path.dirname(__file__), 'knowledge_graph.json')
    kg_db.export_to_json(export_path)

    kg_db.close()

if __name__ == "__main__":
    main()
