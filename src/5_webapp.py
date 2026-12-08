import os
import sys
import torch
from PIL import Image
import networkx as nx
from pyvis.network import Network
import tempfile
import base64

# 添加当前目录到 sys.path 以便导入模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    import gradio as gr
except ImportError:
    print("错误: 未安装 gradio。请运行 `pip install gradio` 安装。")
    sys.exit(1)

# 导入核心功能
import importlib.util
module_name = "multimodal_fusion"
file_path = os.path.join(current_dir, "4_multimodal_fusion.py")

spec = importlib.util.spec_from_file_location(module_name, file_path)
multimodal_fusion = importlib.util.module_from_spec(spec)
sys.modules[module_name] = multimodal_fusion
spec.loader.exec_module(multimodal_fusion)

load_llm = multimodal_fusion.load_llm
mineral_reasoning_pipeline = multimodal_fusion.mineral_reasoning_pipeline

# 全局变量存储模型
MODEL = None
PROCESSOR = None

def init_model():
    global MODEL, PROCESSOR
    if MODEL is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "QwenQwen2.5-VL-72B-Instruct")
        print(f"正在初始化模型，路径: {model_path} ...")
        MODEL, PROCESSOR = load_llm(model_path)
        print("模型加载完成！")

def generate_kg_html(triples):
    """生成知识图谱的 HTML 可视化"""
    if not triples:
        return "<div>暂无关联知识图谱数据</div>"
    
    G = nx.DiGraph()
    # 限制显示数量，防止浏览器卡顿
    max_edges = 100
    display_triples = triples[:max_edges]
    
    for t in display_triples:
        head = t['head']
        tail = t['tail']
        relation = t['relation']
        
        G.add_node(head, title=head, group='entity', color='#97C2FC')
        G.add_node(tail, title=tail, group='type', color='#FB7E81')
        G.add_edge(head, tail, title=relation, label=relation)

    # 创建 Pyvis 网络
    # cdn_resources='in_line' 确保所有 JS 资源内嵌，避免网络问题导致黑屏
    net = Network(height="500px", width="100%", bgcolor="#222222", font_color="white", notebook=False, directed=True, cdn_resources='in_line')
    net.from_nx(G)
    
    # 强制启用物理引擎，防止节点重叠
    net.force_atlas_2based()
    
    # 生成 HTML 并转换为 Base64 Data URI
    # 这种方法不需要服务器文件权限，也不依赖外部网络，是最稳健的方案
    try:
        # 1. 生成临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w+', encoding='utf-8') as tmp:
            tmp_name = tmp.name
            
        # 2. 保存图谱到临时文件
        net.save_graph(tmp_name)
        
        # 3. 读取内容并编码
        with open(tmp_name, 'r', encoding='utf-8') as f:
            html_content = f.read()
            
        # 4. 删除临时文件
        os.unlink(tmp_name)
        
        # 5. 构造 Data URI
        b64_html = base64.b64encode(html_content.encode('utf-8')).decode('utf-8')
        data_uri = f"data:text/html;charset=utf-8;base64,{b64_html}"
        
        # 6. 返回 Iframe
        iframe_html = f'<iframe src="{data_uri}" width="100%" height="600px" frameborder="0" style="border: 1px solid #444; border-radius: 4px;"></iframe>'
        return iframe_html
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"<div>可视化生成失败: {str(e)}</div>"

def analyze_image(image):
    if image is None:
        return "请先上传一张图片。", ""
    
    if MODEL is None:
        return "模型正在加载中，请稍候...", ""
    
    try:
        # 调用核心流水线
        report, triples = mineral_reasoning_pipeline(MODEL, PROCESSOR, image)
        
        # 生成可视化
        kg_html = generate_kg_html(triples)
        
        return report, kg_html
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"处理过程中发生错误: {str(e)}", ""

def main():
    # 启动时加载模型
    init_model()
    
    # 定义 Gradio 界面
    with gr.Blocks(title="AI 智能找矿助手") as demo:
        gr.Markdown("# ⛏️ AI 智能找矿助手 (Multimodal Graph RAG)")
        gr.Markdown("上传地质图，系统将自动识别地质特征，检索知识图谱，并生成找矿潜力预测报告。")
        
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="上传地质图")
                submit_btn = gr.Button("开始分析", variant="primary")
            
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("智能分析报告"):
                        output_text = gr.Textbox(label="报告内容", lines=20)
                    with gr.TabItem("知识图谱可视化"):
                        kg_html = gr.HTML(label="关联知识图谱")
        
        submit_btn.click(
            fn=analyze_image,
            inputs=image_input,
            outputs=[output_text, kg_html]
        )
        
        gr.Markdown("### 工作原理")
        gr.Markdown("1. **视觉解析**: 识别图中的地质代号、岩性与构造。\n2. **知识检索**: 在 Neo4j 图谱中查找相关实体的成矿关联。\n3. **融合推理**: 结合视觉证据与地质知识，生成最终预测。")

    # 启动服务
    # server_name="0.0.0.0" 允许局域网访问
    # allowed_paths=[current_dir] 允许访问当前目录下的文件 (解决 /file= 404 问题)
    # share=False 关闭公网分享，避免 frpc 下载失败
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        share=False, 
        allowed_paths=[current_dir]
    )

if __name__ == "__main__":
    main()
