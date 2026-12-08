import os
import json
import networkx as nx
from pyvis.network import Network

def load_knowledge_graph(file_path):
    if not os.path.exists(file_path):
        print(f"错误: 找不到知识图谱文件 {file_path}")
        print("请先运行 src/2_knowledge_graph.py 生成知识图谱数据。")
        return None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def visualize_kg(kg_data, output_file):
    print("正在构建知识图谱可视化...")
    
    # 创建 NetworkX 图
    G = nx.DiGraph()
    
    relations = kg_data.get("relations", [])
    print(f"加载了 {len(relations)} 条关系。")
    
    # 为了防止图过大导致浏览器卡顿，可以限制显示的关系数量
    # 或者只显示特定类型的实体
    # 这里我们显示前 2000 条关系作为示例，或者全部显示但提醒用户
    max_edges = 2000
    if len(relations) > max_edges:
        print(f"注意: 关系数量较多 ({len(relations)})，仅可视化前 {max_edges} 条以保证性能。")
        relations = relations[:max_edges]
    
    for rel in relations:
        head = rel['head']
        tail = rel['tail']
        relation = rel['relation']
        
        # 添加节点和边
        # 区分实体和类型节点的颜色
        G.add_node(head, title=head, group='entity', color='#97C2FC')
        G.add_node(tail, title=tail, group='type', color='#FB7E81')
        G.add_edge(head, tail, title=relation, label=relation)

    # 使用 Pyvis 进行可视化
    # height/width 设置画布大小
    # notebook=False 表示生成独立的 HTML 文件
    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=False, directed=True)
    
    # 从 NetworkX 图加载数据
    net.from_nx(G)
    
    # 设置物理引擎选项，让图谱布局更合理
    net.set_options("""
    var options = {
      "nodes": {
        "font": {
          "size": 16
        }
      },
      "edges": {
        "color": {
          "inherit": true
        },
        "smooth": false
      },
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -2000,
          "centralGravity": 0.3,
          "springLength": 95,
          "springConstant": 0.04,
          "damping": 0.09,
          "avoidOverlap": 0
        },
        "minVelocity": 0.75,
        "solver": "barnesHut",
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 100,
          "onlyDynamicEdges": false,
          "fit": true
        }
      }
    }
    """)
    
    # 保存文件 (注意：save_graph 不会自动打开浏览器，show() 才会)
    print(f"正在保存可视化文件至: {output_file}")
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        net.save_graph(output_file)
        print(f"保存成功！文件位于: {os.path.abspath(output_file)}")
        print("提示: 由于您在远程服务器上，请将此 HTML 文件下载到本地电脑打开查看。")
    except Exception as e:
        print(f"保存失败: {e}")
        # 某些环境下 pyvis 可能需要 write_html
        try:
            net.write_html(output_file)
            print(f"使用 write_html 保存成功！文件位于: {os.path.abspath(output_file)}")
        except Exception as e2:
            print(f"再次保存失败: {e2}")

def main():
    base_dir = os.path.dirname(__file__)
    kg_file = os.path.join(base_dir, 'knowledge_graph.json')
    output_file = os.path.join(base_dir, 'knowledge_graph_vis.html')
    
    kg_data = load_knowledge_graph(kg_file)
    
    if kg_data:
        visualize_kg(kg_data, output_file)
        print(f"\n请在浏览器中打开以下文件查看知识图谱:\n{output_file}")

if __name__ == "__main__":
    main()
