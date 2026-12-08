import os
from neo4j import GraphDatabase

# Neo4j 配置
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

def test_connection():
    print(f"正在尝试连接 Neo4j...")
    print(f"URI: {NEO4J_URI}")
    print(f"User: {NEO4J_USER}")
    
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print("✅ 连接成功！")
        
        with driver.session() as session:
            result = session.run("RETURN 'Hello Neo4j' AS message")
            msg = result.single()["message"]
            print(f"数据库返回消息: {msg}")
            
        driver.close()
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        print("\n常见原因:")
        print("1. 密码错误 (Authentication failure)")
        print("2. 服务未启动 (Connection refused)")
        print("3. 远程连接被拒绝 (No route to host) - 请检查 neo4j.conf 中的 dbms.default_listen_address=0.0.0.0")

if __name__ == "__main__":
    test_connection()
