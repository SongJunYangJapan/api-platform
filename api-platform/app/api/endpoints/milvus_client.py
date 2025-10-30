import os
import sys
import pandas as pd
import shutil
from pymilvus import (
    connections, FieldSchema, CollectionSchema,
    DataType, Collection, utility, db
)
from sentence_transformers import SentenceTransformer

# ================= 配置 =================
#MILVUS_HOST = "50.73.142.92"
MILVUS_HOST = "172.26.152.104"
MILVUS_PORT = "19530"
MILVUS_USER = "root"
MILVUS_PASSWORD = "Milvus"
MILVUS_DB = "SGDZ"
COLLECTION_NAME_SIMPLE = "simple_sgdz_collection"
COLLECTION_NAME_COMMON = "common_sgdz_collection"
MILVUS_ALIAS = "SGDZ"

# ================= 全局对象 =================
collection = None
#embedding_model = SentenceTransformer('/app/models/BAAI/bge-large-zh-v1.5')
embedding_model = SentenceTransformer('C:/D/api-platform/models/BAAI/bge-large-zh-v1.5')


# ================= 集合加载工具函数 =================
def get_collection(collection_name: str):
    """确保返回指定集合的 Collection 对象"""
    connect_milvus()  # 自动确保连接与数据库
    col = Collection(collection_name, using=MILVUS_ALIAS)
    col.load()
    return col

# ================= Milvus 连接 =================
def connect_milvus(force_reconnect: bool = False):
    """初始化或切换 Milvus 连接"""
    if force_reconnect or MILVUS_ALIAS not in connections.list_connections():
        # 若 force_reconnect=True，则强制断开旧连接再连
        if MILVUS_ALIAS in connections.list_connections():
            connections.remove_connection(MILVUS_ALIAS)

        connections.connect(
            alias=MILVUS_ALIAS,
            host=MILVUS_HOST,
            port=MILVUS_PORT,
            user=MILVUS_USER,
            password=MILVUS_PASSWORD
        )

    # 确保数据库存在且选中
    if MILVUS_DB not in db.list_database(using=MILVUS_ALIAS):
        db.create_database(MILVUS_DB, using=MILVUS_ALIAS)
    db.using_database(MILVUS_DB, using=MILVUS_ALIAS)


def load_excel_data():
    """从 /app/data 或本地 data 目录读取所有 xlsx 文件并合并"""

    docker_dir = "/app/data"
    local_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data"
    )

    # 判断使用哪一个目录
    base_dir = docker_dir if os.path.exists(docker_dir) else local_dir

    # 创建缓存目录（仅容器中使用）
    cache_dir = "/tmp/data_cache"
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)


    # 获取所有 .xlsx 文件
    xlsx_files = [
        os.path.join(base_dir, f)
        for f in os.listdir(base_dir)
        if f.lower().endswith(".xlsx")
    ]

    if not xlsx_files:
        print("❌ 未找到任何 .xlsx 文件！")
        sys.exit(1)

    df_list = []

    for file_path in xlsx_files:
        try:
            filename = os.path.basename(file_path)
            temp_path = os.path.join(cache_dir, filename)

            # 如果来自挂载目录，则复制到临时目录后再操作
            if base_dir == docker_dir:
                shutil.copy(file_path, temp_path)
                work_path = temp_path
                print(f"📂 从宿主机目录复制: {filename}")
            else:
                work_path = file_path

            # 读取 Excel 前 3 列
            df = pd.read_excel(work_path, header=None).iloc[:, :3]

            if not df.empty:
                df_list.append(df)
                print(f"✅ 成功导入: {filename} ({len(df)} 条记录)")
            else:
                print(f"⚠️ 文件为空: {filename}")

            # 删除操作仅在本地 data 模式下执行
            if base_dir == local_dir:
                os.remove(file_path)
                print(f"🧹 已删除本地文件: {filename}")

        except Exception as e:
            print(f"⚠️ 读取文件失败: {file_path}, 错误: {e}")

    if not df_list:
        print("❌ 没有可导入的数据！")
        sys.exit(1)

    df_all = pd.concat(df_list, ignore_index=True).dropna(how="all")
    print(f"📘 共读取 {len(df_all)} 条记录。")

    return df_all


# ================= 初始化集合 =================
def init_collection():
    """初始化集合并根据文件名前缀插入到不同的 Milvus 集合"""
    global collection
    connect_milvus()

    # 1️⃣ 读取 Excel 文件
    docker_dir = "/app/data"
    local_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data"
    )
    base_dir = docker_dir if os.path.exists(docker_dir) else local_dir

    xlsx_files = [
        os.path.join(base_dir, f)
        for f in os.listdir(base_dir)
        if f.lower().endswith(".xlsx")
    ]

    if not xlsx_files:
        print("❌ 未找到任何 Excel 文件！")
        sys.exit(1)

    # 2️⃣ 遍历每个 Excel 文件
    total_inserted = 0
    for file_path in xlsx_files:
        filename = os.path.basename(file_path)
        print(f"📘 当前处理文件: {filename}")

        # 根据文件名前缀判断目标集合
        lower_name = filename.lower()
        if lower_name.startswith("simple"):
            target_collection = COLLECTION_NAME_SIMPLE
        elif lower_name.startswith("common"):
            target_collection = COLLECTION_NAME_COMMON
        else:
            print(f"⚠️ 文件 {filename} 不符合命名规则，跳过。")
            continue

        # 读取数据
        df = pd.read_excel(file_path, header=None).iloc[:, :3]
        if df.empty:
            print(f"⚠️ 文件 {filename} 无数据，跳过。")
            continue

        accident_factors_list = df.iloc[:, 0].astype(str).tolist()
        accident_duty_list = df.iloc[:, 1].astype(str).tolist()
        classic_case_list = df.iloc[:, 2].astype(str).tolist()
        ids = list(range(len(df)))

        print("⚙️ 开始向量化文本...")
        vectors = embedding_model.encode(accident_factors_list, show_progress_bar=True).tolist()

        # 删除旧集合
        if target_collection in utility.list_collections(using=MILVUS_ALIAS):
            print(f"🧹 删除已有集合 {target_collection}")
            Collection(target_collection, using=MILVUS_ALIAS).drop()

        # 创建 schema
        dim = len(vectors[0])
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="accident_factors", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="accident_duty", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="accident_vectors", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="classic_case", dtype=DataType.VARCHAR, max_length=1000),
        ]
        schema = CollectionSchema(fields, description=f"事故定责知识库 - {target_collection}")
        collection = Collection(target_collection, schema=schema, using=MILVUS_ALIAS)

        # 插入数据
        collection.insert([ids, accident_factors_list, accident_duty_list, vectors, classic_case_list])

        # 创建索引
        index_params = {"index_type": "IVF_FLAT", "metric_type": "COSINE", "params": {"nlist": 128}}
        collection.create_index("accident_vectors", index_params)
        collection.load()

        print(f"✅ 已插入 {len(df)} 条数据到集合: {target_collection}")
        total_inserted += len(df)

    return f"🎯 已完成所有 Excel 初始化，共导入 {total_inserted} 条数据。"



# ================= 文本搜索 =================
def search_simple_similar_text(text: str, top_k: int = 1):
    global collection
    collection = get_collection(COLLECTION_NAME_SIMPLE)

    vector = embedding_model.encode(text)
    vector = list(vector)
    norm = sum(x*x for x in vector) ** 0.5
    vector = [x / norm for x in vector]
    search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
    results = collection.search(
        [vector],
        "accident_vectors",
        search_params,
        limit=top_k,
        output_fields=["id", "accident_factors", "accident_duty", "classic_case"]
    )

    hits = []
    for hits_batch in results:
        for hit in hits_batch:
            hits.append({
                "id": hit.id,
                "distance": hit.distance,
                "factors": hit.entity.get("accident_factors"),
                "duty": hit.entity.get("accident_duty"),
                "case": hit.entity.get("classic_case"),
            })
    return hits

def search_common_similar_text(text: str, top_k: int = 1):
    global collection
    collection = get_collection(COLLECTION_NAME_COMMON)

    vector = embedding_model.encode(text)
    vector = list(vector)
    norm = sum(x*x for x in vector) ** 0.5
    vector = [x / norm for x in vector]
    search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
    results = collection.search(
        [vector],
        "accident_vectors",
        search_params,
        limit=top_k,
        output_fields=["id", "accident_factors", "accident_duty", "classic_case"]
    )

    hits = []
    for hits_batch in results:
        for hit in hits_batch:
            hits.append({
                "id": hit.id,
                "distance": hit.distance,
                "factors": hit.entity.get("accident_factors"),
                "duty": hit.entity.get("accident_duty"),
                "case": hit.entity.get("classic_case"),
            })
    return hits


# ================= 主函数调用 =================
if __name__ == "__main__":
    print(init_collection())
