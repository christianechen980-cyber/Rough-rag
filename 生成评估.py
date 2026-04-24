from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
import nest_asyncio
from llama_parse import LlamaParse

nest_asyncio.apply() # 异步执行

from llama_cloud_services import LlamaParse

parser = LlamaParse(
    api_key="",  # can also be set in your env as LLAMA_CLOUD_API_KEY
    result_type="text",  # "markdown" and "text" are available
    num_workers=3,  # if multiple files passed, split in `num_workers` API calls
    verbose=True,
    language="ch_sim",  # Optionally you can define a language, default=en
)
target_file = r"E:\开发学习\S2\RAG项目扩展\国电电力.pdf"

file_extractor = {"星辰电动ES9·未来旗舰电动SUV产品介绍.pdf": parser}  #使用parser参数解析的对应文件
documents_cloud = SimpleDirectoryReader(
    input_files=[target_file], file_extractor=file_extractor
).load_data() #读取./data文件夹指定的pdf文件

for i, doc in enumerate(documents_cloud):
    print(f"------------------------- 第 {i+1} 块内容 -----------------------------------------")
    print(f"来源文件: {doc.metadata.get('file_name')}")
    print(f"内容摘要: {doc.text}...") # 打印每页的前100字



def chunk_text(text, max_chunk_size=500): # 建议稍微大一点，对应 Milvus 的 512
    lines = text.split('\n') #按行拆分
    print(lines)
    chunks = []
    current_chunk = []
    current_size = 0
    in_table = False

    for line in lines:
        line = line.strip()
        if not line: continue
        
        line_length = len(line)
        
        # 1. 强力防御：如果单行直接炸了，强制切断
        if line_length > max_chunk_size:
            # 先把现有的存了
            if current_chunk:
                chunks.append('\n'.join(current_chunk))
                current_chunk = []
                current_size = 0
            # 强行把长行切片
            for i in range(0, line_length, max_chunk_size):
                chunks.append(line[i : i + max_chunk_size])
            continue

        # 2. 表格逻辑增强
        is_table_line = '|' in line
        
        # 如果当前块+新行超标，或者是表格状态切换，就存掉旧块
        if (current_size + line_length > max_chunk_size) or (is_table_line != in_table and current_chunk):
            chunks.append('\n'.join(current_chunk))
            current_chunk = []
            current_size = 0
            
        in_table = is_table_line
        current_chunk.append(line)
        current_size += line_length

    if current_chunk:
        chunks.append('\n'.join(current_chunk))


        
    return chunks

all_doc=''
for doc in documents_cloud:
    print(f"--------------------<这是文章读取的拼接内容>---------------------------------:{all_doc}")
    all_doc+=doc.text
print(f"****************************************************完成拼接，准备切分***********************************************************")
chunks = chunk_text(all_doc, max_chunk_size=300)

for i,chunk in enumerate(chunks):
    print(f"____________________________________第{i}个______________")
    print(chunk)


from huggingface_hub import hf_hub_download, HfApi, login
import os
from tqdm import tqdm

# 1️⃣ 设置 HuggingFace Token
HF_TOKEN = ""
os.environ["HF_TOKEN"] = HF_TOKEN
login(token=HF_TOKEN)

# 2️⃣ 本地保存路径
local_dir = r"E:\milvus"
os.makedirs(local_dir, exist_ok=True)

# 3️⃣ 获取 repo 文件列表
api = HfApi()
repo_id = "BAAI/bge-m3"
files = api.list_repo_files(repo_id, token=HF_TOKEN)

# 4️⃣ 遍历下载每个文件，支持断点续传
for f in files:
    print(f"Downloading {f} ...")
    # hf_hub_download 支持 resume_download=True
    path = hf_hub_download(
        repo_id=repo_id,
        filename=f,
        local_dir=local_dir,
        token=HF_TOKEN,
        resume_download=True
    )
    print(f"✅ {f} downloaded to {path}")

print("🎉 模型下载完成！")


from milvus_model.hybrid import BGEM3EmbeddingFunction

ef = BGEM3EmbeddingFunction(
    model_name_or_path=r"E:/milvus",  # 本地模型路径
    use_fp16=False,
    device="cpu"
)

print("✅ BGEM3EmbeddingFunction 初始化成功")

# 
from milvus_model.hybrid import BGEM3EmbeddingFunction
ef = BGEM3EmbeddingFunction(model_name_or_path=r"E:/milvus", use_fp16=False, device="cpu")



# Generate embeddings using BGE-M3 model
chunks_embeddings = ef(chunks)
dense_dim = ef.dim["dense"] #稠密检索 

chunks_embeddings


#   Milvus“定义 (Define) -> 创建 (Create) -> 配置 (Configure)”
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)

# 修改这里！不要用 uri="./milvus.db"
# alias="default" 是必须的，host 填 localhost 即可
connections.connect(
    alias="default", 
    host="localhost", 
    port="19530"
)

print("✅ 成功连接到 Docker 中的 Milvus 服务器！")

fields = [
    # Use auto generated id as primary key
    FieldSchema(
        name="pk", dtype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=1024
    ),

    # Store the original text to retrieve based on semantically distance
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=1024),

    # Milvus now supports both sparse and dense vectors,
    # we can store each in a separate field to conduct hybrid search on both vectors
    #生成了两种数据库，一种稠密的数据库，一种稀疏的数据库
    FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=dense_dim),
]
schema = CollectionSchema(fields)

# 给上面创建的数据库命名
col_name = "hybrid_demo_2"


#如果本地有混合数据库，那么上面的向量加入已存在的数据库即可
# 🔥 更安全删除
if utility.has_collection(col_name):
    print(f"检测到旧集合 {col_name}，正在删除...")
    utility.drop_collection(col_name)

col = Collection(col_name, schema, consistency_level="Strong")

#分别建立稀疏向量索引 稠密检索向量索引
#稀疏，倒排索引
sparse_index = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"} 
col.create_index("sparse_vector", sparse_index)

dense_index = {"index_type": "AUTOINDEX", "metric_type": "IP"} #IP = Inner Product（内积），表示检索相似度使用 向量内积
col.create_index("dense_vector", dense_index)

col.load()





#插入milvus数据库中
# 每批 50 个 chunk，建立两种索引，
# 然后带上它们的文本、稀疏和稠密向量，一起插入 Milvus，索引随之建立，可立即用于高效检索。
print("chunks:", len(chunks))
print("sparse:", chunks_embeddings["sparse"].shape[0])
print("dense:", len(chunks_embeddings["dense"]))
for i in range(0, len(chunks), 50):
    batched_entities = [
        chunks[i : i + 50],
        chunks_embeddings["sparse"][i : i + 50],
        chunks_embeddings["dense"][i : i + 50],
    ]
    col.insert(batched_entities) #col是向量库对象
    col.flush()  # 强制将内存中的数据刷入磁盘
print("Number of entities inserted:", col.num_entities)


query = '什么是以人为本的座舱'

query_embeddings = ef([query])


from pymilvus import (
    AnnSearchRequest,
    WeightedRanker,
)

# col是数据库对象
# 稠密检索
def dense_search(col, query_dense_embedding, limit=10):
    search_params = {"metric_type": "IP", "params": {}}
    res = col.search(
        [query_dense_embedding],
        anns_field="dense_vector",
        limit=limit,
        output_fields=["text"],
        param=search_params,
    )[0]
    return [hit.get("text") for hit in res]

# 稀疏检索
def sparse_search(col, query_sparse_embedding, limit=10):
    search_params = {
        "metric_type": "IP",
        "params": {},
    }
    res = col.search(
        [query_sparse_embedding],
        anns_field="sparse_vector",
        limit=limit,
        output_fields=["text"],
        param=search_params,
    )[0]
    return [hit.get("text") for hit in res]

# 混合检索
def hybrid_search(
    col,
    query_dense_embedding,
    query_sparse_embedding,
    sparse_weight=1.0,
    dense_weight=1.0,
    limit=10,
):
    
    dense_search_params = {"metric_type": "IP", "params": {}}
    dense_req = AnnSearchRequest(
        [query_dense_embedding], "dense_vector", dense_search_params, limit=limit
    )
    sparse_search_params = {"metric_type": "IP", "params": {}}
    sparse_req = AnnSearchRequest(
        [query_sparse_embedding], "sparse_vector", sparse_search_params, limit=limit
    )

    #输入稠密检索和稀疏检索权重，然后计算上面分别检索的得分的加权和，最后进行混合检索值重排
    rerank = WeightedRanker(sparse_weight, dense_weight)
    res = col.hybrid_search(
        [sparse_req, dense_req], rerank=rerank, limit=limit, output_fields=["text"]
    )[0]
    return [hit.get("text") for hit in res]




dense_results = dense_search(col, query_embeddings["dense"][0])
sparse_results = sparse_search(col, query_embeddings["sparse"]._getrow(0))

hybrid_results = hybrid_search(
    col,
    query_embeddings["dense"][0],
    query_embeddings["sparse"]._getrow(0),
    sparse_weight=0.7,
    dense_weight=1.0,
)


print(dense_results[:3])
print(sparse_results[:3])
print(hybrid_results[:3])



# 回答
def format_list_with_markers(input_list):
    """
    Formats a list by adding numbered markers ([1], [2], etc.) to each item
    and adding a line break after each item.
    
    Args:
        input_list: A list of strings to format
        
    Returns:
        A single formatted string
    """
    result = ""
    
    for index, item in enumerate(input_list, 1):
        # Add the numbered marker and the item content
        result += f"[{index}] {item}\n"
    
    return result

formatted_references=format_list_with_markers(hybrid_results)

prompt = f"""
你是一个智能助手，负责根据用户的问题和提供的参考内容生成回答。请严格按照以下要求生成回答：
1. 回答必须基于提供的参考内容。
2. 在回答中，每一块内容都必须标注引用的来源，格式为：[引用编号]。例如：[1] 表示引用自第1条参考内容。
3. 如果没有参考内容，请明确说明。如果没有参考知识，根据你自己的知识进行回答

参考内容：
{formatted_references}

用户问题：{query}
"""

print(prompt)

from openai import OpenAI


client = OpenAI(
        api_key='',
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
completion = client.chat.completions.create(
    model="qwen2.5-72b-instruct",
    messages=[{"role": "user", "content": prompt}],
    
    stream=False,
)

print(completion.choices[0].message.content)


"""
方案A：基于文本相似度匹配（推荐）
通过比较检索结果和标注的chunk_text来判断是否命中

方案B：基于索引匹配
假设你的chunk切分顺序和标注时一致（需要固定切分逻辑）
"""