import json
from pymilvus import Collection, connections
from milvus_model.hybrid import BGEM3EmbeddingFunction
from difflib import SequenceMatcher

# ==================== 配置区 ====================
EVAL_DATASET_PATH = r"E:\开发学习\S2\RAG项目扩展\rag_test_dataset.json"
COLLECTION_NAME = "hybrid_demo_2"
MODEL_PATH = r"E:/milvus"
TOP_K = 10  # 检索top-K结果

# ==================== 1. 初始化连接 ====================
connections.connect(alias="default", host="localhost", port="19530")
col = Collection(COLLECTION_NAME)
col.load()

ef = BGEM3EmbeddingFunction(
    model_name_or_path=MODEL_PATH,
    use_fp16=False,
    device="cpu"
)

print("✅ 连接Milvus成功")

# ==================== 2. 读取评估数据集 ====================
with open(EVAL_DATASET_PATH, 'r', encoding='utf-8') as f:
    eval_data = json.load(f)

print(f"📊 加载了 {len(eval_data)} 条评估数据")

# ==================== 3. 混合检索函数 ====================
from pymilvus import AnnSearchRequest, WeightedRanker

def hybrid_search(query, top_k=10):
    """执行混合检索，返回top-k结果的文本列表"""
    query_embeddings = ef([query])
    
    dense_search_params = {"metric_type": "IP", "params": {}}
    dense_req = AnnSearchRequest(
        [query_embeddings["dense"][0]], 
        "dense_vector", 
        dense_search_params, 
        limit=top_k
    )
    
    sparse_search_params = {"metric_type": "IP", "params": {}}
    sparse_req = AnnSearchRequest(
        [query_embeddings["sparse"]._getrow(0)], 
        "sparse_vector", 
        sparse_search_params, 
        limit=top_k
    )
    
    rerank = WeightedRanker(0.7, 1.0)  # 使用你原来的权重
    res = col.hybrid_search(
        [sparse_req, dense_req], 
        rerank=rerank, 
        limit=top_k, 
        output_fields=["text"]
    )[0]
    
    return [hit.get("text") for hit in res]

# ==================== 4. 文本相似度匹配函数 ====================
def text_similarity(text1, text2):
    """计算两段文本的相似度（0-1）"""
    return SequenceMatcher(None, text1, text2).ratio()

def is_relevant_match(retrieved_text, ground_truth_text, threshold=0.6):
    """判断检索结果是否与标注文本匹配"""
    # 方法1：子串包含
    if ground_truth_text in retrieved_text or retrieved_text in ground_truth_text:
        return True
    
    # 方法2：相似度阈值
    if text_similarity(retrieved_text, ground_truth_text) > threshold:
        return True
    
    return False

# ==================== 5. 评估指标计算 ====================
def calculate_mrr(retrieved_texts, ground_truth_text):
    """计算单个查询的Reciprocal Rank"""
    for rank, text in enumerate(retrieved_texts, start=1):
        if is_relevant_match(text, ground_truth_text):
            return 1.0 / rank
    return 0.0

def calculate_recall_at_k(retrieved_texts, ground_truth_texts, k):
    """计算Recall@K（支持多个相关文档）"""
    if not ground_truth_texts:
        return 0.0
    
    retrieved_k = retrieved_texts[:k]
    hits = 0
    
    for gt_text in ground_truth_texts:
        for ret_text in retrieved_k:
            if is_relevant_match(ret_text, gt_text):
                hits += 1
                break  # 每个标注文档只计数一次
    
    return hits / len(ground_truth_texts)

# ==================== 6. 执行评估 ====================
mrr_scores = []
recall_at_5_scores = []
recall_at_10_scores = []

print("\n🔍 开始评估...\n")

for i, item in enumerate(eval_data):
    question = item['question']
    ground_truth_text = item['chunk_text']  # 标注的相关文本
    
    # 执行检索
    retrieved_texts = hybrid_search(question, top_k=TOP_K)
    
    # 计算指标
    mrr = calculate_mrr(retrieved_texts, ground_truth_text)
    recall_5 = calculate_recall_at_k(retrieved_texts, [ground_truth_text], k=5)
    recall_10 = calculate_recall_at_k(retrieved_texts, [ground_truth_text], k=10)
    
    mrr_scores.append(mrr)
    recall_at_5_scores.append(recall_5)
    recall_at_10_scores.append(recall_10)
    
    # 打印每条结果
    print(f"[{i+1}/{len(eval_data)}] 问题: {question}")
    print(f"  MRR: {mrr:.3f} | Recall@5: {recall_5:.3f} | Recall@10: {recall_10:.3f}")
    if mrr == 0:
        print(f"  ⚠️ 未检索到相关结果")
    print()

# ==================== 7. 汇总结果 ====================
avg_mrr = sum(mrr_scores) / len(mrr_scores)
avg_recall_5 = sum(recall_at_5_scores) / len(recall_at_5_scores)
avg_recall_10 = sum(recall_at_10_scores) / len(recall_at_10_scores)

print("=" * 60)
print("📈 评估结果汇总")
print("=" * 60)
print(f"MRR (Mean Reciprocal Rank):  {avg_mrr:.4f}")
print(f"Recall@5:                     {avg_recall_5:.4f}")
print(f"Recall@10:                    {avg_recall_10:.4f}")
print(f"总评估样本数:                 {len(eval_data)}")
print("=" * 60)

# 保存结果
results = {
    "mrr": avg_mrr,
    "recall@5": avg_recall_5,
    "recall@10": avg_recall_10,
    "total_samples": len(eval_data),
    "details": [
        {
            "question": eval_data[i]['question'],
            "mrr": mrr_scores[i],
            "recall@5": recall_at_5_scores[i],
            "recall@10": recall_at_10_scores[i]
        }
        for i in range(len(eval_data))
    ]
}

with open("evaluation_results.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n💾 详细结果已保存到 evaluation_results.json")
