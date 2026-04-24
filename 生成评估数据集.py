import json
from openai import OpenAI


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

def generate_test_dataset(chunks, output_file='rag_test_dataset.json', num_questions_per_chunk=1):
    """
    自动为chunks生成测试数据集
    
    参数:
        chunks: 你的文本块列表
        output_file: 输出文件名
        num_questions_per_chunk: 每个chunk生成几个问题
    """
    
    # 初始化LLM客户端
    client = OpenAI(
        api_key='',
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    dataset = []
    
    print(f"开始为 {len(chunks)} 个chunks生成问题...")
    
    for chunk_id, chunk_text in enumerate(chunks):
        # 跳过太短的chunk（少于30个字符）
        if len(chunk_text.strip()) < 30:
            print(f"⏭️  跳过chunk {chunk_id}（内容太短）")
            continue
        
        print(f"🔄 正在处理 chunk {chunk_id}/{len(chunks)}...")
        
        # 构造prompt
        prompt = f"""
请基于以下文本内容，生成 {num_questions_per_chunk} 个问题。

要求：
1. 问题的答案必须能从这段文本中直接找到
2. 问题要具体、清晰，不要太宽泛
3. 问题要用中文
4. 直接返回JSON格式，不要有其他文字

返回格式示例：
{{"questions": ["问题1", "问题2"]}}

文本内容：
{chunk_text[:500]}
"""
        
        try:
            response = client.chat.completions.create(
                model="qwen2.5-72b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            
            # 解析返回的JSON
            content = response.choices[0].message.content.strip()
            
            # 尝试提取JSON（有时LLM会返回带markdown的内容）
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
            
            # 添加到数据集
            for question in result.get("questions", []):
                dataset.append({
                    "id": len(dataset) + 1,
                    "question": question,
                    "relevant_chunk_ids": [chunk_id],  # ground truth
                    "chunk_text": chunk_text[:200] + "..."  # 保存部分文本用于验证
                })
                print(f"  ✅ 生成问题: {question[:50]}...")
                
        except Exception as e:
            print(f"  ❌ 生成失败: {e}")
            continue
    
    # 保存数据集
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 完成！共生成 {len(dataset)} 个测试问题")
    print(f"📁 数据集已保存到: {output_file}")
    
    return dataset


# 使用示例：
# 假设你已经有了chunks列表（从你的代码中获取）
test_dataset = generate_test_dataset(
    chunks, 
    output_file='rag_test_dataset.json',
    num_questions_per_chunk=2  # 每个chunk生成2个问题
)

# 查看前3个问题
print("\n📋 数据集预览（前3个问题）：")
for item in test_dataset[:3]:
    print(f"\nID: {item['id']}")
    print(f"问题: {item['question']}")
    print(f"相关chunk ID: {item['relevant_chunk_ids']}")
    print(f"chunk内容: {item['chunk_text'][:100]}...")



"""
手动创建数据集，适用于小数据集情况
"""
"""
def create_manual_dataset():
    
    #手动创建测试数据集
    
    
    # 先打印一些chunks，方便你查看
    print("=" * 80)
    print("📚 当前chunks预览（前10个）：")
    print("=" * 80)
    for i, chunk in enumerate(chunks[:10]):
        print(f"\n【Chunk {i}】")
        print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
        print("-" * 80)
    
    # 手动定义测试数据
    manual_dataset = [
        {
            "id": 1,
            "question": "什么是以人为本的座舱？",  # 你的问题
            "relevant_chunk_ids": [5, 12],  # 查看上面打印的chunks，找到包含答案的chunk ID
        },
        {
            "id": 2,
            "question": "车辆的续航里程是多少？",
            "relevant_chunk_ids": [45],
        },
        # 继续添加更多问题...
    ]
    
    # 保存
    with open('manual_test_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(manual_dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 手动数据集已保存，共 {len(manual_dataset)} 个问题")
    return manual_dataset

# 使用
manual_dataset = create_manual_dataset()
"""

"""
# 混合方案，先自动生成，再人工审核修正

def review_and_refine_dataset(auto_dataset_file='rag_test_dataset.json'):
   
    #审核和修正自动生成的数据集

    # 加载自动生成的数据集
    with open(auto_dataset_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"📋 共有 {len(dataset)} 个问题需要审核")
    print("=" * 80)
    
    refined_dataset = []
    
    for item in dataset:
        print(f"\n问题 {item['id']}: {item['question']}")
        print(f"相关chunk: {item['relevant_chunk_ids']}")
        print(f"chunk内容: {item['chunk_text']}")
        print("-" * 80)
        
        # 让用户确认或修改
        choice = input("保留这个问题吗？(y/n/skip): ").strip().lower()
        
        if choice == 'y':
            refined_dataset.append(item)
            print("✅ 已保留")
        elif choice == 'n':
            # 可以修改
            new_question = input("输入修改后的问题（回车跳过）: ").strip()
            if new_question:
                item['question'] = new_question
                refined_dataset.append(item)
                print("✅ 已修改并保留")
        else:
            print("⏭️  已跳过")
    
    # 保存精炼后的数据集
    output_file = 'refined_test_dataset.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(refined_dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\n🎉 审核完成！保留了 {len(refined_dataset)} 个问题")
    print(f"📁 已保存到: {output_file}")
    
    return refined_dataset

"""