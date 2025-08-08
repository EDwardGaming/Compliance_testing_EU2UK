# config.py
# -----------------
# 路径配置
# -----------------
# !! 修改为你解压后的数据集的实际路径 !!
BASE_DIR = "E:/education/ML/realProject/DaChuang_NLP/Compliance_testing/work_directory/message_search" # 根据你的实际情况修改

# 选择要运行的任务: 'eu2uk' 或 'uk2eu'
TASK = 'eu2uk'

# 根据任务确定语料库和数据集路径
if TASK == 'eu2uk':
    CORPUS_DIR = f"{BASE_DIR}/eu_corpus" # 查询语料库
    DOC_CORPUS_DIR = f"{BASE_DIR}/uk_corpus" # 被检索的文档语料库
    QRELS_DIR = f"{BASE_DIR}/datasets/eu2uk"
elif TASK == 'uk2eu':
    CORPUS_DIR = f"{BASE_DIR}/uk_corpus"
    DOC_CORPUS_DIR = f"{BASE_DIR}/eu_corpus"
    QRELS_DIR = f"{BASE_DIR}/datasets/uk2eu"
else:
    raise ValueError("Task must be 'eu2uk' or 'uk2eu'")

# -----------------
# 模型配置
# -----------------
# 使用 Legal-BERT 作为 C-BERT 的替代品
BERT_MODEL_NAME = 'nlpaueb/legal-bert-base-uncased'
DEVICE = 'cuda' # 如果有GPU，使用 'cuda'；否则使用 'cpu'

# -----------------
# 检索配置
# -----------------
TOP_K = 100 # 检索返回的前K个结果

# -----------------
# 嵌入和索引文件路径
# -----------------
EMBEDDINGS_FILE = f'./{TASK}_doc_embeddings.npy'
FAISS_INDEX_FILE = f'./{TASK}_faiss.index'
DOC_IDS_FILE = f'./{TASK}_doc_ids.json'