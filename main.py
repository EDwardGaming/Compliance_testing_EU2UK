# main.py
import argparse
from tqdm import tqdm
from config import TASK, CORPUS_DIR, DOC_CORPUS_DIR, QRELS_DIR, TOP_K
from utils import load_corpus, load_qrels
from prefetchers import BM25_Prefetcher, BERT_Prefetcher
from evaluate import recall_at_k

def main(prefetcher_type):
    # 1. 加载数据
    print("--- Loading Data ---")
    # 查询语料库
    query_corpus = load_corpus(CORPUS_DIR)
    # 被检索的文档语料库
    doc_corpus = load_corpus(DOC_CORPUS_DIR)
    # 查询与相关文档关系
    qrels = load_qrels(QRELS_DIR)
    
    # 我们将在测试集上评估
    test_qrels = qrels['test']
    
    # 2. 初始化预取器
    print(f"\n--- Initializing {prefetcher_type.upper()} Prefetcher ---")
    if prefetcher_type == 'bm25':
        prefetcher = BM25_Prefetcher(doc_corpus)
    elif prefetcher_type == 'bert':
        prefetcher = BERT_Prefetcher(doc_corpus)
    else:
        raise ValueError("Prefetcher type must be 'bm25' or 'bert'")

    # 3. 执行检索
    print("\n--- Running Retrieval on Test Set ---")
    results = {}
    for query_id, relevant_docs in tqdm(test_qrels.items()):
        if query_id in query_corpus:
            query_text = query_corpus[query_id].get("text", "")
            ranked_list = prefetcher.rank(query_text, TOP_K)
            results[query_id] = ranked_list

    # 4. 评估结果
    print("\n--- Evaluating Results ---")
    recall_10 = recall_at_k(results, test_qrels, k=10)
    recall_100 = recall_at_k(results, test_qrels, k=100)
    
    print(f"Task: {TASK.upper()}")
    print(f"Prefetcher: {prefetcher_type.upper()}")
    print(f"Recall@10: {recall_10:.4f}")
    print(f"Recall@{TOP_K}: {recall_100:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run IR experiment based on EACL 2021 Reg-IR paper.")
    parser.add_argument('--prefetcher', type=str, default='bert', choices=['bm25', 'bert'],
                        help="Choose the prefetcher model to use.")
    args = parser.parse_args()
    
    main(args.prefetcher)