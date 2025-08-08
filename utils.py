# utils.py
import os
import json
from tqdm import tqdm
from config import TASK

def load_corpus(corpus_dir: str):
    """加载语料库文件夹中的所有json文件"""
    corpus = {}
    print(f"Loading corpus from: {corpus_dir}")
    for filename in tqdm(os.listdir(corpus_dir)):
        if filename.endswith('.json'):
            file_path = os.path.join(corpus_dir, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                # "id"：该法律文件的唯一标识符
                doc_id = data.get("id")
                corpus[doc_id] = data
    return corpus

def load_qrels(qrels_dir: str):
    """加载查询-相关文档对"""
    qrels = {}
    for split in ['train', 'dev', 'test']:
        # 每个数据集包含三个 JSON 文件（train、dev、test）
        file_path = os.path.join(qrels_dir, f'{TASK}_{split}.json')
        with open(file_path, 'r', encoding='utf-8') as f:
            # 数据集目录中的每个 JSON 文件均为键值对字典
            # 键是作为查询的法律文件的 ID
            # 值是与该查询相关的文档 ID 列表
            qrels[split] = json.load(f)
    return qrels
