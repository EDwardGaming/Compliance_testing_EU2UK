# prefetchers.py
import os
import json
import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from config import BERT_MODEL_NAME, DEVICE, EMBEDDINGS_FILE, FAISS_INDEX_FILE, DOC_IDS_FILE

class BM25_Prefetcher:
    """BM25 预取器"""
    def __init__(self, doc_corpus):
        self.doc_corpus = doc_corpus
        self.doc_ids = list(doc_corpus.keys())

        print("Tokenizing corpus for BM25...")
        # "text"：法律文件的全文
        tokenized_corpus = [doc.get("text", "").split() for doc in tqdm(doc_corpus.values())]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def rank(self, query_text, top_k):
        tokenized_query = query_text.split()
        doc_scores = self.bm25.get_scores(tokenized_query)
        
        top_n_indices = np.argsort(doc_scores)[::-1][:top_k]
        top_n_ids = [self.doc_ids[i] for i in top_n_indices]
        top_n_scores = [doc_scores[i] for i in top_n_indices]
        
        return list(zip(top_n_ids, top_n_scores))

class BERT_Prefetcher:
    """BERT 预取器"""
    def __init__(self, doc_corpus):
        self.doc_corpus = doc_corpus
        self.tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
        self.model = AutoModel.from_pretrained(BERT_MODEL_NAME,use_safetensors=True).to(DEVICE)
        self.model.eval()

        if os.path.exists(FAISS_INDEX_FILE):
            print("Loading existing FAISS index and embeddings...")
            self.index = faiss.read_index(FAISS_INDEX_FILE)
            with open(DOC_IDS_FILE, 'r') as f:
                self.doc_ids = json.load(f)
        else:
            print("Creating new FAISS index...")
            self._create_index()
    
    def _mean_pooling(self, model_output, attention_mask):
        """对BERT输出的token embeddings进行平均池化"""
        token_embeddings = model_output[0] # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def _embed_text(self, texts):
        """为一批文本生成嵌入"""
        with torch.no_grad():
            encoded_input = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors='pt').to(DEVICE)
            model_output = self.model(**encoded_input)
            sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
        return sentence_embeddings.cpu().numpy()

    def _create_index(self):
        """为整个文档语料库创建嵌入并构建FAISS索引"""
        self.doc_ids = list(self.doc_corpus.keys())
        corpus_texts = [doc.get("text", "") for doc in self.doc_corpus.values()]
        
        print("Generating embeddings for the document corpus...")
        # 为了防止内存爆炸，可以分批处理
        batch_size = 32 
        all_embeddings = []
        for i in tqdm(range(0, len(corpus_texts), batch_size)):
            batch_texts = corpus_texts[i:i + batch_size]
            embeddings = self._embed_text(batch_texts)
            all_embeddings.append(embeddings)

        all_embeddings = np.vstack(all_embeddings)
        
        # 保存嵌入和ID，以备后用
        np.save(EMBEDDINGS_FILE, all_embeddings)
        with open(DOC_IDS_FILE, 'w') as f:
            json.dump(self.doc_ids, f)

        # 创建FAISS索引
        embedding_dim = all_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(embedding_dim) # IP = Inner Product, for cosine similarity
        faiss.normalize_L2(all_embeddings) # 归一化向量
        self.index.add(all_embeddings)

        print(f"Index created with {self.index.ntotal} vectors.")
        faiss.write_index(self.index, FAISS_INDEX_FILE)

    def rank(self, query_text, top_k):
        query_embedding = self._embed_text([query_text])
        faiss.normalize_L2(query_embedding)
        
        distances, indices = self.index.search(query_embedding, top_k)
        
        top_n_ids = [self.doc_ids[i] for i in indices[0]]
        top_n_scores = distances[0]
        
        return list(zip(top_n_ids, top_n_scores))