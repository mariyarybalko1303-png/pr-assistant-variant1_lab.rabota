import os
import json
import numpy as np
from typing import List, Dict, Any, Literal
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CACHE_FILE = "kb_cache/chunks.json"

class KnowledgeRetriever:
    def __init__(self):
        if not os.path.exists(CACHE_FILE):
            raise FileNotFoundError("Індекс не знайдено. Спочатку запустіть indexer.py!")
        
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            self.chunks: List[Dict[str, Any]] = json.load(f)
            
        # 1. Лексичний індекс BM25
        self.corpus = [c["content"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(self.corpus)
        
        # 2. Семантичний індекс (TF-IDF як локальна швидка векторна модель без зовнішнього API)
        self.vectorizer = TfidfVectorizer()
        raw_texts = [f"{c['title']} {c['content']}" for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(raw_texts)

    def retrieve(
        self, 
        query: str, 
        top_k: int = 3, 
        mode: Literal["bm25", "vector", "hybrid"] = "hybrid", 
        role: Literal["customer", "operator"] = "customer"
    ) -> List[Dict[str, Any]]:
        """
        Пошук за єдиним інтерфейсом із суворим дотриманням прав доступу (Варіант 1).
        """
        # ВАРІАНТ 1: Фільтрація за роллю В КОДІ
        valid_indices = []
        for idx, chunk in enumerate(self.chunks):
            if role == "customer":
                if chunk.get("audience") == "customer":
                    valid_indices.append(idx)
            else:
                # Оператор має доступ і до customer, і до operator
                valid_indices.append(idx)

        if not valid_indices:
            return []

        # 1. Оцінка BM25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_ranked = sorted(valid_indices, key=lambda i: bm25_scores[i], reverse=True)

        if mode == "bm25":
            selected_indices = bm25_ranked[:top_k]
            return [self.chunks[i] for i in selected_indices if bm25_scores[i] > 0]

        # 2. Векторна оцінка (Cosine Similarity)
        query_vec = self.vectorizer.transform([query])
        cos_scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        vector_ranked = sorted(valid_indices, key=lambda i: cos_scores[i], reverse=True)

        if mode == "vector":
            selected_indices = vector_ranked[:top_k]
            return [self.chunks[i] for i in selected_indices if cos_scores[i] > 0]

        # 3. Гібридний метод (Reciprocal Rank Fusion - RRF)
        # score = 1 / (60 + rank_bm25) + 1 / (60 + rank_vector)
        rrf_scores = {}
        for rank, idx in enumerate(bm25_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (60.0 + rank + 1))
        for rank, idx in enumerate(vector_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (60.0 + rank + 1))

        hybrid_ranked = sorted(valid_indices, key=lambda i: rrf_scores.get(i, 0.0), reverse=True)
        selected_indices = hybrid_ranked[:top_k]
        return [self.chunks[i] for i in selected_indices]
