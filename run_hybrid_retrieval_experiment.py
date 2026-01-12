import os
import json
import pickle
import torch
import torch.nn.functional as F
import jieba
import logging
import numpy as np
from typing import List, Dict, Tuple
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
from rank_bm25 import BM25Okapi

# ================= 配置区域 =================
# 路径配置
MODEL_PATH = "/mnt/DISK/xjk/code/hf/data/model/VisRAG-Ret"
VIS_INDEX_DIR = "output/index/vis"
TXT_INDEX_DIR = "output/index/txt"

# 检索超参数
RRF_K = 60
TOP_K = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# VisRAG Query 指令 (必须加)
QUERY_INSTRUCTION = "Represent this query for retrieving relevant documents: "
# ===========================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def weighted_mean_pooling(hidden, attention_mask):
    """官方加权池化函数，保持不变"""
    attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
    s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
    d = attention_mask_.sum(dim=1, keepdim=True).float()
    reps = s / d
    return reps

class HybridRetriever:
    def __init__(self):
        self.device = DEVICE
        logging.info(f"Initializing Hybrid Retriever on {self.device}...")
        
        # 1. 加载模型
        logging.info(f"Loading VisRAG model from {MODEL_PATH}...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        self.vis_model = AutoModel.from_pretrained(
            MODEL_PATH, 
            torch_dtype=torch.bfloat16, 
            trust_remote_code=True
        ).to(self.device)
        self.vis_model.eval()

        # 2. 加载视觉索引
        logging.info("Loading Visual Index...")
        self.vis_embeddings = torch.load(os.path.join(VIS_INDEX_DIR, 'visrag_embeddings.pt'), map_location=self.device)
        with open(os.path.join(VIS_INDEX_DIR, 'visrag_ids.json'), 'r') as f:
            self.vis_ids = json.load(f)
        
        # 3. 加载文本索引
        logging.info("Loading Text Index...")
        with open(os.path.join(TXT_INDEX_DIR, 'bm25_index.pkl'), 'rb') as f:
            self.bm25 = pickle.load(f)
        with open(os.path.join(TXT_INDEX_DIR, 'bm25_ids.json'), 'r') as f:
            self.txt_ids = json.load(f)

        self._check_alignment()

    def _check_alignment(self):
        vis_set = set(self.vis_ids)
        txt_set = set(self.txt_ids)
        intersection = vis_set.intersection(txt_set)
        
        logging.info(f"Visual Docs: {len(vis_set)}, Text Docs: {len(txt_set)}")
        logging.info(f"Overlapping Docs: {len(intersection)}")
        
        if len(intersection) == 0:
            raise ValueError("CRITICAL ERROR: ID 不匹配，无法进行混合检索！")
        
        self.vis_id_to_idx = {doc_id: i for i, doc_id in enumerate(self.vis_ids)}
        self.txt_id_map = {i: doc_id for i, doc_id in enumerate(self.txt_ids)}

    @torch.no_grad()
    def encode_query(self, query: str):
        """
        [修正] 遵循官方示例的调用方式
        输入是一个字典，包含 text list, image list (None), 和 tokenizer 对象
        """
        full_prompt = QUERY_INSTRUCTION + query
        
        # 官方调用范式：
        inputs = {
            "text": [full_prompt],       # List[str]
            "image": [None],             # 对应位置为 None
            "tokenizer": self.tokenizer  # 传入 tokenizer 对象
        }
        
        # 模型内部处理 device 放置，无需手动 .to(device) inputs
        outputs = self.vis_model(**inputs)
        
        attention_mask = outputs.attention_mask
        hidden = outputs.last_hidden_state
        
        reps = weighted_mean_pooling(hidden, attention_mask)
        embeddings = F.normalize(reps, p=2, dim=1)
        
        return embeddings # 保持在 GPU 上以便计算矩阵乘法

    def search_visual(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        q_emb = self.encode_query(query) # Shape: [1, Dim]
        
        # 矩阵乘法计算相似度
        scores = torch.matmul(q_emb, self.vis_embeddings.t()).squeeze(0)
        
        top_scores, top_indices = torch.topk(scores, k=min(top_k, len(self.vis_ids)))
        
        results = []
        for score, idx in zip(top_scores, top_indices):
            doc_id = self.vis_ids[idx.item()]
            results.append((doc_id, score.item()))
        return results

    def search_text(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        tokenized_query = list(jieba.cut(query, cut_all=False))
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_n = np.argsort(doc_scores)[::-1][:min(top_k, len(self.txt_ids))]
        
        results = []
        for idx in top_n:
            doc_id = self.txt_id_map[idx]
            score = doc_scores[idx]
            results.append((doc_id, score))
        return results

    def reciprocal_rank_fusion(self, results_a, results_b, k=60):
        rrf_score = {}
        for rank, (doc_id, _) in enumerate(results_a):
            rrf_score[doc_id] = rrf_score.get(doc_id, 0) + 1.0 / (k + rank + 1)
        for rank, (doc_id, _) in enumerate(results_b):
            rrf_score[doc_id] = rrf_score.get(doc_id, 0) + 1.0 / (k + rank + 1)
        return sorted(rrf_score.items(), key=lambda x: x[1], reverse=True)

    def run_experiment(self, query: str):
        print(f"\n{'='*20}\n🔎 Query: {query}\n{'='*20}")
        
        vis_res = self.search_visual(query, TOP_K)
        txt_res = self.search_text(query, TOP_K)
        hybrid_res = self.reciprocal_rank_fusion(vis_res, txt_res, k=RRF_K)[:TOP_K]
        
        # 格式化输出
        print(f"{'Rank':<5} | {'Visual (VisRAG)':<35} | {'Text (BM25)':<35} | {'Hybrid (RRF)':<35}")
        print("-" * 120)
        
        for i in range(TOP_K):
            v = f"{vis_res[i][0]} ({vis_res[i][1]:.2f})" if i < len(vis_res) else ""
            t = f"{txt_res[i][0]} ({txt_res[i][1]:.1f})" if i < len(txt_res) else ""
            h = f"{hybrid_res[i][0]} ({hybrid_res[i][1]:.4f})" if i < len(hybrid_res) else ""
            print(f"{i+1:<5} | {v[-35:]:<35} | {t[-35:]:<35} | {h[-35:]:<35}")

if __name__ == "__main__":
    retriever = HybridRetriever()
    
    # 测试 Query
    queries = [
        "  如 图 所 ⽰ ， 以 8 m / s 匀 速 ⾏ 驶 的 汽 车 即 将 通 过 路 口 ， 绿 灯 还 有 2 s 将 熄 灭 ， 此 时 汽 车 距 离 停 车 线 1 8 m 。 该 车 加 速 时 的 最 ⼤ 加 速 度 ⼤ ⼩ 为 2 m / s ‘ ， 减 速 时 的 最 ⼤ 加 速 度 ⼤ ⼩ 为 5 m / s 。 此 路 段 允 许 ⾏ 驶 的 最 ⼤ 速 度 为 1 2 . 5 m / s ， 下 列 说 法 中 正 确 的 ",
        "  为 了 解 释 地 球 的 磁 性 ， 1 9 世 纪 安 培 假 设 ： 地 球 的 磁 场 是 由 绕 过 地 ⼼ 的 轴 的 环 形 电 流 1 引 起 的 。 在 下 列 四 幅 图 中 ， 正 确 表 ⽰ 安 培 假 设 中 环 形 电 流 ⽅ 向 的 是 （ ） 。",
        "  某 容 器 中 的 空 ⽓ 被 光 滑 活 塞 封 住 ， 容 器 和 活 塞 绝 热 性 能 良 好 ， 空 ⽓ 可 视 为 理 想 ⽓ 体 。 初 始 时 容 器 中 空 ⽓ 的 温 度 与 外 界 相 同 ， 压 强 ⼤ 于 外 界 。 现 使 活 塞 缓 慢 移 动 ， 直 ⾄ 容 器 中 的 空 ⽓ 压 强 与 外 界 相 同 。 此 时 ， 容 器 中 空 ⽓ 的 温 度 （ 填 “ ⾼ 于 ” “ 低 于 ” 或 “ 等 于 ” ） 外 界 温 度 ， 容 器 中 空 ⽓ 的 密 度 （ 填 “ ⼤ 于 ” “ ⼩ 于 ” 或 “ 等 于 ” ） 外 界 空 ⽓ 的 密 度 。"
    ]
    
    for q in queries:
        retriever.run_experiment(q)