import jieba
from rank_bm25 import BM25Okapi
import pickle
import json
import os
from tqdm import tqdm

def build_text_index(cleaned_json_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    with open(cleaned_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    corpus = []
    doc_ids_map = []
    
    print("Tokenizing text corpus...")
    for entry in tqdm(data):
        text = entry.get('cleaned_text', "")
        if not text:
            continue
            
        # 1. 分词 (Tokenization)
        # 使用精确模式，适合搜索引擎
        tokens = list(jieba.cut(text, cut_all=False))
        
        corpus.append(tokens)
        doc_ids_map.append(entry['id'])
        
    # 2. 构建 BM25 对象
    print("Building BM25 index...")
    bm25 = BM25Okapi(corpus)
    
    # 3. 保存 (Serialization)
    # 注意：BM25 对象保存后依赖 rank_bm25 版本，环境迁移需注意
    with open(os.path.join(output_dir, 'bm25_index.pkl'), 'wb') as f:
        pickle.dump(bm25, f)
        
    with open(os.path.join(output_dir, 'bm25_ids.json'), 'w') as f:
        json.dump(doc_ids_map, f)
        
    print(f"文本索引构建完成。Documents: {len(corpus)}")

cleaned_json_path = '/mnt/DISK/xjk/code/hf/data/dataset/physics/processed_data/ocr_results_cleaned.json'
output_dir = './output/index/'
build_text_index(cleaned_json_path, output_dir)