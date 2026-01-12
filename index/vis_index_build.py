import os
import json
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import logging

# =================配置区域=================
# 输入文件：清洗后的 JSON 文件 (上一阶段的产出)
INPUT_JSON_PATH = "/mnt/DISK/xjk/code/hf/data/dataset/physics/processed_data/ocr_results_cleaned.json"

# 输出目录：存放向量文件和ID映射
OUTPUT_DIR = "output/index/vis"

# 模型路径 (HuggingFace ID)
MODEL_NAME = "/mnt/DISK/xjk/code/hf/data/model/VisRAG-Ret"

# 批处理大小：根据 3090 (24GB) 显存调整
# VisRAG-Ret 基于 MiniCPM-V，图像编码显存占用较大，建议从 4 或 8 开始尝试
BATCH_SIZE = 4 

# 随机种子 (复现性)
SEED = 42
# =========================================

# 设置日志
logging.basicConfig(
    filename='experiment_visual_indexing.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def weighted_mean_pooling(hidden, attention_mask):
    """
    官方提供的加权平均池化函数。
    对因果注意力模型生成的 Embedding 进行处理，给予后部 Token 更高权重。
    """
    attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
    s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
    d = attention_mask_.sum(dim=1, keepdim=True).float()
    reps = s / d
    return reps

class VisualIndexer:
    def __init__(self, model_path):
        print(f"Loading model: {model_path} ...")
        # 使用 bfloat16 以节省显存并保持精度 (3090支持 BF16)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16, 
            trust_remote_code=True
        ).cuda()
        self.model.eval()
        print("Model loaded successfully.")

    @torch.no_grad()
    def encode_images(self, image_list):
        """
        专门处理图像列表的编码函数
        """
        # 构造 VisRAG-Ret 要求的输入格式
        # 注意：Document 侧不需要 Instruction，直接输入 Image
        inputs = {
            "text": [''] * len(image_list), # 图像编码时文本为空
            'image': image_list,
            'tokenizer': self.tokenizer
        }
        
        # 前向传播
        outputs = self.model(**inputs)
        attention_mask = outputs.attention_mask
        hidden = outputs.last_hidden_state

        # 池化与归一化
        reps = weighted_mean_pooling(hidden, attention_mask)
        # L2 Normalization 是余弦相似度检索的前提
        embeddings = F.normalize(reps, p=2, dim=1)
        
        # 转回 CPU 节省显存，保持 Tensor 格式以便最终拼接
        return embeddings.cpu()

def main():
    set_seed(SEED)
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 1. 加载数据
    print(f"Reading data from {INPUT_JSON_PATH}...")
    try:
        with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File {INPUT_JSON_PATH} not found.")
        return

    indexer = VisualIndexer(MODEL_NAME)
    
    all_embeddings = []
    valid_doc_ids = []
    
    # 2. 批处理循环
    total_docs = len(data)
    for i in tqdm(range(0, total_docs, BATCH_SIZE), desc="Indexing Images"):
        batch_entries = data[i : i + BATCH_SIZE]
        
        batch_images = []
        batch_ids_current = []
        
        # 2.1 加载图片并预处理
        for entry in batch_entries:
            img_path = entry.get('image_path')
            doc_id = entry.get('id')
            
            if not img_path or not os.path.exists(img_path):
                logging.warning(f"Image not found: {img_path} (ID: {doc_id})")
                continue
                
            try:
                # 必须转为 RGB，防止 PNG Alpha 通道报错
                img = Image.open(img_path).convert('RGB')
                batch_images.append(img)
                batch_ids_current.append(doc_id)
            except Exception as e:
                logging.error(f"Error loading image {img_path}: {e}")
                continue
        
        if not batch_images:
            continue

        # 2.2 编码
        try:
            batch_emb = indexer.encode_images(batch_images)
            all_embeddings.append(batch_emb)
            valid_doc_ids.extend(batch_ids_current)
        except RuntimeError as e:
            if "out of memory" in str(e):
                print("\nError: GPU Out of Memory! Try reducing BATCH_SIZE.")
                torch.cuda.empty_cache()
                exit(1)
            else:
                logging.error(f"Encoding error at batch {i}: {e}")
                continue

    # 3. 结果保存
    if all_embeddings:
        print("Concatenating tensors...")
        final_tensor = torch.cat(all_embeddings, dim=0)
        
        # 严谨性检查：向量数量必须等于 ID 数量
        assert final_tensor.shape[0] == len(valid_doc_ids), \
            f"Mismatch! Embeddings: {final_tensor.shape[0]}, IDs: {len(valid_doc_ids)}"
        
        save_pt_path = os.path.join(OUTPUT_DIR, 'visrag_embeddings.pt')
        save_id_path = os.path.join(OUTPUT_DIR, 'visrag_ids.json')
        
        torch.save(final_tensor, save_pt_path)
        with open(save_id_path, 'w', encoding='utf-8') as f:
            json.dump(valid_doc_ids, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Indexing complete.")
        print(f"   Embeddings saved to: {save_pt_path}")
        print(f"   Shape: {final_tensor.shape}")
        print(f"   IDs saved to: {save_id_path}")
    else:
        print("❌ No embeddings were generated. Check your data paths.")

if __name__ == "__main__":
    main()