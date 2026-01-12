import os
import json
import torch
import pickle
import sys
import numpy as np

# =================配置区域=================
# 输入目录：即 build_visual_index.py 的 OUTPUT_DIR
VIS_INDEX_DIR = "output/index/vis"
TXT_INDEX_DIR = "output/index/txt"
# =========================================

# 终端颜色代码，用于显著区分通过/失败
class Colors:
    HEADER = '\033[95m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_pass(msg):
    print(f"[{Colors.OKGREEN}PASS{Colors.ENDC}] {msg}")

def print_fail(msg):
    print(f"[{Colors.FAIL}FAIL{Colors.ENDC}] {msg}")
    return False

def print_info(key, value):
    print(f"  > {key}: {Colors.BOLD}{value}{Colors.ENDC}")

def check_visual_index():
    print(f"\n{Colors.HEADER}=== 正在检查视觉索引 (Visual Index) ==={Colors.ENDC}")
    
    pt_path = os.path.join(VIS_INDEX_DIR, 'visrag_embeddings.pt')
    json_path = os.path.join(VIS_INDEX_DIR, 'visrag_ids.json')

    # 1. 存在性检查
    if not os.path.exists(pt_path) or not os.path.exists(json_path):
        return print_fail(f"文件缺失: 请检查 {VIS_INDEX_DIR} 下是否存在 .pt 和 .json 文件")
    print_pass("索引文件存在")

    try:
        # 2. 加载数据
        # map_location='cpu' 防止检查时占用显存
        embeddings = torch.load(pt_path, map_location='cpu')
        with open(json_path, 'r', encoding='utf-8') as f:
            doc_ids = json.load(f)
        
        # 3. 维度观测 (实验确定维度)
        if len(embeddings.shape) != 2:
            return print_fail(f"Tensor 形状错误: 期望 2D (N, D)，实际为 {embeddings.shape}")
        
        num_vecs, observed_dim = embeddings.shape
        print_pass("Tensor 加载成功")
        print_info("观测到的向量数量 (N)", num_vecs)
        print_info("观测到的特征维度 (D)", observed_dim) # 这里直接输出实际维度，不猜测

        # 4. 对齐检查 (Alignment Check)
        num_ids = len(doc_ids)
        if num_vecs != num_ids:
            return print_fail(f"数据不对齐! 向量数 ({num_vecs}) != ID数 ({num_ids})")
        print_pass("元数据对齐 (IDs vs Embeddings)")

        # 5. 数值稳定性检查 (NaNs/Infs)
        if torch.isnan(embeddings).any() or torch.isinf(embeddings).any():
            return print_fail("检测到 NaN 或 Inf 数值! 索引包含无效数据，必须重新构建。")
        print_pass("数值稳定性 (无 NaN/Inf)")

        # 6. 归一化检查 (Normalization Check)
        # 理论上 VisRAG 需要 L2 Normalize，模长应约为 1.0
        # 我们随机抽样 5 个向量进行验证，避免计算量过大
        sample_indices = torch.randint(0, num_vecs, (min(5, num_vecs),))
        samples = embeddings[sample_indices]
        norms = torch.norm(samples, p=2, dim=1)
        
        # 允许浮点误差 (epsilon 1e-4)
        is_normalized = torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
        
        if is_normalized:
            print_pass("L2 归一化验证 (Norm ≈ 1.0)")
        else:
            print(f"[{Colors.WARNING}WARNING{Colors.ENDC}] 向量未严格归一化 (Norms: {norms.tolist()})")
            print("  注意: 如果使用余弦相似度，这不影响排序结果，但影响分数绝对值。")

    except Exception as e:
        return print_fail(f"读取或验证过程中发生异常: {str(e)}")

    return True

def check_text_index():
    print(f"\n{Colors.HEADER}=== 正在检查文本索引 (BM25 Index) ==={Colors.ENDC}")
    
    pkl_path = os.path.join(TXT_INDEX_DIR, 'bm25_index.pkl')
    json_path = os.path.join(TXT_INDEX_DIR, 'bm25_ids.json')

    if not os.path.exists(pkl_path) or not os.path.exists(json_path):
        print(f"[{Colors.WARNING}SKIP{Colors.ENDC}] 文本索引文件未找到 (如果只测试视觉路可忽略)")
        return True

    try:
        # 1. 加载
        with open(pkl_path, 'rb') as f:
            bm25 = pickle.load(f)
        with open(json_path, 'r', encoding='utf-8') as f:
            doc_ids = json.load(f)

        # 2. 语料库大小检查
        # rank_bm25 对象包含 corpus_size 属性
        corpus_size = getattr(bm25, 'corpus_size', None)
        if corpus_size is None:
             # 旧版本可能叫 doc_len 等，尝试获取
             corpus_size = len(bm25.doc_len)

        print_info("BM25 索引文档数", corpus_size)
        print_info("记录的 ID 数量", len(doc_ids))

        # 3. 对齐检查
        if corpus_size != len(doc_ids):
            return print_fail(f"数据不对齐! 索引文档数 ({corpus_size}) != ID数 ({len(doc_ids)})")
        print_pass("元数据对齐")

        # 4. 平均文档长度 (统计信息)
        avg_dl = getattr(bm25, 'avgdl', 0)
        print_info("平均文档长度 (Tokens)", f"{avg_dl:.2f}")
        
        if avg_dl < 1.0:
            print(f"[{Colors.WARNING}WARNING{Colors.ENDC}] 平均文档长度极短 (<1)。分词可能失败，或输入为空。")

    except Exception as e:
        return print_fail(f"验证文本索引时出错: {str(e)}")
    
    return True

if __name__ == "__main__":
    # 强制 UTF-8 输出 (防止 Windows 终端乱码)

    print(f"开始检查视觉索引目录: {os.path.abspath(VIS_INDEX_DIR)}")
    
    vis_ok = check_visual_index()

    print(f"\n开始检查文本索引目录: {os.path.abspath(TXT_INDEX_DIR)}")
    text_ok = check_text_index()

    print(f"\n{Colors.HEADER}=== 最终报告 ==={Colors.ENDC}")
    if vis_ok and text_ok:
        print(f"{Colors.OKGREEN}所有检查通过! 索引文件健康，可以进行检索实验。{Colors.ENDC}")
    else:
        print(f"{Colors.FAIL}检查发现严重错误，请根据上方日志修复后再进行实验。{Colors.ENDC}")
        sys.exit(1)