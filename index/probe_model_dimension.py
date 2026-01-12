import torch
from transformers import AutoModel, AutoTokenizer

# 配置
MODEL_NAME = "/mnt/DISK/xjk/code/hf/data/model/VisRAG-Ret"

def probe_dimension():
    print(f"[-] Loading model config from {MODEL_NAME} to verify dimensions...")
    
    # 仅加载模型结构，不加载权重以节省时间 (如果允许)
    # 但为了严谨，我们加载完整模型以确保 projection 层存在（如果有）
    try:
        model = AutoModel.from_pretrained(
            MODEL_NAME, 
            trust_remote_code=True, 
            torch_dtype=torch.float16  # 使用 fp16 模拟实际环境
        ).cuda()
        model.eval()
    except Exception as e:
        print(f"[!] Model loading failed: {e}")
        return

    # 构造一个 Dummy Input (模拟一张空白图像的输入)
    # 严谨性：我们需要知道模型接受的 hidden_state 维度，或者直接构造 image input
    # 由于 VisRAG-Ret 基于 MiniCPM-V，我们直接查看其 config 属性作为第一重验证
    # 然后运行一次 forward 作为第二重验证
    
    print("\n[1] Static Config Inspection:")
    if hasattr(model, 'config'):
        print(f"    model.config.hidden_size: {getattr(model.config, 'hidden_size', 'Not Found')}")
        print(f"    model.config.vision_config.hidden_size: {getattr(model.config.vision_config, 'hidden_size', 'Not Found') if hasattr(model.config, 'vision_config') else 'N/A'}")
    
    print("\n[2] Dynamic Forward Pass Verification:")
    # 我们构造一个极其简单的文本输入来触发 encode 逻辑 (根据官方 demo，encode 函数通用)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    
    # 模拟 VisRAG 官方 demo 中的输入构造
    # 这是一个文本 Query，通过文本 Query 的 embedding 维度推断 Image embedding 维度
    # 因为 VisRAG 是双塔结构，Query 和 Image 必须映射到同一维度空间
    text_input = ["Test Dimension Probe"]
    inputs = {
        "text": text_input,
        'image': [None],
        'tokenizer': tokenizer
    }
    
    try:
        with torch.no_grad():
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state
            
            # 使用官方 Pooling 逻辑
            attention_mask = outputs.attention_mask
            attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
            s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
            d = attention_mask_.sum(dim=1, keepdim=True).float()
            reps = s / d
            
            print(f"    Output Tensor Shape: {reps.shape}")
            print(f"    Detected Embedding Dimension: {reps.shape[1]}")
            
    except Exception as e:
        print(f"[!] Forward pass failed: {e}")

if __name__ == "__main__":
    probe_dimension()