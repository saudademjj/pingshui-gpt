"""
全局配置 —— 针对 MacBook Air M4 (无散热) 优化

设计目标：
1. 模型规模约 1-2M 参数，单步训练 < 50ms
2. 总训练时间控制在 5-10 分钟内，避免严重热降频
3. 优先使用 MPS（Apple Silicon GPU），自动 fallback CPU
"""
from dataclasses import dataclass, asdict
import os
import torch


def pick_device() -> str:
    """自动挑选最优设备：MPS > CUDA > CPU"""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class ModelConfig:
    # ---- 模型结构 ----
    vocab_size: int = 0          # 由 tokenizer 在运行时填充
    block_size: int = 64         # 上下文长度（字符数）
    n_layer: int = 4             # Transformer block 层数
    n_head: int = 4              # 多头注意力头数
    n_embd: int = 192            # 嵌入维度，必须能被 n_head 整除
    dropout: float = 0.1         # 适中正则
    bias: bool = False           # LayerNorm/Linear 是否使用 bias
    # ---- v2 改进项（默认开启）----
    use_rope: bool = True        # 旋转位置编码 (RoPE)，替代 learned pos embedding
    use_rmsnorm: bool = True     # RMSNorm，替代 LayerNorm
    rope_base: float = 10000.0   # RoPE 旋转基底
    # ---- v10/v12 架构升级（默认关闭，保证 v5–v11 ckpt 100% 向后兼容）----
    use_swiglu: bool = False     # SwiGLU 门控前馈网络（同参数量下对小模型更优）
    use_qk_norm: bool = False    # Q/K 逐头 RMSNorm（大 batch bf16 稳训）
    n_kv_head: int = 0           # GQA KV 头数（0 表示等于 n_head 即标准 MHA，向后兼容）
    # ---- v13-Frontier 架构升级（默认关闭，100% 兼容 v5–v12 ckpt）----
    use_gated_attn: bool = False      # NeurIPS 2025 Best Paper (Qwen3-Next): SDPA 输出逐维 Sigmoid 门控，消除 attention sink
    use_value_residual: bool = False  # ResFormer / modded-nanogpt: 层间 Value Residual (v_l = (1-λ)*v_l + λ*v_0)
    use_x0_residual: bool = False     # modded-nanogpt: 每层可学习残差缩放 + 初始词嵌入 x0 跳跃连接
    use_post_norm: bool = False       # Gemma-3 / DeepSeek-V3 Sandwich Post-RMSNorm
    logit_softcap: float = 0.0        # Gemma-2/3 输出 logit 软截断 cap * tanh(logits / cap)（0=关闭）
    mtp_depth: int = 0                # DeepSeek-V3 Multi-Token Prediction 深度（训练期预测 t+2..t+1+d；推理可置 0 零开销）
    # ---- v14-Diff 架构升级（默认关闭，100% 兼容 v5–v13 ckpt）----
    use_diff_attn: bool = False       # Microsoft ICLR 2025 Differential Attention (softmax(Q1K1) - λ softmax(Q2K2))
    drop_path: float = 0.0            # Stochastic Depth 残差路径随机丢弃上限（按层线性递增，推理期自动关闭）
    # ---- v15-MoE 架构升级（DeepSeek-V3 细粒度共享+路由 MoE，无辅助损失动态偏置均衡）----
    use_moe: bool = False             # 是否将 FFN 替换为 DeepSeek-V3 Fine-Grained Shared+Routed MoE
    n_shared_experts: int = 2         # 始终激活的共享专家数
    n_routed_experts: int = 8         # 细粒度路由专家数
    moe_top_k: int = 2                # 每 token 激活的路由专家数
    moe_expert_dim: int = 448         # 单个细粒度专家的 SwiGLU 隐层维度
    moe_bias_lr: float = 0.001        # Aux-Loss-Free 动态路由偏置更新步长
    # ---- v16-mHC-Engram 架构升级（DeepSeek 2026 流形约束超连接 + 古典二字词 Engram 记忆）----
    use_mhc: bool = False             # DeepSeek 2026 Manifold-Constrained Hyper-Connections (Birkhoff 双随机残差流)
    mhc_streams: int = 4              # mHC 并行残差流数量 S（通常为 4）
    use_engram: bool = False          # DeepSeek 2026 Classical Bigram Engram 哈希记忆表（O(1) 检索古诗二字词组）
    engram_buckets: int = 32768       # 2-gram 哈希桶数
    engram_dim: int = 128             # Engram 嵌入维度
    # ---- v10 主线 A：格律辅助损失头（默认关闭，向后兼容 v5–v9）----
    use_prosody_head: bool = False   # 是否启用「句末平仄 + 韵部」辅助投影头
    n_rhyme_classes: int = 31        # 平水韵 30 平声韵部 + 0(无/非韵脚)；用 31 类
    n_tone_classes: int = 3          # 句末平仄：0=平 1=仄 2=ignore 占位（实际用 ignore_index）
    # ---- v10 主线 D：篇章连贯判别头（默认关闭）----
    use_coherence_head: bool = False  # 篇章表示 → MLP → 二分类（连贯 vs 打乱/跑题）
    coh_pool: str = "mean"            # "last"（因果末位有效 token，推荐 v10）或 "mean"（旧兼容）
    # ---- v10 训练显存：梯度检查点（默认关闭；大模型 v10_xl 用算力换显存以吃满 96GB）----
    grad_checkpoint: bool = False


@dataclass
class TrainConfig:
    # ---- 训练 ----
    batch_size: int = 64
    max_iters: int = 4000        # 总训练步数
    eval_interval: int = 200     # 每多少步评估一次
    eval_iters: int = 30         # 评估时采样的 batch 数量
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 200
    weight_decay: float = 0.01   # 大数据下少量 weight decay
    grad_clip: float = 1.0
    seed: int = 1337
    # ---- v2 训练改进 ----
    label_smoothing: float = 0.05  # 标签平滑，缓解过拟合
    early_stop_patience: int = 6   # 连续 N 次 val 未改善则停
    # ---- 设备 ----
    device: str = pick_device()
    num_threads: int = 6         # M4 性能核数量，避免与能效核争用
    # ---- 路径 ----
    data_path: str = "data/poetry.txt"
    ckpt_path: str = "checkpoints/mini_gpt_v5.pt"
    loss_curve_path: str = "figures/loss_curve.png"
    samples_path: str = "outputs/samples.txt"


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)


def device_info(device: str) -> str:
    if device == "mps":
        return "Apple Silicon GPU (MPS)"
    if device == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return f"CPU ({os.cpu_count()} cores)"


if __name__ == "__main__":
    mc = ModelConfig()
    tc = TrainConfig()
    print("ModelConfig:", asdict(mc))
    print("TrainConfig:", asdict(tc))
    print("Device:", device_info(tc.device))
