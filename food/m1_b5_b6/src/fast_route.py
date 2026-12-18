"""Enable the exact single-token iterator used in the B5 pilot, per model object."""

from hashlib import sha256
from inspect import getsource
from textwrap import dedent
from types import MethodType
import check_moe


def routing(model):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    cfg = model.config
    if (cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok) != (
        48,
        128,
        8,
    ):
        raise RuntimeError("30B 模型配置不匹配")
    layers = [m for m in model.modules() if isinstance(m, Qwen3MoeSparseMoeBlock)]
    if len(layers) != 48 or any("forward" in vars(m) for m in layers):
        raise RuntimeError("MoE 层数量或已有封装不符合预期")
    original = Qwen3MoeSparseMoeBlock.forward
    digest = sha256(dedent(getsource(original)).encode()).hexdigest()[:16]
    if digest != "8f8ce1b81efd49fd":
        raise RuntimeError(f"forward 摘要 {digest} 与已测速版本不同，停止启用")
    return layers, original, check_moe.variant(original)


def install(model):
    layers, _, optimized = routing(model)
    for layer in layers:
        layer.forward = MethodType(optimized, layer)
    print(
        "已启用 30B 单 token 解码加速，48 层。多 token 预填充保持原逻辑。", flush=True
    )
