"""Inspect Qwen2 attention projections and attach a checked SFT adapter."""

from torch import nn


def projection_shapes(model: nn.Module, targets: list[str]) -> dict[str, tuple[int, int]]:
    """Map exact module names to weight shapes (out_features, in_features)."""
    if model.config.model_type != "qwen2":
        raise ValueError("Expected a Qwen2 causal language model")
    if (not isinstance(targets, list) or not targets or len(set(targets)) != len(targets)
            or not set(targets) <= {"q_proj", "k_proj", "v_proj", "o_proj"}):
        raise ValueError("Expected distinct Qwen attention projection names")
    expected = {f"model.layers.{i}.self_attn.{name}"
                for i in range(model.config.num_hidden_layers) for name in targets}
    found = {name: module for name, module in model.named_modules()
             if name.rsplit(".", 1)[-1] in targets}
    if not expected or expected != set(found):
        raise ValueError(f"Unexpected projection paths: {sorted(expected ^ set(found))}")
    shapes = {}
    for name, layer in found.items():
        if not isinstance(layer, nn.Linear):
            raise ValueError(f"{name}: expected an unwrapped linear projection")
        shapes[name] = (layer.out_features, layer.in_features)
    return shapes


def attach_lora(model: nn.Module, settings: dict) -> nn.Module:
    """Inject PEFT in place. Only the selected A and B matrices may train."""
    from peft import LoraConfig, TaskType, get_peft_model

    rank, alpha, dropout = settings["rank"], settings["alpha"], settings["dropout"]
    if type(rank) is not int or rank < 1 or type(alpha) is not int or alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive integers")
    if type(dropout) not in (int, float) or not 0 <= dropout < 1:
        raise ValueError("LoRA dropout must be in [0, 1)")
    shapes = projection_shapes(model, settings["target_modules"])
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=alpha,
                        lora_dropout=dropout, target_modules=list(shapes), bias="none",
                        init_lora_weights=True, use_rslora=False)
    wrapped = get_peft_model(model, config)
    expected = set()
    for name, (out_dim, in_dim) in shapes.items():
        module = wrapped.get_base_model().get_submodule(name)
        a = module.lora_A["default"].weight
        b = module.lora_B["default"].weight
        if a.shape != (rank, in_dim) or b.shape != (out_dim, rank):
            raise RuntimeError(f"{name}: unexpected LoRA matrix shapes")
        if module.scaling["default"] != alpha / rank:
            raise RuntimeError(f"{name}: unexpected LoRA scaling")
        expected.update((id(a), id(b)))
    trainable = {id(p) for p in wrapped.parameters() if p.requires_grad}
    if trainable != expected or len(trainable) != 2 * len(shapes):
        raise RuntimeError("Expected exactly two trainable matrices per projection")
    return wrapped
