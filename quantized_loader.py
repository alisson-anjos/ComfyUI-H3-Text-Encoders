"""Single-file quantized text encoders (ComfyUI layout) through Hugging Face transformers.

A file such as ``qwen4_35b_a3b_w4a8_gptq.safetensors`` (written by LatentFlow's Quantize / Convert Model with Single
File) holds every tensor of a model, its quantized matrices packed in ComfyUI's layout: ``<layer>.weight`` plus side
tensors (``weight_scale``, ``weight_s_rel``, ``weight_s_channel``, ``weight_codebook``) and a ``comfy_quant``
description. It carries no configuration or tokenizer, so they come from the model it was made from (its
``base_model`` metadata, or a repository the user names), downloaded once next to the file without any weights.

transformers then loads the float tensors as usual and leaves the packed matrices out; this module keeps them packed,
as buffers of the modules that own them (so ``model.to(...)`` moves them like any weight), and expands each one only
while its module runs. In a mixture-of-experts bank only the experts the router picked are expanded. Embedding tables
over 1 GB (Qwen4's n-gram table) stay in CPU memory and are looked up row by row, whatever ``model.to`` does.
A 35B mixture of experts in W4A8 runs this way in about 21 GB of GPU memory.

The packed formats are decoded with comfy-kitchen, which ComfyUI installs.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

_GROUPED = {"w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"}
_SIDES = ("weight_scale", "weight_s_rel", "weight_s_channel", "weight_codebook", "pre_quant_scale")
_LARGE_TABLE = 1 << 30  # bytes
_SHARD = re.compile(r"^(?P<table>.*)\.shard_(?P<index>\d+)\.weight$")
_PER_EXPERT = re.compile(r"^(?P<bank>.*\.experts)\.(?P<expert>\d+)\.(?P<piece>gate_proj|up_proj|down_proj)\.weight$")
# what a configuration folder needs, and never weights or repository code
_CONFIG_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "tiktoken*", "merges.txt", "vocab.*",
                 "tokenizer*", "tokenizer-compat/*"]
_NOT_CONFIG = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.py", "*.safetensors.index.json"]


# ------------------------------------------------------------------------------------------------ the file


def read_header(path: Path) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """(tensor entries, metadata) of a .safetensors file, without reading its tensors."""
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    metadata = header.pop("__metadata__", None) or {}
    return header, metadata


def is_quantized_file(path: Path) -> bool:
    """A single .safetensors file holding ComfyUI-layout quantized layers."""
    try:
        header, metadata = read_header(path)
    except Exception:
        return False
    return "_quantization_metadata" in metadata or any(key.endswith(".comfy_quant") for key in header)


def base_model(path: Path) -> Optional[str]:
    """The repository a single file was made from, when its metadata names it."""
    try:
        return read_header(path)[1].get("base_model") or None
    except Exception:
        return None


def config_folder(path: Path, repo_id: str) -> Path:
    """A folder transformers can load: ``repo_id``'s configuration and tokenizer files (no weights, no code),
    with ``model.safetensors`` linking to the single file. Made once, next to the file (hidden)."""
    from huggingface_hub import snapshot_download

    path = Path(path).resolve()
    folder = path.parent / f".{path.stem}.hf"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "config.json").is_file():
        snapshot_download(repo_id=repo_id, local_dir=str(folder), allow_patterns=_CONFIG_FILES,
                          ignore_patterns=_NOT_CONFIG)
    for stale in folder.glob("*.safetensors.index.json"):
        stale.unlink()
    link = folder / "model.safetensors"
    if not link.exists():
        try:
            os.symlink(path, link)
        except OSError:  # Windows without symlink rights: a hard link (same drive) costs no space either
            try:
                os.link(path, link)
            except OSError as exc:
                raise RuntimeError(
                    f"[H3 Text Encoders] Could not link {path.name} into {folder}: enable symlinks (Windows developer mode) "
                    "or keep the file on the same drive as ComfyUI's models folder.") from exc
    return folder


# ------------------------------------------------------------------------------------------------ decoding


def _description(handle, layer: str, metadata_layers: Dict[str, Any]) -> Optional[dict]:
    key = f"{layer}.comfy_quant"
    if key in handle.keys():
        return json.loads(bytes(handle.get_tensor(key).tolist()).decode())
    return metadata_layers.get(layer)


def _decode(description: dict, value: torch.Tensor, sides: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
    """A packed weight in float32."""
    kind = description.get("format")
    scale = sides.get("weight_scale")
    if kind in _GROUPED:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight

        group, rotation = int(description.get("group_size", 16)), int(description.get("convrot_groupsize", 256))
        s_rel, s_channel, codebook = sides["weight_s_rel"], sides["weight_s_channel"], sides.get("weight_codebook")
        if value.dim() == 3:  # an expert bank [E, N, ...]: rows decode independently, so all in one call
            experts, rows = value.shape[:2]
            flat = dequantize_w4a8_int8_weight(value.reshape(experts * rows, -1), s_rel.reshape(experts * rows, -1),
                                               s_channel.reshape(-1).float(), codebook, None, group, rotation,
                                               torch.float32)
            weight = flat.reshape(experts, rows, -1)
        else:
            weight = dequantize_w4a8_int8_weight(value, s_rel, s_channel.float(), codebook, None, group, rotation,
                                                 torch.float32)
    elif kind == "int8_tensorwise":
        weight = value.float() * scale.float()
        settings = {**description.get("params", {}), **description}
        if settings.get("convrot"):
            from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight

            weight = rotate_int8_convrot_weight(weight, int(settings.get("convrot_groupsize", 256)))
    elif kind == "float8_e4m3fn":
        weight = value.float() if scale is None else value.float() * scale.float()
    else:
        raise RuntimeError(f"[H3 Text Encoders] quantized format '{kind}' is not supported by this loader "
                           "(supported: W3A8-W6A8 int, int8, fp8).")
    smoothing = sides.get("pre_quant_scale")
    return weight if smoothing is None else weight * smoothing.float()[None, :]


# ------------------------------------------------------------------------------------------------ names


def _parameter(params: Dict[str, nn.Parameter], name: str) -> Optional[str]:
    """``name`` as the model calls it: the same, or with the head's ``model.`` prefix added or removed."""
    for candidate in (name, name.removeprefix("model."), f"model.{name}"):
        if candidate in params:
            return candidate
    return None


def _target(params: Dict[str, nn.Parameter], key: str, rows: int) -> Optional[Tuple[str, tuple]]:
    """The parameter a quantized tensor goes to and the part of it: the whole parameter, the rows of one piece of a
    table stored in equal pieces (``<table>.shard_<i>.weight``, joined in order as transformers does), or one expert
    of a fused bank (``experts.<e>.gate_proj.weight`` ...)."""
    name = _parameter(params, key) or _parameter(params, key.removesuffix(".weight"))
    if name is not None:
        return name, ()
    shard = _SHARD.match(key)
    if shard is not None:
        name = _parameter(params, f"{shard['table']}.weight")
        if name is not None:
            start = int(shard["index"]) * rows
            return name, (slice(start, start + rows),)
    expert = _PER_EXPERT.match(key)
    if expert is not None:
        piece = expert["piece"]
        name = _parameter(params, f"{expert['bank']}.{'down_proj' if piece == 'down_proj' else 'gate_up_proj'}")
        if name is None or params[name].dim() != 3:
            return None
        if piece == "down_proj":
            return name, (int(expert["expert"]),)
        half = params[name].shape[1] // 2
        return name, (int(expert["expert"]), slice(0, half) if piece == "gate_proj" else slice(half, None))
    return None


def _layer_of(key: str, layers: Dict[str, Any]) -> Optional[str]:
    if key.endswith(".weight") and key.removesuffix(".weight") in layers:
        return key.removesuffix(".weight")
    return key if key in layers else None


def _quantized_layers(path: Path) -> Dict[str, Optional[dict]]:
    header, metadata = read_header(path)
    listed = json.loads(metadata["_quantization_metadata"]).get("layers", {}) if "_quantization_metadata" in metadata else {}
    layers: Dict[str, Optional[dict]] = {key.removesuffix(".comfy_quant"): None for key in header if key.endswith(".comfy_quant")}
    for layer, description in listed.items():
        layers[layer] = description
    return layers


def filled_parameters(params: Dict[str, nn.Parameter], path: Path) -> set:
    """Names of the parameters :func:`hold` writes, so the loader need not initialise them first."""
    header, _ = read_header(path)
    layers = _quantized_layers(path)
    found = set()
    for key, entry in header.items():
        layer = _layer_of(key, layers)
        if layer is None or key.endswith(".comfy_quant") or key[len(layer):].lstrip(".") in _SIDES:
            continue
        hit = _target(params, key, int(entry["shape"][0]))
        if hit is not None:
            found.add(hit[0])
    return found


# ------------------------------------------------------------------------------------------------ holding


def hold(model: nn.Module, path: Path) -> int:
    """Keep the packed matrices of ``path`` in ``model``, expanded only while their module runs. Returns how many."""
    from safetensors import safe_open

    params = dict(model.named_parameters())
    owners: Dict[str, Tuple[nn.Module, str]] = {}
    for module_name, module in model.named_modules():
        for leaf, _ in module.named_parameters(recurse=False):
            owners[f"{module_name}.{leaf}" if module_name else leaf] = (module, leaf)
    layers = _quantized_layers(path)
    entries: Dict[str, List[Tuple[tuple, str, dict]]] = {}  # parameter -> [(part, key, description)]
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata_layers = layers
        for key in handle.keys():
            layer = _layer_of(key, layers)
            if layer is None or key.endswith(".comfy_quant") or key[len(layer):].lstrip(".") in _SIDES:
                continue
            hit = _target(params, key, int(handle.get_slice(key).get_shape()[0]))
            if hit is None:
                raise RuntimeError(f"[H3 Text Encoders] quantized tensor {key} of {path.name} has no parameter in the model.")
            description = _description(handle, layer, metadata_layers) or {}
            entries.setdefault(hit[0], []).append((hit[1], key, description))
        held = 0
        for name, parts in entries.items():
            module, leaf = owners[name]
            parameter = params[name]
            shape, dtype = tuple(parameter.shape), parameter.dtype
            if isinstance(module, nn.Embedding) and all(_rowwise(d, handle, k) for _, k, d in parts):
                _look_up(module, parameter, [(part, handle.get_tensor(k), handle.get_tensor(_side_key(k, layers, "weight_scale")))
                                             for part, k, _ in parts])
                held += len(parts)
                continue
            stored = []
            for index, (part, key, description) in enumerate(parts):
                layer = _layer_of(key, layers)
                prefix = f"_pk_{leaf}_{index}"
                module.register_buffer(f"{prefix}_value", handle.get_tensor(key), persistent=False)
                sides = []
                for side in _SIDES:
                    side_key = f"{layer}.{side}"
                    if side_key in handle.keys():
                        module.register_buffer(f"{prefix}_{side}", handle.get_tensor(side_key), persistent=False)
                        sides.append(side)
                stored.append((part, prefix, sides, description))
                held += 1
            parameter.data = torch.empty(0, dtype=dtype)
            plan = getattr(module, "_pk_plan", [])
            plan.append((leaf, shape, dtype, stored))
            module._pk_plan = plan
    for module in {id(m): m for m, _ in owners.values() if hasattr(m, "_pk_plan")}.values():
        module.register_forward_pre_hook(_expand_hook, with_kwargs=True)
        module.register_forward_hook(_empty_hook)
    _tables_on_cpu(model)
    return held


def _side_key(key: str, layers, side: str) -> str:
    return f"{_layer_of(key, layers)}.{side}"


def _rowwise(description: dict, handle, key: str) -> bool:
    """int8 with one scale per row (no rotation): rows decode alone, so a table can be looked up without expanding."""
    if description.get("format") != "int8_tensorwise" or description.get("convrot"):
        return False
    scale_key = key.removesuffix(".weight") + ".weight_scale"
    return scale_key in handle.keys() and handle.get_slice(scale_key).get_shape()[0] == handle.get_slice(key).get_shape()[0]


def _routed(args, kwargs, banks: int) -> Optional[torch.Tensor]:
    """The experts a mixture-of-experts forward uses: its integer routing indices (``top_k_index``), if any."""
    for value in (*args, *kwargs.values()):
        if torch.is_tensor(value) and not value.is_floating_point() and value.dtype != torch.bool and value.numel():
            if int(value.max()) < banks:
                return value.unique()
    return None


def _expand_hook(module: nn.Module, args, kwargs) -> None:
    for leaf, shape, dtype, stored in module._pk_plan:
        parameter = module._parameters[leaf]
        value0 = module._buffers[f"{stored[0][1]}_value"]
        if parameter.numel() == 0:
            parameter.data = torch.empty(shape, dtype=dtype, device=value0.device)  # experts not routed stay unset
        experts = _routed(args, kwargs, shape[0]) if len(shape) == 3 and len(stored) == 1 and not stored[0][0] else None
        for part, prefix, sides, description in stored:
            value = module._buffers[f"{prefix}_value"]
            found = {side: module._buffers[f"{prefix}_{side}"] for side in sides}
            if experts is not None:
                banks = value.shape[0]
                value = value[experts]
                found = {s: (t[experts] if t.dim() > 0 and t.shape[0] == banks and t.numel() > 1 else t) for s, t in found.items()}
                parameter.data[experts] = _decode(description, value, found).to(dtype).reshape(len(experts), *shape[1:])
                continue
            target = parameter.data[part] if part else parameter.data
            target.copy_(_decode(description, value, found).to(dtype).reshape(target.shape))


def _empty_hook(module: nn.Module, _args, _output) -> None:
    for leaf, _shape, dtype, _stored in module._pk_plan:
        parameter = module._parameters[leaf]
        parameter.data = torch.empty(0, dtype=dtype, device=parameter.device)


def _look_up(module: nn.Embedding, parameter: nn.Parameter, parts) -> None:
    """An int8 table looked up row by row from CPU memory, never expanded."""
    parts = sorted(parts, key=lambda item: item[0][0].start if item[0] else 0)
    codes = torch.cat([value for _, value, _ in parts]) if len(parts) > 1 else parts[0][1]
    scales = torch.cat([scale.reshape(-1, 1) for _, _, scale in parts]).float()
    _replace_forward(module, parameter, lambda rows: codes[rows].float() * scales[rows])


def _tables_on_cpu(model: nn.Module) -> None:
    """Embedding tables over 1 GB leave the module tree: ``model.to("cuda")`` would otherwise copy them to the GPU."""
    for module in model.modules():
        if isinstance(module, nn.Embedding) and not getattr(module, "_pk_lookup", False):
            weight = module.weight
            if weight.numel() * weight.element_size() > _LARGE_TABLE:
                table = weight.data.cpu()
                _replace_forward(module, weight, lambda rows, table=table: table[rows])


def _replace_forward(module: nn.Embedding, parameter: nn.Parameter, rows_of: Callable[[torch.Tensor], torch.Tensor]) -> None:
    dtype, padding = parameter.dtype, module.padding_idx
    parameter.data = torch.empty(0, dtype=dtype)

    def forward(ids: torch.Tensor) -> torch.Tensor:
        flat = ids.cpu()
        rows = rows_of(flat)
        if padding is not None:
            rows = rows.masked_fill((flat == padding).unsqueeze(-1), 0)
        return rows.to(dtype).to(ids.device)

    module.forward = forward
    module._pk_lookup = True


# ------------------------------------------------------------------------------------------------ loading


def from_pretrained(factory, folder: Path, path: Path, dtype: torch.dtype):
    """``factory.from_pretrained(folder)`` for a single quantized file linked in ``folder``: the float tensors load
    as usual (transformers' own key conversions included), the packed ones are held by :func:`hold`."""
    from transformers import PreTrainedModel

    original = getattr(PreTrainedModel, "_initialize_missing_keys", None)

    def skip_filled(model, *args, **kwargs):  # would fill them with random values first: tens of GB for MoE
        params = dict(model.named_parameters())
        for name in filled_parameters(params, path):
            params[name]._is_hf_initialized = True
        return original(model, *args, **kwargs)

    if original is not None:
        PreTrainedModel._initialize_missing_keys = skip_filled
    try:
        model = factory.from_pretrained(str(folder), dtype=dtype, trust_remote_code=False, low_cpu_mem_usage=True,
                                        ignore_mismatched_sizes=True)
    finally:
        if original is not None:
            PreTrainedModel._initialize_missing_keys = original
    hold(model, path)
    return model
