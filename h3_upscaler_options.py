"""H3 学习型 3D latent upscaler 权重列表(按 checkpoint 架构过滤)。

models/latent_upscale_models/ 里同时放着三类互不兼容的权重:

* pure-3D 卷积上采样器 (conv_in/in_blocks/out_blocks) —— H3 可用;
* clean 因子化注意力上采样器 (base.*/stem/to_delta) —— H3 可用;
* LTX-2.5 LatentUpsampler —— 是 LTX 潜空间的权重, H3 根本加载不了。

下拉里混进 LTX 权重时, 运行时只会在 load_state_dict 里炸掉。这里按
checkpoint 自身结构过滤, 只列 H3 真正能用的权重。
"""

from __future__ import annotations

import importlib.util
import os

import folder_paths

FALLBACK = ["minimax_h3_latent_upscaler_3d_fp16.safetensors"]

_DISPATCH = None
_DISPATCH_TRIED = False


def _dispatch_module():
    """找到共享的 checkpoint 架构分派模块; 找不到返回 None。"""
    global _DISPATCH, _DISPATCH_TRIED
    if _DISPATCH_TRIED:
        return _DISPATCH
    _DISPATCH_TRIED = True
    try:
        bases = []
        try:
            bases.extend(str(p) for p in folder_paths.get_folder_paths("custom_nodes"))
        except Exception:
            pass
        try:
            bases.append(os.path.join(folder_paths.base_path, "custom_nodes"))
        except Exception:
            pass
        for base in bases:
            path = os.path.join(base, "Comfyui_Minimax_h3_latent_Upscaler", "nodes",
                                "h3_upscaler_dispatch.py")
            if os.path.isfile(path):
                spec = importlib.util.spec_from_file_location(
                    "h3_upscaler_dispatch_shared", path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _DISPATCH = module
                break
    except Exception:
        _DISPATCH = None
    return _DISPATCH


def h3_upscaler_options():
    """返回 H3 3D latent upscaler 可用的权重名列表。"""
    try:
        names = list(folder_paths.get_filename_list("latent_upscale_models"))
    except Exception:
        names = []
    module = _dispatch_module()
    if module is not None:
        try:
            kept = module.supported_model_names(names)
            if kept:
                return kept
        except Exception:
            pass
    return names or list(FALLBACK)
