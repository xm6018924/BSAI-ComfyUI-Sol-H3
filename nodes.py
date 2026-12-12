# -*- coding: utf-8 -*-
"""
BSAI ComfyUI Sol-H3 — 统一高速MiniMax H3推理插件
内置 FastH3 4步蒸馏参数 + Sol-Attn 稀疏注意力

v2.9 (2026-10-08) 变更:
- 【Spark-H3 契约】B站《MiniMax-H3又能狂飙了！Spark-H3稀疏注意力...》/ NVIDIA
  Sol-Attn Spark 发布: Loader 新增 spark_mode(off/rep_block/rabbit/full) +
  spark_keep_percent + spark_token_aug。
  rep_block = SparkRepBlock(内核 topk_ratio, SLA 风格 top-k 分组路由, 把精确
  计算预算花在注意力偏好相似的块上; 10% 密度契约=官方 2.33× 注意力/1.73× 整
  it 提速基准); rabbit = SparkRabbit(内核 token_aug, 尾部 token 质心加权精确
  修正, 消除 pooled-summary 平均化偏差)。二者都是 comfy_kitchen 0.2.37 生产级
  CUDA 内核(sm_80+, RTX 50 系 sm_120)已具备的能力, 本插件此前未暴露。
  默认 off = v2.8 行为, 旧工作流零改动。

v2.9.1 (2026-10-08) 变更:
- 【默认 min_tokens 12288→1024】实测驱动(见 README v2.9.1): H3 视频主注意力
  序列仅 ~6k~12k tokens(1344×768×24≈6167 / ×48≈12285), 旧门槛 12288 导致
  内核全部 Dense 回退(verbose 实证 `dense (1,6167,56,128): seq 6167 < 12288`),
  Spark 与 tau 稀疏均不生效。1024 让 tau 稀疏真实生效(比 Dense 快 2.4~3.8×)。
  Spark-H3 实测结论: 本机 H3 视频序列下 Spark full 相对 tau 稀疏无加速优势,
  保留为可选能力(spark_mode 默认 off 不变)。

v2.4 (2026-09-09) 变更:
- 【双采 Self-Lift 支持】Loader 的 FastH3 LoRA 改为可配置:
  新增 lora_name / lora_strength 参数(默认保持 FastH3-4step-LoRA.safetensors / 1.0),
  双采工作流可将一采设为 8 步 LoRA(权重约0.75), 二采用内置 LoraLoaderModelOnly
  叠加 4 步 LoRA(权重约0.7)。旧工作流加载不受影响(新参数在末尾, 自动补默认值)。
- 【双采 Self-Lift 支持】新增 BSAI_SolH3_LatentUpscaleAlign 节点:
  latent 直接放大(不经过 VAE 编解码, 无画质损失) + 像素32倍数对齐
  (H3 官方分辨率步进, 避免官方节点不取整导致的边缘色条) + 可选 CONST 重加噪
  (音视频 latent 分离, 视频重噪到 sigmas[0], 音频默认锁定), 输出可直接接
  SamplerCustomAdvanced + DisableNoise 完成二采精修。

v2.3 (2026-09-09) 变更:
- 【音频解码修复】修复 Loader 覆盖模型默认 audio_shift 的 bug:
  ms.set_parameters(shift=shift) 会把采样调度里 H3 官方默认 audio_shift=3.0 覆盖为 None,
  导致音频流失去独立缩放、按视频 schedule 采样 -> 音频轨迹错位/声音怪异。
  现改为 set_parameters(shift=shift, audio_shift=audio_shift), 并新增可调 audio_shift 参数。
- 【音频解码修复】新增 AudioVAE 全量加载补丁(对应 ComfyUI 官方 PR #15371):
  ComfyUI 核心 MiniMaxH3AudioVAE 分支未设 disable_offload=True, 577MB 的音频 VAE 走了
  DynamicVRAM 权重量流路径(日志 "prepared for dynamic VRAM loading. 576MB Staged"),
  每帧解码反复 offload/reload 权重 -> 5秒音频解码约需153秒, 且流式数值不稳定导致音频怪异。
  插件在加载时对 comfy.sd.VAE.__init__ 打内存补丁: 检测到 H3 AudioVAE 即置
  disable_offload=True(全量加载, 0.45s 解码, 577MB 常驻显存)。不改核心文件, 装插件即生效。

v2.2 (2026-09-09) 变更:
- Loader 模块加载改为「内置副本优先」, 根治其他电脑根目录旧版 sol_attn_minimax_v2.py
  旧 API (max_blocks) 污染导致的报错。

v2.1 (2026-09-09) 变更:
- Loader 并入右侧 SolAttnMiniMax 节点的全套精细参数, 删除独立节点后配置能力不丢失:
  sol_tau / start_percent / end_percent / min_tokens / morton / morton_curve /
  centroid_tail / routed_cap_percent / reuse_qkv_memory / verbose / dense_blocks / tau_profile
- Sol-Attn 安装改走 sol_attn_minimax_v2._apply_patch 完整路径:
  自动 clone model、安装 H3 Morton hooks(sink 必需)、block 索引、percent->sigma 转换,
  不再只写 optimized_attention_override(此前 sink 所需 hooks 缺失)
- 修复: sol_attn=True 时真正安装 Sol-Attn 稀疏注意力补丁(此前只打印 ON 并未安装)
- 使用新版 comfy_kitchen API (sink_blocks/sink_q/tail)
"""
import os


try:
    import folder_paths
except Exception:
    folder_paths = None

# ==== BSAI 插件协同 SDK：可选依赖（未安装 BSAI-ComfyUI-Orchestrator 时静默跳过） ====
# 说明：本块只做"装了编排插件就注册能力"的可选挂接。没装时降级为空实现：
# 不 print、不抛错、不影响节点逻辑；采样/推理仍走原路径（空租约 ok=True）。
# Notes：本顶层文件为模型加载器/Info/Latent对齐节点；GPU 去噪循环在下游 ComfyUI
# SamplerCustomAdvanced 与各子模块，本文件无独立耗时推理循环，按最小安全原则仅 register。
class _BSAIOrchNullLease:  # 未装编排插件时的空租约：ok=True 视为已获租约，永不阻塞
    ok = True
    reason = "orchestrator not installed"

    def release(self, *_a, **_k):
        return None


class _BSAIOrchNull:  # 空编排客户端：保持各调用点 BSAIOrch.allocate(...) 原样可用
    @staticmethod
    def allocate(*_a, **_k):
        return _BSAIOrchNullLease()


_bsai_orch_present = False
try:
    import sys as _bsai_sys, os as _bsai_os
    _BSAI_ORCH_DIR = _bsai_os.path.join(
        _bsai_os.path.dirname(_bsai_os.path.abspath(__file__)),
        "..", "BSAI-ComfyUI-Orchestrator")
    _bsai_orch_present = _bsai_os.path.isfile(
        _bsai_os.path.join(_BSAI_ORCH_DIR, "bsai_orch_client.py"))
    if _bsai_orch_present:
        if _BSAI_ORCH_DIR not in _bsai_sys.path:
            _bsai_sys.path.insert(0, _BSAI_ORCH_DIR)
        from bsai_orch_client import BSAIOrch  # noqa: E402
        BSAIOrch.register(
            name="BSAI-Sol-H3",
            kind="sampling",
            hardware=["cuda"],
        )
    else:
        BSAIOrch = _BSAIOrchNull
except ImportError as _bsai_e:  # 装了但自身依赖缺失：降级，仅装了的机器才提示
    BSAIOrch = _BSAIOrchNull
    if _bsai_orch_present:
        print(f"[BSAI SDK] BSAI-Sol-H3 依赖缺失(降级运行): {_bsai_e}")
except Exception as _bsai_e:  # 注册本身异常：提示但不影响插件
    BSAIOrch = _BSAIOrchNull
    print(f"[BSAI SDK] BSAI-Sol-H3 注册失败(忽略): {_bsai_e}")
# ==== BSAI SDK 块结束 ====

# 可选: 3D latent upscaler 模型支持(Comfyui_Minimax_h3_latent_Upscaler 插件)
_UPSCALER_MOD = None
try:
    import sys as _sys, os as _os
    _up_dir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                            "Comfyui_Minimax_h3_latent_Upscaler", "nodes")
    if _os.path.isdir(_up_dir) and _up_dir not in _sys.path:
        _sys.path.insert(0, _up_dir)
    import minimax_h3_latent_upscaler_3d as _UPSCALER_MOD
    # 把 h3_latent_upscalers 目录也注册为 latent_upscale_models 的搜索路径
    try:
        import folder_paths as _fp
        _extra_dir = _os.path.join(_fp.models_dir, "h3_latent_upscalers")
        if _os.path.isdir(_extra_dir):
            _fp.add_model_folder_path("latent_upscale_models", _extra_dir)
    except Exception:
        pass
except Exception:
    _UPSCALER_MOD = None


def _get_diffusion_models():
    try:
        if folder_paths:
            return folder_paths.get_filename_list("diffusion_models")
    except Exception:
        pass
    return ["model.safetensors"]


def _get_upscaler_models():
    """获取可用的3D upscaler模型列表; 不可用时返回仅bilinear选项。"""
    opts = ["(bilinear, no model)"]
    if _UPSCALER_MOD is not None:
        try:
            # 只列真正能加载的权重: models/latent_upscale_models/ 里同时放着
            # pure-3D卷积、clean因子化注意力、LTX-2.5 upsampler 三种互不兼容
            # 的架构, 选错会在 load_state_dict 里炸掉并静默退化成 bilinear。
            try:
                names = _UPSCALER_MOD.scan_models(supported_only=True)
            except TypeError:
                names = _UPSCALER_MOD.scan_models()
            names = [n for n in names if not n.startswith("(")]
            opts.extend(sorted(names))
        except Exception:
            pass
    return opts


def _resolve_upscaler_model(name):
    """校验 3D upscaler 权重与加载器架构是否匹配, 不匹配时自动换成可用权重。

    选错的权重会在 load_state_dict 里抛错, 被吞掉后静默退化成 bilinear 插值
    (画质明显变软却看不出原因)。这里提前发现并纠正。
    """
    if not name or str(name).startswith("("):
        return name, ""
    if _UPSCALER_MOD is None:
        return name, ""
    try:
        if bool(_UPSCALER_MOD.is_supported_model(name)):
            return name, ""
    except Exception:
        return name, ""
    opts = [n for n in _get_upscaler_models() if not str(n).startswith("(")]
    fallback = ""
    for pref in ("minimax_h3_latent_upscaler_3d", "latent_upscaler_3d", "upscaler_3d"):
        for n in opts:
            if pref in str(n).lower():
                fallback = n
                break
        if fallback:
            break
    if not fallback and opts:
        fallback = opts[0]
    if not fallback:
        return "(bilinear, no model)", (
            f"3D upscaler 权重 '{name}' 与加载器架构不匹配, 且没有可用权重, 已退回 bilinear")
    try:
        desc = _UPSCALER_MOD.describe_model(name)
    except Exception:
        desc = "未知架构"
    return fallback, (
        f"3D upscaler 权重 '{name}' 与加载器架构不匹配({desc}), 已自动改用 '{fallback}'")


def _get_loras():
    try:
        if folder_paths:
            return folder_paths.get_filename_list("loras")
    except Exception:
        pass
    return []


def _load_sol_attn_module():
    """加载 Sol-Attn 补丁模块:
    始终使用本插件内置副本(BSAI-ComfyUI-Sol-H3/sol_attn_minimax_v2.py),
    不依赖 custom_nodes 根目录的顶层 sol_attn_minimax_v2.py —— 避免旧版
    顶层文件(旧 API max_blocks)污染新插件, 保证其他电脑安装后开箱即用。
    """
    import importlib.util
    _f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sol_attn_minimax_v2.py")
    _spec = importlib.util.spec_from_file_location("bsai_solh3_solattn", _f)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod


# ============================================================================
# FastVideo FastH3 LoRA → ComfyUI MiniMax-H3 key 转换加载
# ----------------------------------------------------------------------------
# 背景: 官方 FastH3-4step-LoRA.safetensors 是 FastVideo 训练格式
#   (transformer_blocks.N.attn.to_q/to_k/to_v + ff.net.0.proj/ff.net.2 +
#    .diff/.diff_b delta 权重), 而 ComfyUI 0.35 的 MiniMax-H3 模型实现是
#   融合结构 (blocks.N.attn.qkv_proj + mlp.fc1/fc2), 两者 key 完全不对应,
#   直接 add_patches 必然 0 匹配 (ComfyUI 官方 lora.py 无 minimax key 转换)。
# 本转换器把 FastVideo 格式逐类映射到 ComfyUI 结构, 并通过 ComfyUI 官方
#   量化感知 patch 路径 (cast_bias_weight 内 dequantize → calculate_weight)
#   在 int8/convrot 量化模型上也能真正生效。
# ============================================================================

def _load_torch_file_safe(path):
    """load_torch_file 的兼容封装: 部分 FastVideo 导出的 LoRA 文件 header 声明的
    数据长度与实际文件大小不一致, 新版 safetensors 严格校验会报
    'incomplete metadata, file not fully covered', 此时回退手动解析(不校验覆盖)。"""
    try:
        import comfy.utils
        return comfy.utils.load_torch_file(path, safe_load=True)
    except Exception:
        pass
    import struct, json
    import torch
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
        sd = {}
        _dtmap = {'F32': torch.float32, 'F16': torch.float16, 'BF16': torch.bfloat16,
                  'I8': torch.int8, 'I32': torch.int32, 'I64': torch.int64}
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            begin, end = v['data_offsets']
            f.seek(8 + n + begin)
            raw = f.read(end - begin)
            dt = _dtmap.get(v.get('dtype'), torch.float32)
            sd[k] = torch.frombuffer(raw, dtype=dt).reshape(v['shape'])
    return sd


def _fv_key_to_comfy(key):
    """FastVideo 模块 key → ComfyUI MiniMax-H3 模块 key (不含 .weight/.bias)。

    注意替换顺序: 先处理含 'audio_proj' 的长名, 再处理 'proj_in/proj_out',
    避免子串误替换。
    """
    k = key
    k = k.replace('transformer_blocks.', 'blocks.')
    k = k.replace('token_refiner.refiner_blocks.', 'token_refiner.blocks.')
    k = k.replace('.attn.to_out.0', '.attn.out_proj')
    k = k.replace('.ff.net.0.proj', '.mlp.fc1')
    k = k.replace('.ff.net.2', '.mlp.fc2')
    # 外围 delta 模块映射 (长名优先)
    k = k.replace('audio_proj_in', 'audio_patch_proj')
    k = k.replace('audio_proj_out', 'final_layer.audio_out')
    k = k.replace('proj_in', 'video_patch_proj')
    k = k.replace('proj_out', 'final_layer.video_out')
    k = k.replace('context_embedder', 'condition_proj')
    k = k.replace('time_embedder.linear_1', 'time_embedder.proj_in')
    k = k.replace('time_embedder.linear_2', 'time_embedder.proj_out')
    k = k.replace('norm_out.norm', 'final_layer.norm')
    k = k.replace('norm_out.linear', 'final_layer.adaln_proj.linear')
    return k


def _fastvideo_lora_to_comfy_patches(sd, rank=64):
    """把 LoRA state dict 转换为 ComfyUI patch dict。

    自动兼容两种 LoRA 格式:
      - FastVideo 原生 (旧): key 无前缀, 含 transformer_blocks./to_q/to_k/to_v 等
      - ComfyUI 格式 (新): key 自带 diffusion_model. 前缀, 已含 blocks./qkv_proj 等

    输出的 target key 统一**不带** diffusion_model. 前缀 —— 与模型
    state_dict() 返回的 key 格式一致 (int8/bf16 hybrid 模型无前缀)。

    返回 (lora_patches, delta_patches, stats):
      lora_patches:  {模型key: (lora_A, lora_B, alpha)}  —— 标准 LoRA 补丁
      delta_patches: {模型key: ('diff', (diff,))}        —— delta 直写补丁
      stats: {'pairs': n, 'delta': n, 'skipped': [...]}
    """
    import torch
    from comfy.weight_adapter.lora import LoRAAdapter

    # ---- 0) 格式检测 & 前缀统一 ----
    # ComfyUI 格式 LoRA (文件名通常带 _comfyui) 的 key 已经是 blocks.xxx
    # 格式, 只差一个 diffusion_model. 前缀 (模型 state_dict 通常不带)。
    # 剥掉前缀后直接 1:1 映射, 跳过 FastVideo→ComfyUI 结构转换 (to_q/to_k/to_v→qkv_proj
    # 融合、ff.net→mlp.fc 重命名等均不需要 —— key 已经是目标格式)。
    cleaned_sd = {}
    has_comfy_prefix = False
    for k, v in sd.items():
        if k == '__metadata__':
            cleaned_sd[k] = v
            continue
        if k.startswith('diffusion_model.'):
            has_comfy_prefix = True
            k = k[len('diffusion_model.'):]
        # v2.9.2: 兼容 diffusers 裸键 lora_A/lora_B(无 .weight 后缀)。slmonker 的
        # TaoMate-HD-preview 系列就是这么存的, 旧代码只认 .lora_A.weight → 配对 0,
        # 报 "0个key匹配模型" 且 LoRA 静默不生效。键名已是 ComfyUI 结构(blocks.*)的,
        # 一并按 ComfyUI 格式走 1:1 映射, 不再进 FastVideo 转换分支。
        if k.endswith('.lora_A') or k.endswith('.lora_B'):
            k = k + '.weight'
            if k.startswith('blocks.'):
                has_comfy_prefix = True
        cleaned_sd[k] = v

    lora_patches = {}
    delta_patches = {}
    stats = {'pairs': 0, 'delta': 0, 'skipped': []}

    if has_comfy_prefix:
        # ---- 0a) ComfyUI 格式: 直接 1:1 映射 ----
        for k, v in cleaned_sd.items():
            if k.endswith('.lora_A.weight'):
                base = k[:-len('.lora_A.weight')]
                bk = base + '.lora_B.weight'
                if bk in cleaned_sd:
                    lora_patches[base + '.weight'] = LoRAAdapter(
                        None, (cleaned_sd[bk], v, float(rank), None, None, None))
                    stats['pairs'] += 1
            elif k.endswith('.diff_b'):
                base = k[:-len('.diff_b')]
                delta_patches[base + '.bias'] = ('diff', (v,))
                stats['delta'] += 1
            elif k.endswith('.diff'):
                base = k[:-len('.diff')]
                delta_patches[base + '.weight'] = ('diff', (v,))
                stats['delta'] += 1
        return lora_patches, delta_patches, stats

    # ---- 1) 收集标准 lora_A/lora_B 对 ----
    ab = {}
    for k, v in cleaned_sd.items():
        if k.endswith('.lora_A.weight'):
            base = k[:-len('.lora_A.weight')]
            bk = base + '.lora_B.weight'
            if bk in cleaned_sd:
                ab[base] = (v, cleaned_sd[bk])

    # ---- 2) qkv 融合: to_q/to_k/to_v 三元组 → qkv_proj 块对角 ----
    trio_groups = {}
    for base in list(ab.keys()):
        for role in ('.attn.to_q', '.attn.to_k', '.attn.to_v'):
            if base.endswith(role):
                attn_prefix = base[:base.rfind('.')]
                trio_groups.setdefault(attn_prefix, {})[role.rsplit('.', 1)[-1]] = ab.pop(base)
                break
    for attn_prefix, trio in trio_groups.items():
        if all(r in trio for r in ('to_q', 'to_k', 'to_v')):
            A_q, B_q = trio['to_q']; A_k, B_k = trio['to_k']; A_v, B_v = trio['to_v']
            r = A_q.shape[0]
            hidden = A_q.shape[1]
            inner = B_q.shape[0]
            # 块对角 A: [3r, hidden]; 块对角 B: [3*inner, 3r]
            A = torch.zeros((3 * r, hidden), dtype=A_q.dtype, device=A_q.device)
            A[:r] = A_q; A[r:2*r] = A_k; A[2*r:] = A_v
            B = torch.zeros((3 * inner, 3 * r), dtype=B_q.dtype, device=B_q.device)
            B[:inner, :r] = B_q; B[inner:2*inner, r:2*r] = B_k; B[2*inner:, 2*r:] = B_v
            target = _fv_key_to_comfy(attn_prefix) + '.qkv_proj.weight'
            lora_patches[target] = LoRAAdapter(None, (B, A, float(rank), None, None, None))
            stats['pairs'] += 1
        else:
            for role, val in trio.items():
                ab[attn_prefix + '.attn.' + role] = val

    # ---- 3) 1:1 标准 LoRA (FastVideo 原生格式, 输出 key 不带 diffusion_model. 前缀) ----
    for base, (A, B) in ab.items():
        target = _fv_key_to_comfy(base) + '.weight'
        lora_patches[target] = LoRAAdapter(None, (B, A, float(rank), None, None, None))
        stats['pairs'] += 1

    # ---- 4) delta (.diff/.diff_b) ----
    for k, v in cleaned_sd.items():
        if k.endswith('.diff_b'):
            base = k[:-len('.diff_b')]
            target = _fv_key_to_comfy(base) + '.bias'
            delta_patches[target] = ('diff', (v,))
            stats['delta'] += 1
        elif k.endswith('.diff'):
            base = k[:-len('.diff')]
            target = _fv_key_to_comfy(base) + '.weight'
            delta_patches[target] = ('diff', (v,))
            stats['delta'] += 1

    return lora_patches, delta_patches, stats


class BSAI_SolH3_Loader:
    """BSAI Sol-H3 一键加载器: 加载H3模型 + FastH3 LoRA + Sol-Attn(全套精细参数)"""

    @classmethod
    def INPUT_TYPES(cls):
        _loras = _get_loras()
        return {
            "required": {
                "model_name": (_get_diffusion_models(),),
                "precision": (["int8", "default", "fp8_e4m3fn"],
                              {"default": "int8"}),
                "sol_attn": ("BOOLEAN", {"default": True}),
                "tau_start": ("FLOAT", {"default": 0.5, "min": 0.3, "max": 3.0, "step": 0.1}),
                "tau_end": ("FLOAT", {"default": 1.0, "min": 0.3, "max": 2.0, "step": 0.1}),
                "sink_conditioning": (["exact_kv", "exact_kv_and_rows", "off"],
                                      {"default": "exact_kv"}),
                "int8_qk": ("BOOLEAN", {"default": True}),
                "fused_modulation": ("BOOLEAN", {"default": True}),
                "chunk_ff": ("BOOLEAN", {"default": True}),
                "chunk_size": ("INT", {"default": 2, "min": 1, "max": 8}),
                "fast_h3_steps": (["4-step FastH3 Turbo", "8-step FastH3 Enhanced", "50-step Native High Quality"],
                                  {"default": "4-step FastH3 Turbo"}),
                "sampler": (["euler", "dpmpp_2m", "euler_ancestral"],
                            {"default": "euler"}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "shift": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                # ---- 以下为原独立 SolAttnMiniMax 节点的精细参数 ----
                # v2.9.1: 默认 min_tokens 从 12288 下调到 1024——H3 视频主注意力序列
                # 实测仅 ~6k~12k tokens（1344x768x24≈6167 / x48≈12285），12288 门槛
                # 会导致内核全部 dense 回退（Spark/tau 稀疏均不生效，实测 off/full
                # 输出逐像素一致）。1024 可让 tau 稀疏在短视频真实生效（比 dense
                # 快 2.4~3.8x，内核实测）。min 256 仍可覆盖纯文本/短序列回退。
                "min_tokens": ("INT", {"default": 1024, "min": 256, "max": 262144, "step": 256}),
                "sol_tau": ("FLOAT", {"default": 1.3, "min": 0.1, "max": 4.0, "step": 0.1}),
                "start_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05}),
                "end_percent": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05}),
                "morton": ("BOOLEAN", {"default": False}),
                "morton_curve": (["2d_frame", "hilbert", "z_order"],
                                 {"default": "2d_frame"}),
                "centroid_tail": ("BOOLEAN", {"default": True}),
                "routed_cap_percent": ("INT", {"default": 0, "min": 0, "max": 100}),
                "reuse_qkv_memory": ("BOOLEAN", {"default": False}),
                "verbose": ("BOOLEAN", {"default": False}),
                "dense_blocks": ("STRING", {"default": ""}),
                "tau_profile": ("STRING", {"default": ""}),
                # ---- 双采 Self-Lift: LoRA 可配置(一采 8步LoRA / 二采 4步LoRA) ----
                "lora_name": ((_loras if _loras else ["FastH3-4step-LoRA.safetensors"]),
                              {"default": "FastH3-4step-LoRA.safetensors"}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                # ---- v2.8: NVIDIA Sol-H3 论文 §3.4 安全轨 (追加末尾, 保旧工作流对齐) ----
                # tau 随采样进度在 1.0→1.5 区间线性递增 (早期高噪声步保守保
                # 全局构图, 后期低噪声步激进提速), 官方实测对长视频更稳。
                "sol_tau_ramp": ("BOOLEAN", {"default": True}),
                # 官方: 前两个 transformer block 全程 dense——全局结构尚在成形
                # 时引入的误差会持续到后续层。与手动 dense_blocks 自动合并。
                "dense_first_blocks": ("INT", {"default": 2, "min": 0, "max": 8}),
                # ---- v2.9: Spark-H3 契约 (B站《Spark-H3稀疏注意力》/ NVIDIA
                #      Sol-Attn Spark 发布) ----
                # rep_block = SparkRepBlock: SLA 风格 top-k 分组路由, 把精确计算
                #   预算花在注意力偏好相似的块上 (内核 topk_ratio, tau 被接管)。
                # rabbit   = SparkRabbit: 尾部 token 质心加权精确修正, 消除
                #   pooled-summary 平均化偏差 (内核 token_aug, 64 的倍数)。
                # full     = 双机制叠加; off = v2.8 行为 (tau 阈值)。
                "spark_mode": (["off", "rep_block", "rabbit", "full"],
                               {"default": "rep_block"}),
                "spark_keep_percent": ("FLOAT", {"default": 10.0, "min": 1.0,
                                                 "max": 100.0, "step": 1.0}),
                "spark_token_aug": ("INT", {"default": 128, "min": 0,
                                            "max": 256, "step": 64}),
            }
        }

    RETURN_TYPES = ("MODEL", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "steps", "cfg", "sol_info")
    FUNCTION = "load"
    CATEGORY = "BSAI/Sol-H3"
    DESCRIPTION = "BSAI Sol-H3: one-click H3 + FastH3 LoRA + Sol-Attn loader (configurable two-pass dual LoRA)"

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        # v14.152: 带 **kwargs 让 ComfyUI 跳过 combo 选项校验（execution.py 1060 行分支），
        # 使老工作流存的中文值 '4步 FastH3 极速' 等能进入 load()，由函数内映射到英文选项。
        return True

    def load(self, model_name, precision, sol_attn, tau_start, tau_end,
             sink_conditioning, int8_qk, fused_modulation, chunk_ff, chunk_size,
             fast_h3_steps, sampler, cfg, shift, audio_shift,
             min_tokens, sol_tau, start_percent, end_percent,
             morton, morton_curve, centroid_tail, routed_cap_percent,
             reuse_qkv_memory, verbose, dense_blocks, tau_profile,
             sol_tau_ramp=True, dense_first_blocks=2,
             spark_mode="rep_block", spark_keep_percent=10.0, spark_token_aug=128,
             lora_name="FastH3-4step-LoRA.safetensors", lora_strength=1.0):
        from comfy.sd import load_diffusion_model

        model_path = folder_paths.get_full_path("diffusion_models", model_name) if folder_paths else model_name
        model = load_diffusion_model(model_path)

        # v14.152: 兼容老工作流中文值映射到英文选项（combo 校验已被 VALIDATE_INPUTS 跳过）
        _steps_map = {
            "4步 FastH3 极速": "4-step FastH3 Turbo",
            "8步 FastH3 增强": "8-step FastH3 Enhanced",
            "50步 原生高质量": "50-step Native High Quality",
        }
        fast_h3_steps = _steps_map.get(str(fast_h3_steps), str(fast_h3_steps))
        # steps resolution
        if "4-step" in fast_h3_steps:
            steps = 4
        elif "8-step" in fast_h3_steps:
            steps = 8
        else:
            steps = 50

        # 设置 flow matching shift (视频=shift, 音频=audio_shift, 默认对齐官方 12.0/3.0 的独立时钟)
        # 注意: set_parameters 必须同时传 audio_shift —— 只传 shift 会把模型配置里官方默认的
        # audio_shift=3.0 覆盖为 None, 音频流失去独立缩放(按视频 schedule 采样), 导致音频怪异。
        try:
            ms = model.get_model_object("model_sampling")
            if hasattr(ms, 'set_parameters'):
                ms.set_parameters(shift=shift, audio_shift=audio_shift)
            to = model.model_options.get("transformer_options", {})
            to["minimax_h3_sigma_shift_video"] = shift
            to["minimax_h3_sigma_shift_audio"] = audio_shift
            model.model_options["transformer_options"] = to
        except Exception as e:
            print(f"[BSAI-Sol-H3] shift设置跳过: {e}", flush=True)

        # 应用 FastH3 LoRA (lora_name/lora_strength 可配, 双采时一采可改用 8 步 LoRA)
        lora_state = "OFF"
        if lora_name and lora_name.strip() and lora_name.strip().lower() != "none":
            lora_path = folder_paths.get_full_path("loras", lora_name) if folder_paths else lora_name
            if lora_path and os.path.exists(lora_path):
                try:
                    sd = _load_torch_file_safe(lora_path)

                    # v2.6: FastVideo FastH3 LoRA → ComfyUI MiniMax-H3 结构转换加载
                    # (to_q/to_k/to_v → qkv_proj 块对角, ff.net → mlp.fc,
                    #  .diff/.diff_b delta → ('diff', ...) 量化感知 patch)
                    lora_patches, delta_patches, lstats = _fastvideo_lora_to_comfy_patches(sd)

                    # 形状过滤: curve 版模型(adaln [*,8]/无 time_embedder)与全宽度
                    # LoRA 部分不兼容, 跳过形状不匹配的 patch, 避免 calculate_weight
                    # 的形状警告与失败; 其余 patch 照常生效。
                    def _shape_filter(patches, exp_shape_fn):
                        # 转换器 target key 不带 diffusion_model. 前缀, 模型 state_dict()
                        # 带该前缀 (BaseModel.diffusion_model) —— 两种都试, 命中后用模型
                        # 侧 key, 否则 add_patches 全部落空报 "0个key匹配"。
                        keep = {}
                        dropped = 0
                        model_sd = model.model_state_dict()
                        for k, v in patches.items():
                            exp = exp_shape_fn(v)
                            mkey = k
                            if mkey not in model_sd:
                                alt = (k[len('diffusion_model.'):] if k.startswith('diffusion_model.')
                                       else 'diffusion_model.' + k)
                                if alt in model_sd:
                                    mkey = alt
                            if mkey in model_sd and tuple(exp) == tuple(model_sd[mkey].shape):
                                keep[mkey] = v
                            else:
                                dropped += 1
                        return keep, dropped
                    lora_patches, lora_dropped = _shape_filter(
                        lora_patches, lambda v: (v.weights[0].shape[0], v.weights[1].shape[1]))
                    delta_patches, delta_dropped = _shape_filter(
                        delta_patches, lambda v: tuple(v[1][0].shape))

                    n_lora = 0
                    if lora_patches:
                        n_lora = len(model.add_patches(lora_patches, strength_patch=lora_strength, strength_model=1.0))
                    n_delta = 0
                    if delta_patches:
                        n_delta = len(model.add_patches(delta_patches, strength_patch=lora_strength, strength_model=1.0))

                    if n_lora or n_delta:
                        lora_state = f"{lora_name} x{lora_strength:.2f}"
                        print(f"[BSAI-Sol-H3] LoRA已加载: {lora_name} strength={lora_strength:.2f} "
                              f"(LoRA补丁:{n_lora}/{len(lora_patches)}+跳过{lora_dropped} + delta补丁:{n_delta}/{len(delta_patches)}+跳过{delta_dropped})", flush=True)
                    else:
                        print(f"[BSAI-Sol-H3] LoRA加载失败(0个key匹配模型): {lora_name} "
                              f"(LoRA:{len(lora_patches)}对 delta:{len(delta_patches)}个)", flush=True)
                except Exception as e:
                    print(f"[BSAI-Sol-H3] LoRA加载失败: {e}", flush=True)
            else:
                print(f"[BSAI-Sol-H3] LoRA不存在, 跳过: {lora_name}", flush=True)

        # 真正安装 Sol-Attn 稀疏注意力补丁 (完整路径, 含 Morton hooks / block 索引 / sigma 换算)
        sol_attn_state = "OFF"
        _spark_desc = "off"   # v2.9: Spark-H3 契约状态, info 字符串始终可读
        if sol_attn and sink_conditioning != "off":
            try:
                sam = _load_sol_attn_module()
                # v2.8: 官方 §3.4 安全轨 —— 前 N 层 block 强制 dense, 与用户
                # 手写 dense_blocks 合并(逗号拼接, parse_blocks 两种语法都吃)。
                _db = (dense_blocks or "").strip()
                if dense_first_blocks and dense_first_blocks > 0:
                    _pre = f"0-{dense_first_blocks - 1}"
                    _db = f"{_pre},{_db}" if _db else _pre
                # v2.9: Spark-H3 契约解析 (rep_block → topk_ratio, rabbit → token_aug)
                _topk = 0.0
                _aug = 0
                _spark_desc = "off"
                if spark_mode == "rep_block":
                    _topk = max(0.01, min(1.0, spark_keep_percent / 100.0))
                    _spark_desc = f"RepBlock topk={_topk:.0%}"
                elif spark_mode == "rabbit":
                    _aug = max(0, min(256, spark_token_aug // 64 * 64))
                    _spark_desc = f"Rabbit aug={_aug}"
                elif spark_mode == "full":
                    _topk = max(0.01, min(1.0, spark_keep_percent / 100.0))
                    _aug = max(0, min(256, spark_token_aug // 64 * 64))
                    _spark_desc = f"RepBlock topk={_topk:.0%} + Rabbit aug={_aug}"
                out = sam._apply_patch(
                    model,
                    tau=sol_tau,
                    start_percent=start_percent,
                    end_percent=end_percent,
                    min_tokens=min_tokens,
                    sink_conditioning=sink_conditioning,
                    morton=morton,
                    morton_curve=morton_curve,
                    dense_blocks=_db,
                    verbose=verbose,
                    tau_profile=tau_profile,
                    routed_cap_percent=routed_cap_percent,
                    centroid_tail=centroid_tail,
                    reuse_qkv_memory=reuse_qkv_memory,
                    tau_ramp=(min(1.0, sol_tau), max(1.5, sol_tau)) if sol_tau_ramp else None,
                    topk_ratio=_topk,
                    token_aug=_aug)
                # _apply_patch 返回 clone 后的模型
                if hasattr(out, "result") and out.result:
                    model = out.result[0]
                elif hasattr(out, "args") and out.args:
                    model = out.args[0]
                sol_attn_state = "ON"
                print(f"[BSAI-Sol-H3] Sol-Attn已安装: tau={sol_tau:.1f} "
                      f"({start_percent:.0%}->{end_percent:.0%}) min_tokens={min_tokens} "
                      f"sink={sink_conditioning} morton={morton} (新API: sink_blocks/tail) "
                      f"ramp={'%.1f→%.1f' % (min(1.0, sol_tau), max(1.5, sol_tau)) if sol_tau_ramp else 'off'} "
                      f"dense_first={dense_first_blocks} "
                      f"Spark-H3={_spark_desc}", flush=True)
            except Exception as e:
                print(f"[BSAI-Sol-H3] Sol-Attn安装失败(回退Dense): {e}", flush=True)
        elif sol_attn:
            print(f"[BSAI-Sol-H3] sink_conditioning=off, Sol-Attn跳过", flush=True)

        info = (f"Sol-H3: {model_name} | mode={fast_h3_steps} | steps={steps} | cfg={cfg:.1f} | "
                f"shift={shift:.1f}/audio={audio_shift:.1f} | LoRA={lora_state} | "
                f"Sol-Attn={sol_attn_state} | tau={sol_tau:.1f} | min_tokens={min_tokens} | "
                f"Spark={_spark_desc if sol_attn_state == 'ON' else 'off'} | "
                f"FusedMod={'ON' if fused_modulation else 'OFF'} | ChunkFF={chunk_size}")
        print(f"[BSAI-Sol-H3] {info}", flush=True)

        return (model, steps, cfg, info)


class BSAI_SolH3_Info:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sol_info": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "show"
    CATEGORY = "BSAI/Sol-H3"
    OUTPUT_NODE = True

    def show(self, sol_info):
        return {"ui": {"text": [sol_info]}}


# ---------------------------------------------------------------------------
# 双采 Self-Lift: Latent 放大 + 像素32倍数对齐 + 可选 CONST 重加噪
# ---------------------------------------------------------------------------
def _snap_to_multiple(value: int, multiple: int) -> int:
    """向上取整到 multiple 的倍数(至少为 multiple, 保证合法最小尺寸)。"""
    multiple = max(1, int(multiple))
    return max(multiple, ((int(value) + multiple - 1) // multiple) * multiple)


def _is_nested(samples) -> bool:
    try:
        import comfy.nested_tensor as _nt
        return isinstance(samples, _nt.NestedTensor)
    except Exception:
        return bool(getattr(samples, "is_nested", False))


def _extract_members(samples):
    """NestedTensor -> (members列表, was_nested); 普通Tensor -> ([tensor], False)。"""
    if _is_nested(samples):
        members = list(samples.unbind())
        return members, True
    if hasattr(samples, "unbind") and hasattr(samples, "tensors"):
        members = list(samples.unbind())
        if members and all(isinstance(m, type(samples[0])) for m in members):
            return members, True
    return [samples], False


def _wrap_members(members, was_nested):
    if was_nested:
        import comfy.nested_tensor as _nt
        return _nt.NestedTensor(members)
    return members[0]


def _upscale_video_latent(video, scale, align_to_px, method, upscaler_model=""):
    """视频 latent [B,C,T,H,W] 空间放大 + 像素32倍数对齐(不经过 VAE, 无编解码损失)。

    H3 官方支持的分辨率步进为 32px(1344x768 等), latent 是像素的 1/8。
    放大后先把像素目标取整到 32 的倍数, 再换算回 latent 尺寸, 避免官方 latent
    放大节点不取整导致的渲染分辨率偏移与边缘色条。

    upscaler_model: 如果选了3D upscaler模型文件名, 用神经网络语义放大;
                    否则用 bilinear 等插值方法。
    """
    import torch
    import comfy.utils

    if method == "nearest":
        method = "nearest-exact"
    if video.ndim < 4:
        raise ValueError(f"视频latent至少需要4维 [B,C,H,W], 实际 {tuple(video.shape)}")

    h_lat, w_lat = video.shape[-2], video.shape[-1]
    latent_mult = max(1, align_to_px // 8)  # 像素步进32 -> latent步进4
    new_h = _snap_to_multiple(round(h_lat * scale), latent_mult)
    new_w = _snap_to_multiple(round(w_lat * scale), latent_mult)
    if new_h == h_lat and new_w == w_lat:
        return video

    orig_dtype = video.dtype

    # 3D upscaler 模型语义放大(比插值细节更丰富)
    use_model = (upscaler_model and _UPSCALER_MOD is not None
                 and not upscaler_model.startswith("("))
    if use_model:
        # 权重与加载器架构不匹配时提前纠正, 不再静默退化成 bilinear 插值
        upscaler_model, _up_note = _resolve_upscaler_model(upscaler_model)
        if _up_note:
            print(f"[BSAI-Sol-H3] {_up_note}")
        use_model = bool(upscaler_model) and not str(upscaler_model).startswith("(")
    if use_model:
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_dtype = torch.bfloat16
            s = video.to(device=dev, dtype=model_dtype, copy=True)
            if s.ndim == 4:
                s = s.unsqueeze(2)
            T = s.shape[2]
            model = _UPSCALER_MOD.load_model(upscaler_model, dev, "bf16")
            norm_mean, norm_std = _UPSCALER_MOD._make_norm_tensors(dev, model_dtype)
            with torch.inference_mode():
                s.sub_(norm_mean).div_(norm_std)
                out = model(s, scale=float(scale), target_size=(T, new_h, new_w))
                del s
                out.mul_(norm_std).add_(norm_mean)
            out = out.to(device="cpu", dtype=orig_dtype)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[BSAI-Sol-H3] 3D upscaler: in={tuple(video.shape)} -> out={tuple(out.shape)} "
                  f"model={upscaler_model}")
            return out
        except Exception as e:
            print(f"[BSAI-Sol-H3] 3D upscaler 失败({e}), fallback bilinear")

    # fp16/bf16 插值会量化新网格, 二采出现斑点; 统一 fp32 放大后转回原精度
    samples = video.float() if video.dtype in (torch.float16, torch.bfloat16) else video
    out = comfy.utils.common_upscale(samples, new_w, new_h, method, "disabled")
    return out.to(dtype=orig_dtype)


class BSAI_SolH3_LatentUpscaleAlign:
    """双采 Self-Lift 核心节点: latent 直接放大(不经过VAE) + 像素32倍数对齐 + CONST 重加噪。

    - 放大: 视频 latent 空间插值放大(无 VAE 编解码画质损失), 音频 latent 保持不变;
    - 对齐: 目标分辨率取整到 32px 倍数(H3 官方步进), 避免官方节点取整导致的边缘色条;
    - 重加噪: 可选把放大后的视频 latent 重噪到 sigmas[0](CONST re-noise), 音频默认锁定
      (audio_denoise<0.5 时音频零噪声+noise_mask=0), 输出可直接接
      SamplerCustomAdvanced + DisableNoise 完成二采精修(非 ancestral 采样器)。
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.1,
                                    "tooltip": "latent upscale ratio; 1.5-2.0 recommended for two-pass (target resolution = first pass x ratio)"}),
                "align_to": ("INT", {"default": 32, "min": 8, "max": 256, "step": 8,
                                     "tooltip": "pixel resolution alignment step (H3 official: 32px); avoids edge color bands"}),
                "method": (["nearest-exact", "area", "bilinear", "bicubic", "bislerp"],
                           {"default": "bilinear"}),
                "upscaler_model": (_get_upscaler_models(),
                                   {"default": "(bilinear, no model)",
                                    "tooltip": "choose a 3D upscaler model for neural semantic upscale (richer detail than bilinear); pick bilinear for plain interpolation"}),
                "add_noise": ("BOOLEAN", {"default": True,
                                          "tooltip": "True = CONST re-noise to sigmas[0] for second pass; False = upscale-align only"}),
                "audio_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                            "tooltip": "0 = lock first-pass audio for second pass (default); >=0.5 = re-noise and redraw audio together"}),
            },
            "optional": {
                "model": ("MODEL",),
                "noise": ("NOISE",),
                "sigmas": ("SIGMAS",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "upscale_align"
    CATEGORY = "BSAI/Sol-H3"
    DESCRIPTION = "Two-pass Self-Lift: latent upscale (no VAE) + pixel 32-align + CONST re-noise; output feeds SamplerCustomAdvanced + DisableNoise for second pass"

    def upscale_align(self, samples, scale, align_to, method, upscaler_model,
                      add_noise, audio_denoise,
                      model=None, noise=None, sigmas=None):
        out = dict(samples) if isinstance(samples, dict) else {"samples": samples}
        latent_image = out["samples"]

        # 1) 解包 NestedTensor (H3: [0]=video [B,24,T,H,W], [1]=audio [B,32,2,Ta], ...)
        members, was_nested = _extract_members(latent_image)
        if not members:
            raise ValueError("latent is empty")
        video = members[0]
        if video.ndim not in (4, 5):
            raise ValueError(f"视频latent维度异常: {tuple(video.shape)}")
        up_video = _upscale_video_latent(video, float(scale), int(align_to), method, upscaler_model)
        up_members = [up_video] + list(members[1:])
        out["samples"] = _wrap_members(up_members, was_nested)

        # 2) CONST 重加噪 (放大后视频重噪到 sigmas[0], 音频默认锁定)
        if add_noise and model is not None and noise is not None and sigmas is not None:
            out = self._add_noise(model, noise, sigmas, out, float(audio_denoise))
        elif add_noise:
            # 以前这里静默跳过：latent 保持干净，却被接在以非零 sigma 起步的
            # SamplerCustomAdvanced(+DisableNoise) 上，采样器会把干净图当噪点图去噪 →
            # 二采出片糊成一片，而且不报任何错（白跑一整天）。这里至少把它喊出来。
            missing = [name for name, val in (("model", model), ("noise", noise), ("sigmas", sigmas)) if val is None]
            print(
                "[BSAI-Sol-H3] add_noise=True 但缺 {}：已跳过重加噪。"
                "此时二采 latent 是干净的，却接在以非零 sigma 起步的采样器上，"
                "采样器会按'已加噪'去解释它，出片必然糊/崩。"
                "请接上 model/noise/sigmas，或把 add_noise 改成 False。".format(
                    ", ".join(missing)),
                flush=True,
            )

        return (out,)

    def _add_noise(self, model, noise, sigmas, latent, audio_denoise):
        """NestedTensor 感知的 CONST AddNoise(对齐官方 AddNoise 语义):
        process_latent_in/out 作用于整体 NestedTensor(音频走独立 audio_scale),
        在 sigmas[0] 处混合, 再 inverse_noise_scaling, 使 SamplerCustomAdvanced+DisableNoise
        以 σ·ε+(1-σ)·x 而非 (1-σ)²·x 重构。音频锁定: 音频成员噪声置零 + noise_mask 音频=0。
        """
        import torch
        if len(sigmas) == 0 or "samples" not in latent:
            return latent

        out = dict(latent)
        latent_image = latent["samples"]
        members, was_nested = _extract_members(latent_image)

        # 生成噪声
        noisy = noise.generate_noise(latent)
        n_members, n_was_nested = _extract_members(noisy)
        if len(n_members) != len(members):
            raise ValueError(f"噪声成员数 {len(n_members)} 与 latent 成员数 {len(members)} 不一致")

        lock_audio = len(members) >= 2 and float(audio_denoise) < 0.5
        if lock_audio:
            # 音频成员噪声置零(保持一采音频)
            n_members = [torch.zeros_like(t) if i == 1 else t for i, t in enumerate(n_members)]

        # noise_mask: 音频=0(保持), 视频=1(重噪); H3 joint DiT 仍需 mask 显式锁定
        if lock_audio and was_nested:
            mask_members = []
            for i, m in enumerate(members):
                if i == 0:
                    mask_members.append(torch.ones(
                        (m.shape[0], 1, m.shape[2], m.shape[3], m.shape[4]),
                        device=m.device, dtype=torch.float32))
                elif i == 1:
                    mask_members.append(torch.zeros(
                        (m.shape[0], 1, m.shape[2], m.shape[3]),
                        device=m.device, dtype=torch.float32))
                else:
                    mask_members.append(torch.ones_like(m[:1, :1]))
            out["noise_mask"] = _wrap_members(mask_members, was_nested=True)

        model_sampling = model.get_model_object("model_sampling")
        process_latent_out = model.get_model_object("process_latent_out")
        process_latent_in = model.get_model_object("process_latent_in")
        sigma_start = sigmas[0]

        latent_image = process_latent_in(latent_image)
        lat_members, _ = _extract_members(latent_image)
        mixed = []
        for lat, noi in zip(lat_members, n_members):
            m = model_sampling.noise_scaling(sigma_start, noi, lat)
            if hasattr(model_sampling, "inverse_noise_scaling"):
                m = model_sampling.inverse_noise_scaling(sigma_start, m)
            mixed.append(m)
        mixed_nt = _wrap_members(mixed, was_nested=was_nested or n_was_nested)
        mixed_nt = process_latent_out(mixed_nt)
        m_members, _ = _extract_members(mixed_nt)
        out["samples"] = _wrap_members(
            [torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0) for t in m_members],
            was_nested=was_nested)
        # debug: print final member shapes
        _final, _ = _extract_members(out["samples"])
        print(f"[BSAI-Sol-H3] output members: {[tuple(m.shape) for m in _final]}")
        if "noise_mask" in out:
            _nm, _ = _extract_members(out["noise_mask"])
            print(f"[BSAI-Sol-H3] noise_mask members: {[tuple(m.shape) for m in _nm]}")
        return out


NODE_CLASS_MAPPINGS = {
    "BSAI_SolH3_Loader": BSAI_SolH3_Loader,
    "BSAI_SolH3_Info": BSAI_SolH3_Info,
    "BSAI_SolH3_LatentUpscaleAlign": BSAI_SolH3_LatentUpscaleAlign,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_SolH3_Loader": "BSAI Sol-H3 Loader (Turbo)",
    "BSAI_SolH3_Info": "BSAI Sol-H3 Info",
    "BSAI_SolH3_LatentUpscaleAlign": "BSAI Sol-H3 Latent Upscale Align (Two-Pass)",
}


# ---------------------------------------------------------------------------
# SolEngine Stage-2 旁支 (NVIDIA H3 Super Acceleration: LTX-2.5 精修)
# 不影响上面任何现有节点; 用户可选走老路(H3双采)或新路(LTX精修)
# ---------------------------------------------------------------------------
try:
    from .solengine_stage2 import (
        NODE_CLASS_MAPPINGS_SOLENGINE,
        NODE_DISPLAY_NAME_MAPPINGS_SOLENGINE,
    )
    NODE_CLASS_MAPPINGS.update(NODE_CLASS_MAPPINGS_SOLENGINE)
    NODE_DISPLAY_NAME_MAPPINGS.update(NODE_DISPLAY_NAME_MAPPINGS_SOLENGINE)
except Exception as _e:
    print(f"[BSAI-Sol-H3] SolEngine 旁支未加载(不影响主插件): {_e}", flush=True)


def _patch_audio_vae_offload():
    """内存级补丁: 修复 ComfyUI 核心 H3 AudioVAE 的 DynamicVRAM 权重量流问题。

    官方 PR #15371 语义: MiniMax H3 音频 VAE(约577MB) 在 comfy/sd.py 的
    MiniMaxH3AudioVAE 分支未设 disable_offload=True, 继承了全局默认 False,
    导致音频 VAE 走 DynamicVRAM streaming 路径(日志: "prepared for dynamic
    VRAM loading. 576MB Staged"), 每帧解码反复 offload/reload 权重:
    - 5 秒音频解码实测约 324 秒(全量加载实测 1.6 秒, 提速 ~200x)
    - 流式数值不稳定, 解码状态异常 -> 声音怪异/失真
    本补丁不改动 ComfyUI 核心文件: 插件加载时包装 VAE.__init__(构造置位) +
    VAE.decode/encode(解码/编码兜底), 检测到 MiniMaxH3AudioVAE 即置
    disable_offload=True 并(必要时)把动态 patcher 重建为传统 ModelPatcher,
    全量加载、解码快且稳定。
    其他电脑安装本插件即自动生效, 开箱即用。
    """
    try:
        import comfy.sd as _sd
        import comfy.model_patcher as _model_patcher
        from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    except Exception:
        return
    if getattr(_patch_audio_vae_offload, "_applied", False):
        return
    _patch_audio_vae_offload._applied = True

    _orig_init = _sd.VAE.__init__
    _orig_decode = getattr(_sd.VAE, "decode", None)
    _orig_encode = getattr(_sd.VAE, "encode", None)

    def _is_h3_audio(vae):
        """双重判定: isinstance 优先, 类名兜底(防 import 别名/双模块导致 isinstance 失效)."""
        fsm = getattr(vae, "first_stage_model", None)
        if fsm is None:
            return False
        return isinstance(fsm, MiniMaxH3AudioVAE) or type(fsm).__name__ == "MiniMaxH3AudioVAE"

    def _rebuild_h3_vae_patcher(vae, label="audio"):
        """若 H3 VAE 的 patcher 仍为 ModelPatcherDynamic，重建为传统 ModelPatcher 全量加载。

        修复关键: 0.39 + --enable-dynamic-vram 时, sd.py VAE.__init__ 内按
        disable_offload(初始 False) 创建 patcher -> CoreModelPatcher 被 main.py
        重赋值为 ModelPatcherDynamic(日志 "prepared for dynamic VRAM loading. XMB
        Staged")。仅置 disable_offload=True 不会改变已创建的动态 patcher, 必须
        重建为传统 ModelPatcher, 否则每帧解码反复 offload/reload 权重(5s 音频约
        209~324s)。本函数以 patcher 实际类型为准做幂等重建。
        """
        try:
            import comfy.model_management as _mm
        except Exception:
            return False
        patcher = getattr(vae, "patcher", None)
        if patcher is None:
            return False
        if type(patcher).__name__ != "ModelPatcherDynamic":
            return False
        try:
            vae.patcher = _model_patcher.ModelPatcher(
                vae.first_stage_model,
                load_device=vae.device,
                offload_device=_mm.vae_offload_device(),
                fast_disk=getattr(patcher, "fast_disk", None),
            )
            print(f"[BSAI-Sol-H3] {label}解码修复: H3 VAE 动态 patcher 已重建为传统"
                  f"ModelPatcher(全量加载), 不再走 DynamicVRAM 权重量流", flush=True)
            return True
        except Exception:
            return False

    def _ensure_h3_audio_full(vae):
        """解码/编码前兜底: 即使 __init__ 包装被绕过, 也强制 H3 AudioVAE 全量加载。

        0.39 + --enable-dynamic-vram 时 CoreModelPatcher 被 main.py 重赋值为
        ModelPatcherDynamic, disable_offload=False 的 VAE 走动态流式解码(5s 音频约
        209~324s)。本兜底置 disable_offload=True 并把动态 patcher 重建为传统
        ModelPatcher, 与构造时 disable_offload=True 完全等价。
        注意: 不能因 disable_offload 已为 True 就提前返回——patcher 可能仍是
        动态的(构造置位发生在 patcher 创建之后), 必须以 patcher 实际类型为准。
        """
        if not _is_h3_audio(vae):
            return
        try:
            if not getattr(vae, "disable_offload", False):
                vae.disable_offload = True
            if _rebuild_h3_vae_patcher(vae, "audio"):
                print("[BSAI-Sol-H3] Audio decode fallback active: H3 AudioVAE disable_offload=True"
                      "(dynamic patcher rebuilt to traditional full-load)", flush=True)
        except Exception:
            pass

    def _wrapped_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        try:
            fsm = getattr(self, "first_stage_model", None)
            if _is_h3_audio(self):
                if not getattr(self, "disable_offload", False):
                    self.disable_offload = True
                    print("[BSAI-Sol-H3] Audio decode fix active: H3 AudioVAE switched to full load"
                          "(disable_offload=True), eliminates DynamicVRAM jitter", flush=True)
                _rebuild_h3_vae_patcher(self, "audio")
            elif isinstance(fsm, MiniMaxH3VideoVAE):
                if not getattr(self, "disable_offload", False):
                    self.disable_offload = True
                    print("[BSAI-Sol-H3] Video decode fix active: H3 VideoVAE switched to full load"
                          "(disable_offload=True), eliminates DynamicVRAM jitter, speeds up tail decode",
                          flush=True)
                _rebuild_h3_vae_patcher(self, "video")
        except Exception:
            pass

    def _wrapped_decode(self, *args, **kwargs):
        _ensure_h3_audio_full(self)
        return _orig_decode(self, *args, **kwargs)

    def _wrapped_encode(self, *args, **kwargs):
        _ensure_h3_audio_full(self)
        # 修复 int8_convrot VideoVAE ref2va 编码: quant_conv bias 为 fp32、
        # input/weight 为 fp16, PyTorch 2.13 严格 dtype 检查报
        # "Input type (Half) and bias type (float) should be the same"。
        # encode 前把 VAE 内 bias dtype 与 weight 对齐(幂等, 只转不匹配的层)。
        try:
            import torch as _torch
            fsm = getattr(self, "first_stage_model", None)
            if fsm is not None and not getattr(fsm, "_bsai_bias_aligned", False):
                for _m in fsm.modules():
                    _w = getattr(_m, "weight", None)
                    _b = getattr(_m, "bias", None)
                    if _b is not None and _w is not None and _b.dtype != _w.dtype:
                        _m.bias = _torch.nn.Parameter(_b.to(_w.dtype))
                fsm._bsai_bias_aligned = True
        except Exception:
            pass
        return _orig_encode(self, *args, **kwargs)

    _sd.VAE.__init__ = _wrapped_init
    if _orig_decode is not None:
        _sd.VAE.decode = _wrapped_decode
    if _orig_encode is not None:
        _sd.VAE.encode = _wrapped_encode
    print("[BSAI-Sol-H3] Audio/Video decode fix ready (PR #15371 semantics, incl. decode/encode fallback): "
          "H3 AudioVAE/VideoVAE will fully load; no longer streams weights via DynamicVRAM", flush=True)


_patch_audio_vae_offload()


def _patch_h3_clip_offload():
    """修复 H3 文本编码器(qwen3vl_32b 15GB) 走 CoreModelPatcher 流式导致编码 5 分钟。

    ComfyUI comfy/sd.py CLIP.__init__ 逻辑:
        te_disable_dynamic = disable_dynamic or getattr(self.cond_stage_model, "disable_offload", False)
        ModelPatcher = ModelPatcher if te_disable_dynamic else CoreModelPatcher
    cond_stage_model 是 MiniMaxH3TEModel_（SD1ClipModel 子类, 内部含 MiniMaxH3ClipModel），
    未设置 disable_offload -> 走 CoreModelPatcher 动态流式: 编码时逐层从 CPU 搬入 GPU,
    一次 prompt 编码 3~5 分钟。
    本补丁包装 MiniMaxH3TEModel.__init__ 与 MiniMaxH3ClipModel.__init__ 置
    disable_offload=True, 使 sd.py 选择 ModelPatcher 全量加载, 编码 30~60 秒。
    不改 ComfyUI 核心文件。
    """
    try:
        from comfy.text_encoders import minimax as _mm
    except Exception:
        return
    if getattr(_patch_h3_clip_offload, "_applied", False):
        return
    _patch_h3_clip_offload._applied = True

    # cond_stage_model 的真实类（sd.py 读取 disable_offload 的对象）
    _orig_te = _mm.MiniMaxH3TEModel.__init__

    def _wrapped_te(self, *args, **kwargs):
        _orig_te(self, *args, **kwargs)
        self.disable_offload = True

    _mm.MiniMaxH3TEModel.__init__ = _wrapped_te

    # 内部 clip 模型（保险，双保险确保任意读取点都能读到 True）
    _orig_cm = _mm.MiniMaxH3ClipModel.__init__

    def _wrapped_cm(self, *args, **kwargs):
        _orig_cm(self, *args, **kwargs)
        self.disable_offload = True

    _mm.MiniMaxH3ClipModel.__init__ = _wrapped_cm

    print("[BSAI-Sol-H3] Text encoder fix: MiniMaxH3TEModel/MiniMaxH3ClipModel "
          "disable_offload=True (full load; H3 encoding 5 min -> 30~60 s)", flush=True)


_patch_h3_clip_offload()
