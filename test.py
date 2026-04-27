#!/usr/bin/env python3
"""检查 torch / transformers / vllm / flash_attn 安装状态"""

import importlib
import sys

def check(pkg, test_fn=None, label=None):
    name = label or pkg
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "unknown")
        extra = test_fn(mod) if test_fn else ""
        print(f"  ✅ {name:<20} {ver}  {extra}")
        return True
    except Exception as e:
        print(f"  ❌ {name:<20} {e}")
        return False

def check_gpus(torch):
    n = torch.cuda.device_count()
    lines = [f"| {n} GPUs detected"]
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        mem = p.total_memory // (1024**3)
        lines.append(f"     GPU{i}: {p.name}  {mem}GB  sm_{p.major}{p.minor}")
    return "\n".join(lines)

def check_nccl(torch):
    try:
        ver = torch.cuda.nccl.version()
        return f"| NCCL {'.'.join(str(v) for v in ver)}"
    except:
        return "| NCCL version unknown"

def check_vllm(vllm):
    from vllm import LLM
    return "| LLM importable ✅"

def check_flash_attn(m):
    # 真正测试 CUDA 扩展是否加载成功
    try:
        import flash_attn_2_cuda
        return "| CUDA ext ✅"
    except ImportError:
        try:
            # flash-attn 3.x 用不同的扩展名
            import flash_attn_3_cuda
            return "| CUDA ext (fa3) ✅"
        except ImportError:
            return "| ❌ CUDA ext missing (flash_attn_2_cuda not found)"

def check_flash_attn_functional(m):
    # 实际跑一个小的 forward pass
    try:
        import torch
        if not torch.cuda.is_available():
            return "| skip (no GPU)"
        from flash_attn import flash_attn_func
        q = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16, device="cuda")
        out = flash_attn_func(q, k, v)
        return f"| forward pass ✅ out={tuple(out.shape)}"
    except Exception as e:
        return f"| forward pass ❌ {e}"

print("=" * 65)
print(f"  Python {sys.version.split()[0]}  |  {sys.executable}")
print("=" * 65)

results = []
results.append(check("torch",        check_gpus))
results.append(check("torch",        check_nccl,              label="torch (nccl)"))
results.append(check("transformers"))
results.append(check("vllm",         check_vllm))
results.append(check("accelerate"))
results.append(check("flash_attn",   check_flash_attn,        label="flash_attn (ext)"))
results.append(check("flash_attn",   check_flash_attn_functional, label="flash_attn (fwd)"))
results.append(check("peft"))
results.append(check("bitsandbytes"))

print("=" * 65)
core = results[:4]
fa   = results[5:7]
print(f"  核心包  {'全部通过 🎉' if all(core) else f'{sum(core)}/4 通过'}")
print(f"  flash_attn {'全部通过 🎉' if all(fa) else '❌ CUDA 扩展未正确安装'}")
print("=" * 65)
