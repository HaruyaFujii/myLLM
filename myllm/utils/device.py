"""実行デバイスの判定とハードウェア情報。

PyTorch 側は MPS(Metal)が使えれば MPS、なければ CPU。
MLX 側は既定デバイスが GPU になっていることを確認するだけでよい
(ユニファイドメモリなので CPU/GPU 間のデータ転送はない)。
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class HardwareInfo:
    """ベンチマーク結果に添えるハードウェア情報。"""

    chip: str
    total_memory_gb: float
    cpu_count: int
    platform: str


def hardware_info() -> HardwareInfo:
    """チップ名・搭載メモリ・CPU 数を取得する(macOS 前提、他 OS でも落ちない)。"""
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            chip = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        total = 0
    return HardwareInfo(
        chip=chip,
        total_memory_gb=round(total / 1024**3, 1),
        cpu_count=os.cpu_count() or 0,
        platform=f"{platform.system()} {platform.release()} {platform.machine()}",
    )


def mps_available() -> bool:
    """PyTorch から Metal(MPS)が使えるか。"""
    try:
        import torch
    except ImportError:
        return False
    return torch.backends.mps.is_available()


def torch_device() -> torch.device:
    """PyTorch の実行デバイス。MPS が使えれば MPS、なければ CPU。"""
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def mlx_gpu_available() -> bool:
    """MLX の既定デバイスが GPU か。"""
    try:
        import mlx.core as mx
    except ImportError:
        return False
    return mx.default_device() == mx.Device(mx.gpu)
