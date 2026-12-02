"""Runtime environment pinning for executable entry scripts."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from tools.runtime.warnings_filter import ThirdPartyWarnings


@dataclass(frozen=True)
class BootstrapSettings:
    """Default GPU selection flag, CUDA allocator setting, and environment variable names."""

    default_gpu              : str = "0"
    gpu_flag                 : str = "--gpu"
    cuda_alloc_conf          : str = "expandable_segments:True"
    cuda_visible_devices_env : str = "CUDA_VISIBLE_DEVICES"
    cuda_alloc_conf_env      : str = "PYTORCH_CUDA_ALLOC_CONF"


class EnvironmentPinner:
    """Pins GPU visibility, CUDA allocator settings, and third-party warning filters."""

    @staticmethod
    def _requested_gpu() -> str | None:
        """Extract an explicit GPU index passed via --gpu on sys.argv."""
        argv = sys.argv[1:]
        gpu  = None
        for index, token in enumerate(argv):
            if token == BootstrapSettings.gpu_flag and index + 1 < len(argv):
                gpu = argv[index + 1]
            elif token.startswith(f"{BootstrapSettings.gpu_flag}="):
                gpu = token.split("=", 1)[1]
        return gpu

    @staticmethod
    def pin() -> None:
        """Silence noisy third-party warnings and pin CUDA environment variables."""
        ThirdPartyWarnings.silence()

        requested = EnvironmentPinner._requested_gpu()
        if requested is not None:
            os.environ[BootstrapSettings.cuda_visible_devices_env] = requested
        else:
            os.environ.setdefault(BootstrapSettings.cuda_visible_devices_env, BootstrapSettings.default_gpu)

        os.environ.setdefault(BootstrapSettings.cuda_alloc_conf_env, BootstrapSettings.cuda_alloc_conf)
