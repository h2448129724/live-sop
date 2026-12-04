"""槽口有片模型：ONNX，优先用 GPU。

每个槽口一块图，输出两类概率：空、有片。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .wafer_slots import crop_slots

CLASS_EMPTY = 0
CLASS_PRESENT = 1

#: 仓库根下的模型。训练脚本写到这里。
MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'wafer_slot.onnx'


class SlotModelError(RuntimeError):
    """模型文件缺失，或当前环境没有 onnxruntime。"""


class SlotPredictor:
    """对一帧的 8 个槽口做一次推理，返回 ``(8, 2)`` 概率。"""

    def __init__(
        self,
        path: Path | None = None,
        slots: tuple[tuple[float, float, float, float], ...] | None = None,
    ) -> None:
        self.slots = slots
        model = Path(path) if path else MODEL_PATH
        if not model.is_file():
            raise SlotModelError(f'找不到槽口模型：{model}。先运行 scripts/train_wafer_slot.py')
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise SlotModelError('当前环境没有 onnxruntime。请用 onnx-gpu 环境运行。') from error
        providers = ['CPUExecutionProvider']
        if 'CUDAExecutionProvider' in ort.get_available_providers() and _cuda_runtime_ready():
            providers.insert(0, 'CUDAExecutionProvider')
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image: np.ndarray) -> np.ndarray:
        crops = crop_slots(image, self.slots)
        blob = _batch(crops)
        logits = self.session.run(None, {self.input_name: blob})[0]
        return _softmax(np.asarray(logits, np.float32))


def _cuda_runtime_ready() -> bool:
    """onnxruntime 的 CUDA 包还要另备 cuDNN。缺了就用 CPU，避免刷一屏报错。"""

    import ctypes
    import sys

    if sys.platform == 'win32':
        names = ('cudnn64_9.dll', 'cudnn64_8.dll')
        loader = getattr(ctypes, 'WinDLL', None)
    else:
        names = ('libcudnn.so.9', 'libcudnn.so.8', 'libcudnn.so')
        loader = ctypes.CDLL
    if loader is None:
        return False
    for name in names:
        try:
            loader(name)
            return True
        except OSError:
            continue
    return False


def _batch(crops: np.ndarray) -> np.ndarray:
    """BGR uint8 ``(8, H, W, 3)`` → RGB float ``(8, 3, H, W)``，范围 0–1。"""

    rgb = crops[..., ::-1]
    blob = np.transpose(rgb.astype(np.float32) / 255.0, (0, 3, 1, 2))
    return np.ascontiguousarray(blob)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


__all__ = ['CLASS_EMPTY', 'CLASS_PRESENT', 'MODEL_PATH', 'SlotModelError', 'SlotPredictor']
