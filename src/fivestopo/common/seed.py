"""
随机种子统一设置
"""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    设置所有随机源的种子，保证可复现性

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 以下设置会牺牲一些性能，但保证完全可复现
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False