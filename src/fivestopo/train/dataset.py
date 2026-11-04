"""
训练数据集（任务 B4，SPEC 3.5、3.6）

PatchDataset：在 FOV 内随机取中心裁 patch，用于 patch 模式训练
WholeImageDataset：整图输入，用于分辨率对照（mode: whole），以及训练中的验证集推理

数据只通过 fivestopo.data.sample 读取：训练集用 load_raw（uint8，先做强度增广再 normalize），
验证集用 load_sample。测试集一律不读（SPEC 第 9 节）。
标注全空的图（label.any() 为 False）不参与训练和验证，启动时打印跳过的 image_id。

随机性：每个样本的随机数由 (seed, epoch, index) 决定，结果与 DataLoader 的 worker 数无关。
训练器每个 epoch 开始前调用 set_epoch(epoch)；不要用 persistent_workers=True，
否则 worker 里的 epoch 不会更新。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from fivestopo.data import sample

# 增广范围见 TASKS_B 的 B4 第 5 条；各项的概率是本文件的约定
FLIP_PROB = 0.5
ROT_PROB = 0.5
ROT_MAX_DEG = 15.0
BRIGHTNESS = 10.0
CONTRAST = (0.9, 1.1)
GAMMA = (0.8, 1.2)


class PatchDataset(Dataset):
    """
    训练集随机 patch

    Args:
        split: 只能是 "train"（验证用 WholeImageDataset）
        res: "r2048" / "r1024" / "r512"
        patch: patch 边长
        samples_per_epoch: 每个 epoch 的样本数（即 __len__）
        augment: 是否增广
        seed: 随机种子

    每个样本: {"image": float32 [1,P,P], "label": float32 [1,P,P] 0/1,
              "fov": float32 [1,P,P] 0/1, "image_id": str}
    """

    def __init__(self, split: str, res: str, patch: int = 512, samples_per_epoch: int = 2000,
                 augment: bool = True, seed: int = 0):
        if split != "train":
            raise ValueError(f"PatchDataset 只用于训练集，实际为 {split!r}；验证请用 WholeImageDataset")
        self.res = res
        self.patch = int(patch)
        self.samples_per_epoch = int(samples_per_epoch)
        self.augment = augment
        self.seed = int(seed)
        self.epoch = 0
        self.items, self.skipped_ids = _load_train_items(res)

        h, w = self.items[0].image.shape
        if self.patch > min(h, w):
            raise ValueError(f"patch={self.patch} 大于图像尺寸 {h}×{w}")
        # 旋转 ±15° 后仍能裁出完整 P×P 所需的窗口边长：P·(cos θ + sin θ)，留 2 像素余量
        theta = math.radians(ROT_MAX_DEG)
        self._rot_window = min(math.ceil(self.patch * (math.cos(theta) + math.sin(theta))) + 2, h, w)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> dict:
        rng = np.random.default_rng([self.seed, self.epoch, int(index)])
        item = self.items[int(rng.integers(len(self.items)))]
        fov = item.fov()
        cy, cx = _sample_center(fov, rng)

        img = random_intensity_lut(rng)[item.image] if self.augment else item.image
        img = sample.normalize(img, fov)

        angle = _random_angle(rng) if self.augment else 0.0
        win = self._rot_window if angle else self.patch
        h, w = fov.shape
        top, left = _window(cy, win, h), _window(cx, win, w)
        rows, cols = slice(top, top + win), slice(left, left + win)
        stack = np.stack([img[rows, cols], item.label(rows)[:, cols], fov[rows, cols]]).astype(np.float32)

        if self.augment:
            stack = _geometric(stack, angle, self.patch, rng)
        return _to_sample(item.image_id, stack)


class WholeImageDataset(Dataset):
    """
    整图输入

    Args:
        split: "train"（load_raw + 增广）或 "val"（load_sample，不增广）
        res: 分辨率，默认 "r512"
        augment: 只对 train 生效
        seed: 随机种子

    每个样本的格式同 PatchDataset，边长为整图尺寸
    """

    def __init__(self, split: str, res: str = "r512", augment: bool = True, seed: int = 0):
        self.res = res
        self.seed = int(seed)
        self.epoch = 0
        if split == "train":
            self.items, self.skipped_ids = _load_train_items(res)
            self.ids = [it.image_id for it in self.items]
        elif split == "val":
            self.items = None
            self.ids, self.skipped_ids = _scan_val_ids(res)
        else:
            raise ValueError(f"WholeImageDataset 只接受 train / val，实际为 {split!r}（训练中不读测试集）")
        self.augment = augment and split == "train"

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.ids[index]
        if self.items is None:
            s = sample.load_sample(image_id, self.res)
            return _to_sample(image_id, np.stack([s["image"], s["label"], s["fov"]]).astype(np.float32))

        rng = np.random.default_rng([self.seed, self.epoch, int(index)])
        item = self.items[index]
        fov = item.fov()
        img = random_intensity_lut(rng)[item.image] if self.augment else item.image
        img = sample.normalize(img, fov)
        stack = np.stack([img, item.label(), fov]).astype(np.float32)
        if self.augment:
            stack = _geometric(stack, _random_angle(rng), stack.shape[1], rng)
        return _to_sample(image_id, stack)


def intensity_lut(brightness: float, contrast: float, gamma: float) -> np.ndarray:
    """uint8 → uint8 查找表：先对比度（以 128 为中心）和亮度，截到 [0,255]，再 gamma"""
    x = np.arange(256, dtype=np.float64)
    x = np.clip((x - 128.0) * contrast + 128.0 + brightness, 0, 255)
    x = 255.0 * (x / 255.0) ** gamma
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def random_intensity_lut(rng: np.random.Generator) -> np.ndarray:
    return intensity_lut(rng.uniform(-BRIGHTNESS, BRIGHTNESS), rng.uniform(*CONTRAST), rng.uniform(*GAMMA))


class _Item:
    """一张训练图的内存缓存：图像 uint8；标注和 FOV 按行打包成位（r2048 每张各约 0.5 MB）"""
    __slots__ = ("image_id", "image", "_label", "_fov")

    def __init__(self, image_id: str, image: np.ndarray, label: np.ndarray, fov: np.ndarray):
        self.image_id = image_id
        self.image = np.ascontiguousarray(image, dtype=np.uint8)
        self._label = np.packbits(label.astype(bool), axis=1)
        self._fov = np.packbits(fov.astype(bool), axis=1)

    def label(self, rows: slice = slice(None)) -> np.ndarray:
        return _unpack(self._label[rows], self.image.shape[1])

    def fov(self) -> np.ndarray:
        return _unpack(self._fov, self.image.shape[1])


def _unpack(bits: np.ndarray, width: int) -> np.ndarray:
    return np.unpackbits(bits, axis=1, count=width).view(bool)


def _load_train_items(res: str) -> tuple[list[_Item], list[str]]:
    items, skipped = [], []
    for image_id in tqdm(sample.list_ids("train"), desc=f"读入训练集 {res}", leave=False):
        raw = sample.load_raw(image_id, res)
        if not raw["label"].any():
            skipped.append(image_id)
            continue
        items.append(_Item(image_id, raw["image"], raw["label"], raw["fov"]))
    _report("train", res, len(items), skipped)
    if not items:
        raise RuntimeError(f"训练集 {res} 没有可用图像")
    return items, skipped


def _scan_val_ids(res: str) -> tuple[list[str], list[str]]:
    ids, skipped = [], []
    for image_id in sample.list_ids("val"):
        (ids if sample.load_sample(image_id, res)["label"].any() else skipped).append(image_id)
    _report("val", res, len(ids), skipped)
    return ids, skipped


def _report(split: str, res: str, n: int, skipped: list[str]) -> None:
    names = "、".join(skipped) if skipped else "无"
    print(f"[dataset] {split}/{res}：使用 {n} 张；跳过 GT 为空的 {len(skipped)} 张：{names}")


def _sample_center(fov: np.ndarray, rng: np.random.Generator, max_tries: int = 1000) -> tuple[int, int]:
    """在 FOV 内均匀取一个像素 (y, x)；先拒绝采样，FOV 很小时退回到枚举"""
    h, w = fov.shape
    for _ in range(max_tries):
        y, x = int(rng.integers(h)), int(rng.integers(w))
        if fov[y, x]:
            return y, x
    ys, xs = np.nonzero(fov)
    j = int(rng.integers(len(ys)))
    return int(ys[j]), int(xs[j])


def _window(center: int, size: int, n: int) -> int:
    """以 center 为中心、边长 size 的窗口起点；贴边时平移回 [0, n) 内，不做填充"""
    return int(min(max(center - size // 2, 0), n - size))


def _random_angle(rng: np.random.Generator) -> float:
    return float(rng.uniform(-ROT_MAX_DEG, ROT_MAX_DEG)) if rng.random() < ROT_PROB else 0.0


def _geometric(stack: np.ndarray, angle: float, out_size: int, rng: np.random.Generator) -> np.ndarray:
    """stack: float32 [3,S,S]（图像、标注、FOV）。小角度旋转（三者都用线性插值）后取中心 out_size，再翻转和 90° 旋转"""
    if angle:
        h, w = stack.shape[1:]
        m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
        hwc = cv2.warpAffine(np.ascontiguousarray(stack.transpose(1, 2, 0)), m, (w, h),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        stack = hwc.transpose(2, 0, 1)
        oy, ox = (h - out_size) // 2, (w - out_size) // 2
        stack = stack[:, oy:oy + out_size, ox:ox + out_size]
    if rng.random() < FLIP_PROB:
        stack = stack[:, :, ::-1]
    if rng.random() < FLIP_PROB:
        stack = stack[:, ::-1, :]
    return np.rot90(stack, int(rng.integers(4)), axes=(1, 2))


def _to_sample(image_id: str, stack: np.ndarray) -> dict:
    """标注和 FOV 以 0.5 二值化，标注与 FOV 求交，FOV 外图像置 0，转成 [1,H,W] 张量"""
    fov = stack[2] >= 0.5
    label = (stack[1] >= 0.5) & fov
    image = np.where(fov, stack[0], 0.0)

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None]

    return {"image": t(image), "label": t(label), "fov": t(fov), "image_id": image_id}