import json
import os
import random
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def torch_quantile(tensor, q, dim=None, *, keepdim: bool = False, interpolation: str = "linear", out=None):
    q_float = float(q)
    if not 0 <= q_float <= 1:
        raise ValueError(
            f"Only values 0<=q<=1 are supported (got {q_float!r})")

    if dim_was_none := dim is None:
        dim = 0
        tensor = tensor.reshape((-1, *(1,) * (tensor.ndim - 1)))

    idx_float = q_float * (tensor.shape[dim] - 1)
    if interpolation == "nearest":
        idxs = [round(idx_float)]
    elif interpolation == "lower":
        idxs = [floor(idx_float)]
    elif interpolation == "higher":
        idxs = [ceil(idx_float)]
    elif interpolation in {"linear", "midpoint"}:
        low = floor(idx_float)
        idxs = [low] if idx_float == low else [low, low + 1]
        weight = idx_float - low if interpolation == "linear" else 0.5
    else:
        raise ValueError

    outs = [torch.kthvalue(tensor, idx + 1, dim, keepdim=True)[0]
            for idx in idxs]
    out = outs[0] if len(outs) == 1 else outs[0].lerp(outs[1], weight)

    if keepdim:
        return out
    return out.squeeze() if dim_was_none else out.squeeze(dim)


def parse_depth_16bit(depth_image: Image.Image, max_depth: float) -> np.ndarray:
    depth_array = np.array(depth_image, dtype=np.uint16)
    depth_normalized = depth_array.astype(np.float32) / 65535.0
    actual_depth = depth_normalized * max_depth
    return actual_depth


def read_image_file(image_file):
    img = cv2.imread(str(image_file))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


class TransPhy3DDepthTransform:
    def __init__(self, size, random_flip, norm_type, truncnorm_min=0.02):
        self.size = size
        self.random_flip = random_flip
        self.norm_type = norm_type
        self.truncnorm_min = truncnorm_min
        self.truncnorm_max = 1 - truncnorm_min

    def __call__(self, image, depth):
        # Resize
        image = transforms.functional.resize(
            image, self.size, interpolation=Image.BILINEAR)

        depth = torch.from_numpy(depth).unsqueeze(1)
        depth = F.interpolate(depth, size=self.size, mode="nearest").squeeze(1)

        if self.random_flip and random.random() > 0.5:
            image = transforms.functional.hflip(image)
            depth = torch.flip(depth, [-1])

        # depth
        if self.norm_type == "instnorm":
            dmin = depth.min()
            dmax = depth.max()
            # depth_norm = ((depth - dmin)/(dmax - dmin + 1e-5) - 0.5) * 2.0
        elif self.norm_type == "truncnorm":
            # refer to Marigold
            dmin = torch_quantile(depth, self.truncnorm_min)
            dmax = torch_quantile(depth, self.truncnorm_max)
            # depth_norm = ((depth - dmin)/(dmax - dmin + 1e-5) - 0.5) * 2.0
        elif self.norm_type == "perscene_norm":
            pass
            # depth_norm = ((depth / self.d_max) - 0.5) * 2.0
        elif self.norm_type == "disparity":
            disparity = 1 / depth
            disparity_min = disparity.min()
            disparity_max = disparity.max()
            # disparity_norm = ((disparity - disparity_min) /
            #                   (disparity_max - disparity_min + 1e-5))
            depth_norm = disparity
        elif self.norm_type == "trunc_disparity":
            disparity = 1 / depth
            disparity_min = torch_quantile(disparity, self.truncnorm_min)
            disparity_max = torch_quantile(disparity, self.truncnorm_max)
            disparity_norm = (disparity - disparity_min) / (
                disparity_max - disparity_min + 1e-5
            )
            depth_norm = disparity_norm
        else:
            raise TypeError(
                f"Not supported normalization type: {self.norm_type}. ")

        depth_norm = depth_norm.clip(0, 1)
        depth_raw = depth.clone().unsqueeze(1).repeat(1, 3, 1, 1)
        depth_out = depth_norm.unsqueeze(1).repeat(1, 3, 1, 1)

        return image, depth_out, depth_raw


class TransPhy3D_VID_Dataset(Dataset):
    def __init__(
        self,
        data_root,
        random_flip=False,
        norm_type="none",
        resolution=(480, 640),
        truncnorm_min=0.02,
        min_depth=0.1,
        max_depth=10.0,
        max_num_frame=16,
        min_num_frame=4,
        max_sample_stride=4,
        min_sample_stride=1,
        start=0,
        train_ratio=1.0,
        **kwargs
    ):
        self.data_dir = Path(data_root)
        self.data_list = []
        self.min_depth = min_depth
        self.max_depth = max_depth


        for seq_folder in sorted(os.listdir(self.data_dir)):
            seq_path = self.data_dir / seq_folder
            if seq_path.is_dir() and (seq_path / "rgb").exists() and (seq_path / "depth").exists():
                self.data_list.append({
                    "scene": seq_folder,
                    "rgb_dir": seq_path / "rgb",
                    "depth_dir": seq_path / "depth",
                    "meta_dir": seq_path / "meta"
                })

        self.data_list = self.data_list[start:]
        self.data_list.sort(key=lambda x: x["scene"])

        if train_ratio < 1.0:
            origin_len = len(self.data_list)
            self.data_list = self.data_list[:int(origin_len * train_ratio)]
            print(
                f"TransPhy3D Dataset using {int(origin_len * train_ratio)} samples...")
        else:
            print(
                f"TransPhy3D Dataset using all {len(self.data_list)} samples...")

        new_h, new_w = resolution
        self.transform = TransPhy3DDepthTransform(
            (new_h, new_w), random_flip, norm_type, truncnorm_min)

        self.min_num_frame = min_num_frame
        self.max_num_frame = max_num_frame
        self.num_frames = list(range(min_num_frame, max_num_frame + 1))
        self.strides = list(range(min_sample_stride, max_sample_stride + 1))

    def _get_max_depth(self, depth_png_path, meta_dir):
        base_name = depth_png_path.stem

        json_path = depth_png_path.parent / f"{base_name}.json"

        if not json_path.exists():
            json_path = meta_dir / f"{base_name}.json"

        if json_path.exists():
            with open(json_path, 'r') as f:
                info = json.load(f)
                return info.get("max_depth", 10.0)
        return 10.0

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        idx = idx % len(self.data_list)
        try:
            scene_info = self.data_list[idx]
            scene_name = scene_info["scene"]
            rgb_dir = scene_info["rgb_dir"]
            depth_dir = scene_info["depth_dir"]
            meta_dir = scene_info["meta_dir"]

            img_path_list = sorted([p for p in rgb_dir.glob("*.png")])
            depth_path_list = sorted([p for p in depth_dir.glob("*.png")])

            assert len(img_path_list) == len(
                depth_path_list), f"Mismatched frames in {scene_name}"

            total_frames = len(img_path_list)
            if total_frames < self.min_num_frame:
                raise ValueError(f"Not enough frames for scene {scene_name}.")

            _sample_idx = None
            for _ in range(100):
                _stride = random.choice(self.strides)
                _num_frames = random.choice(self.num_frames)

                _total_frames_req = _stride * (_num_frames - 1) + 1
                if _total_frames_req > total_frames:
                    continue

                start_idx = random.randint(0, total_frames - _total_frames_req)
                end_idx = start_idx + _total_frames_req
                _sample_idx = list(range(start_idx, end_idx, _stride))
                break

            if _sample_idx is None:
                raise ValueError(
                    f"Fail to sample frames for scene {scene_name}.")

            img_list = []
            depth_list = []

            for i in _sample_idx:
                _img_path = img_path_list[i]
                _depth_path = depth_path_list[i]

                img_np = read_image_file(_img_path)

                depth_img_16 = Image.open(_depth_path)

                max_depth = self._get_max_depth(_depth_path, meta_dir)
                actual_depth = parse_depth_16bit(depth_img_16, max_depth)

                img_list.append(img_np)
                depth_list.append(actual_depth)

            img_np = np.array(img_list).astype(np.float32) / 255.0
            depth_np = np.array(depth_list).astype(np.float32)
            image = torch.from_numpy(img_np).permute(0, 3, 1, 2)

            if torch.isnan(image).any() or torch.isinf(image).any():
                return self.__getitem__(idx + 1)

            image, depth, depth_raw = self.transform(image, depth_np)

            if torch.isnan(depth).any() or torch.isinf(depth).any():
                return self.__getitem__(idx + 1)

            return {
                "sample_idx": torch.tensor(idx),
                "images": image,           # [T, 3, H, W]
                "disparity": depth,        # [T, 3, H, W]
                "depth_raw_linear": depth_raw,    # [T, 3, H, W]
                "scene_name": scene_name,
                "image_path": str(rgb_dir),
                "depth_path": str(depth_dir),
            }

        except Exception as e:
            print(f"Error loading data at index {idx}: {e}")
            return self.__getitem__(idx + 1)
