import json
import os
import random
import re

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def depth_read(filename):
    # loads depth map D from png file
    # and returns it as a numpy array,
    # for details see readme.txt

    depth_png = np.array(Image.open(filename))
    # make sure we have a proper 16bit depth map here.. not 8bit!
    assert (np.max(depth_png) > 255)

    depth = depth_png.astype(np.float32) / 256.
    depth[depth_png == 0] = -1.
    return depth


def kitti_benchmark_crop(input_img):
    """
    Crop images to KITTI benchmark size
    """
    KB_CROP_HEIGHT = 352
    KB_CROP_WIDTH = 1216

    height, width = input_img.shape[-2:]
    top_margin = int(height - KB_CROP_HEIGHT)
    left_margin = int((width - KB_CROP_WIDTH) / 2)
    if 2 == len(input_img.shape):
        out = input_img[
            top_margin: top_margin + KB_CROP_HEIGHT,
            left_margin: left_margin + KB_CROP_WIDTH,
        ]
    elif 3 == len(input_img.shape):
        out = input_img[
            :,
            top_margin: top_margin + KB_CROP_HEIGHT,
            left_margin: left_margin + KB_CROP_WIDTH,
        ]
    elif 4 == len(input_img.shape):
        out = input_img[
            :,
            :,
            top_margin: top_margin + KB_CROP_HEIGHT,
            left_margin: left_margin + KB_CROP_WIDTH,
        ]

    return out


def create_valid_mask(depth):
    """
    Create valid mask from depth map.
    Valid pixels are those with depth > 0 (not -1).
    """
    return (depth > 0).astype(np.float32)


class KITTI_VID_Dataset(Dataset):
    """
    KITTI Dataset for loading images, depth maps, and valid masks.
    """

    def __init__(
        self,
        data_root,
        # split="train",
        split='val',
        min_depth=0.1,
        max_depth=80.0,
        valid_mask_crop='eigen',
        transform=None,
        camera_id="image_02",  # Use left color camera by default
        test=True,
        max_num_frame=None,
        min_num_frame=None,
        max_sample_stride=None,
        min_sample_stride=None,
        **kwargs
    ):
        self.test = test
        self.data_root = data_root
        self.transform = transform
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.camera_id = camera_id
        self.valid_mask_crop = valid_mask_crop
        self.data_list = []

        self.max_num_frame = max_num_frame
        self.min_num_frame = min_num_frame
        self.max_sample_stride = max_sample_stride
        self.min_sample_stride = min_sample_stride
        self.num_frames = list(range(min_num_frame, max_num_frame + 1))
        self.strides = list(range(min_sample_stride, max_sample_stride + 1))

        # Create metadata if it doesn't exist
        self.metadata = self._create_metadata(split)

    def _create_metadata(self, split="train"):
        """
        Create metadata dictionary by scanning the data_root directory.
        Prioritize depth folders, then check corresponding RGB images.
        """

        def extract_date_from_path(path):
            match = re.search(r"(\d{4}_\d{2}_\d{2})", path)
            if match:
                return match.group(1)
            return None

        metadata = {}
        split_depth_root = os.path.join(self.data_root, "depth", rf"{split}")

        if not os.path.exists(split_depth_root):
            print(f"No {split} directory found at {split_depth_root}")
            return metadata

        rgb_d_dir = []
        for scene_name in sorted(os.listdir(split_depth_root)):
            scene_depth_path = os.path.join(
                split_depth_root,
                scene_name,
                "proj_depth",
                "groundtruth",
                self.camera_id,
            )

            scene_name_date = extract_date_from_path(scene_name)
            scene_final_path = os.path.join(
                self.data_root,
                "rgb",
                scene_name_date,
                scene_name,
                self.camera_id,
                "data",
            )
            rgb_d_dir.append((scene_name, scene_final_path, scene_depth_path))

        rgb_d_dir = sorted(rgb_d_dir, key=lambda x: x[0])

        for scene_name, scene_final_path, scene_depth_path in rgb_d_dir:
            if not os.path.exists(scene_final_path) or not os.path.exists(scene_depth_path):
                continue

            rgb_files = {f for f in os.listdir(
                scene_final_path) if f.endswith(".png")}
            depth_files = {f for f in os.listdir(
                scene_depth_path) if f.endswith(".png")}
            common_files = sorted(list(rgb_files & depth_files))

            if len(common_files) < self.min_num_frame:
                # print(f"Skipping scene {scene_name}: only {len(common_files)} frames (requires at least {self.min_num_frame}).")
                continue

            res_dict = {
                'scene': scene_name,
                'cam': self.camera_id,
                'rgb_dir': scene_final_path,
                'depth_dir': scene_depth_path,
                'common_files': common_files  # 把过滤好的文件名存下来
            }
            self.data_list.append(res_dict)

        self.data_list = sorted(self.data_list, key=lambda x: x['scene'])
        print(f"Found {len(self.data_list)} scenes valid for kitti dataset with frame range {self.min_num_frame} to {self.max_num_frame}.")
        return metadata

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        Return a scene sample with all frames as tensors:
        images (T, C, H, W), depths (T, 1, H, W), valid_mask (T, 1, H, W)
        """

        try:
            scene_info = self.data_list[idx]
            scene_name = scene_info["scene"]
            rgb_dir = scene_info["rgb_dir"]
            depth_dir = scene_info["depth_dir"]
            common_files = scene_info["common_files"]

            img_path_list = [os.path.join(rgb_dir, f) for f in common_files]
            depth_path_list = [os.path.join(depth_dir, f)
                               for f in common_files]
            total_frames = len(img_path_list)

            _sample_idx = None
            for _ in range(1000):
                _stride = random.choice(self.strides)
                _num_frames = random.choice(self.num_frames)
                _total_frames_req = _stride * (_num_frames - 1) + 1

                if _total_frames_req > total_frames:
                    continue

                if not self.test:
                    start_idx = random.randint(
                        0, total_frames - _total_frames_req)
                else:
                    start_idx = 0

                end_idx = start_idx + _total_frames_req
                _sample_idx = list(range(start_idx, end_idx, _stride))
                break

            if _sample_idx is None:
                _sample_idx = list(range(0, self.min_num_frame))

            img_list = []
            depth_list = []

            for i in _sample_idx:
                _img_path = img_path_list[i]
                _depth_path = depth_path_list[i]

                # Load image
                img = Image.open(_img_path).convert("RGB")
                img = np.array(img)
                depth_np = depth_read(_depth_path)

                img_list.append(img)
                depth_list.append(depth_np)

            img_np = np.array(img_list).astype(np.float32) / 255.0
            depth_np = np.array(depth_list)

            image = torch.from_numpy(img_np).permute(0, 3, 1, 2)
            depth = torch.from_numpy(depth_np).unsqueeze(
                3).permute(0, 3, 1, 2).repeat(1, 3, 1, 1)

            image = kitti_benchmark_crop(image)
            depth = kitti_benchmark_crop(depth)

            valid_mask_tensor = self._get_valid_mask(depth)

            sample = {
                'sample_idx': torch.tensor(idx),
                "images": image,
                "disparity": depth,
                "eval_mask": valid_mask_tensor,
                "scene_name": scene_name,
            }
            return sample
        except Exception as e:
            print(f"Error in __getitem__: {e}")
            return self.__getitem__(idx+1)

    def _get_valid_mask(self, depth: torch.Tensor):
        # reference: https://github.com/cleinc/bts/blob/master/pytorch/bts_eval.py
        valid_mask = torch.logical_and(
            (depth > self.min_depth), (depth < self.max_depth)
        ).bool()

        if self.valid_mask_crop is not None:
            eval_mask = torch.zeros_like(valid_mask).bool()
            gt_height, gt_width = eval_mask.shape[-2:]

            if "garg" == self.valid_mask_crop:
                eval_mask[
                    :,
                    :,
                    int(0.40810811 * gt_height): int(0.99189189 * gt_height),
                    int(0.03594771 * gt_width): int(0.96405229 * gt_width),
                ] = 1
            elif "eigen" == self.valid_mask_crop:
                eval_mask[
                    :,
                    :,
                    int(0.3324324 * gt_height): int(0.91351351 * gt_height),
                    int(0.0359477 * gt_width): int(0.96405229 * gt_width),
                ] = 1

            valid_mask = torch.logical_and(valid_mask, eval_mask)
        return valid_mask
