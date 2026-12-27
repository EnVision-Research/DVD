import json
import logging
import math
import os

import numpy as np
import torch
from tabulate import tabulate
from tqdm import tqdm

from diffsynth import save_video
from diffsynth.data.video import save_video_ffmpeg
from diffsynth.pipelines.wan_video_new_determine import (ModelConfig,
                                                         WanVideoPipeline)
from diffsynth.util import metric
from diffsynth.util.alignment import (align_depth_least_square_video,
                                      depth2disparity, disparity2depth)
from diffsynth.util.metric import MetricTracker
from examples.wanvideo.model_training.DiffusionTrainingModule import \
    DiffusionTrainingModule


def compute_scale_and_shift_full(prediction, target, mask):
    """Computes optimal scale and shift for alignment using least squares."""
    prediction, target, mask = prediction.astype(
        np.float32), target.astype(np.float32), mask.astype(np.float32)
    a_00 = np.sum(mask * prediction * prediction)
    a_01 = np.sum(mask * prediction)
    a_11 = np.sum(mask)
    b_0 = np.sum(mask * prediction * target)
    b_1 = np.sum(mask * target)

    det = a_00 * a_11 - a_01 * a_01
    if det != 0:
        x_0 = (a_11 * b_0 - a_01 * b_1) / det
        x_1 = (-a_01 * b_0 + a_00 * b_1) / det
    else:
        x_0, x_1 = 1.0, 0.0
    return x_0, x_1


def compute_scale(prediction, target, mask):
    """Computes optimal scale (no shift) for alignment."""
    prediction, target, mask = prediction.astype(
        np.float32), target.astype(np.float32), mask.astype(np.float32)
    a_00 = np.sum(mask * prediction * prediction)
    b_0 = np.sum(mask * prediction * target)
    return b_0 / (a_00 + 1e-6)


def get_window_index(T, window_size, overlap):
    if T <= window_size:
        return [(0, T)]
    res = [(0, window_size)]
    start = window_size - overlap
    while start < T:
        end = start + window_size
        if end < T:
            res.append((start, end))
            start += window_size - overlap
        else:
            res.append((start, T))
            break
    return res


def pad_time_mod4(_input_rgb):
    B, T, H, W, C = _input_rgb.shape
    remainder = T % 4
    if remainder != 1:
        pad_len = (4 - remainder + 1) % 4
        pad_frames = _input_rgb[:, -1:, :, :, :].repeat(1, pad_len, 1, 1, 1)
        _input_rgb = torch.cat([_input_rgb, pad_frames], dim=1)
    return _input_rgb, T


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        args,
        accelerator,
        model_paths=None,
        model_id_with_origin_paths=None,
        trainable_models=None,
        lora_rank=32,
        lora_base_model='dit',
        lora_target_modules='q,k,v,o,ffn.0,ffn.2',
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,

    ):
        super().__init__()

        # Load models
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            model_configs += [ModelConfig(path=path) for path in model_paths]
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [
                ModelConfig(
                    model_id=i.split(
                        ":")[0], origin_file_pattern=i.split(":")[1]
                )
                for i in model_id_with_origin_paths
            ]

        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",
            model_configs=model_configs,
        )

        # DiT related
        self.pipe.scheduler.set_timesteps(
            training=True,
            denoise_step=args.denoise_step,
        )
        accelerator.print(f"Denoise step: {args.denoise_step}")
        accelerator.print("Timesteps:", self.pipe.scheduler.timesteps)
        accelerator.print(
            f"Training weights: {self.pipe.scheduler.linear_timesteps_weights}"
        )

        # LoRA related
        if lora_base_model is not None:
            model = self.add_lora_to_model(
                getattr(self.pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank,
                adapter_name="default",
            )
            setattr(self.pipe, lora_base_model, model)

        self.validate_time = 0

        # Freeze untrainable models
        self.pipe.freeze_except(
            [] if trainable_models is None else trainable_models.split(",")
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.accelerator = accelerator
        self.args = args

    def merge_lora_layer(self):
        from peft.tuners.lora.layer import Linear as LoraLinear
        merged_count = 0
        for name, module in self.pipe.dit.named_modules():
            if isinstance(module, LoraLinear):
                module.merge()
                merged_count += 1
        print(f"Merged {merged_count} LoRA layers into base weights.")

    def set_training_param(self):
        args = self.args
        accelerator = self.accelerator
        for _, param in self.named_parameters():
            param.requires_grad = False
        if args.lora_base_model is not None:  # train only lora
            for k, v in self.named_parameters():
                # if "dit" in k and 'lora' in k and 'video' in k:
                if "dit" in k and 'lora' in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
        if args.train_all:
            for k, v in self.named_parameters():
                if 'dit' in k:
                    v.requires_grad = True

        accelerator.print(
            f"Trainable model parameters: {sorted(list(self.trainable_param_names()))}")
        accelerator.print(
            f"Total trainable parameters: {sum(p.numel() for p in self.trainable_modules())}")

    def forward_preprocess(self, data):
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            # Shape
            "height": data["height"],
            "width": data["width"],
            "num_frames": data["num_frames"],
            "batch_size": data["batch_size"],
            # Image and disp
            "input_video": data["images"],
            "input_disp": data["disparity"],
            # Extra param
            'mode': 'regression',
            # "extra_images": data.get("extra_images", None),
            # "extra_image_frame_index": data.get("extra_image_frame_index", None),
            "input_image": data["images"][:, 0],
            "extra_images": data["images"][:, 1:],
            "extra_image_frame_index": torch.ones([data["batch_size"], data["num_frames"]]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
        }
        batch_size = inputs_shared["batch_size"]
        inputs_posi = {
            "prompt": data.get("prompt", [""] * data.get("batch_size")),
            "prompt_num": batch_size,
        }
        inputs_nega = {
            "negative_prompt": data.get(
                "negative_prompt", [""] * data.get("batch_size")
            ),
            "prompt_num": batch_size,
        }
        for unit in self.pipe.units:
            # print(f"Processing unit: {unit.__class__.__name__}")
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )

        return {**inputs_shared, **inputs_posi}

    def forward(self, data, inputs=None, args=None):
        # if inputs is None:
        inputs = self.forward_preprocess(data)
        models = {
            name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models
        }
        res_dict = self.pipe.training_predict(**models, **inputs)
        return res_dict


class Validation():
    def __init__(self):
        self.validate_time = 0

    def validate(
        self,
        accelerator,
        global_step,
        dataset_range,
        args,
        pipe,
        test_loader_dict=None,
        output_path=None,
    ):
        self.validate_time += 1
        rank = accelerator.process_index

        print(
            f"GPU {rank} starting validation # {self.validate_time} at step {global_step}...")

        eval_metrics = [
            "abs_relative_difference",
            "squared_relative_difference",
            "rmse_linear",
            "rmse_log",
            "log10",
            "delta1_acc",
            "delta2_acc",
            "delta3_acc",
            "i_rmse",
            "silog_rmse",
            # "pixel_mean",
            # "pixel_var"
        ]

        def generate_depth(input_rgb):
            window_size = getattr(args, 'window_size', 45)
            overlap = getattr(args, 'overlap', 9)
            scale_only = False

            B, T, C, H, W = input_rgb.shape
            depth_windows = get_window_index(T, window_size, overlap)

            depth_res_list = []
            for start, end in depth_windows:
                _input_rgb_slice = input_rgb[:, start:end]
                _input_rgb_slice, origin_T = pad_time_mod4(_input_rgb_slice)
                _input_frame = _input_rgb_slice.shape[1]
                _input_height, _input_width = _input_rgb_slice.shape[-2:]

                videos = pipe(
                    prompt=[""] * B,
                    negative_prompt=[""] * B,
                    mode=args.mode,
                    height=_input_height,
                    width=_input_width,
                    num_frames=_input_frame,
                    batch_size=B,
                    input_image=_input_rgb_slice[:, 0],
                    extra_images=_input_rgb_slice,
                    extra_image_frame_index=torch.ones(
                        [B, _input_frame]).to(pipe.device),
                    input_video=_input_rgb_slice,
                    denoise_step=args.denoise_step,
                    cfg_scale=1,
                    seed=0,
                    tiled=False,
                    num_inference_steps=args.validation_scheduler_timesteps,
                )

                # Convert the specific slice to numpy
                _depth_np = np.array(videos['depth'])
                depth_res_list.append(_depth_np[:, :origin_T])

            depth_list_aligned = None

            # Splicing and alignment blending
            for i, t in enumerate(depth_res_list):
                if i == 0:
                    depth_list_aligned = t
                    continue

                ref_frames = depth_list_aligned[:, -overlap:]
                curr_frames = t[:, :overlap]
                mask = (np.ones_like(ref_frames) == 1)

                if scale_only:
                    scale, shift = compute_scale(
                        curr_frames, ref_frames, mask), 0.0
                else:
                    scale, shift = compute_scale_and_shift_full(
                        curr_frames, ref_frames, mask)

                aligned_t = t * scale + shift
                aligned_t[aligned_t < 0] = 0
                curr_overlap_aligned = aligned_t[:, :overlap]

                # Smooth blending
                alpha = np.linspace(0, 1, overlap, dtype=np.float32).reshape(
                    [1, overlap] + [1] * (ref_frames.ndim - 2))
                smooth_overlap = (1 - alpha) * ref_frames + \
                    alpha * curr_overlap_aligned

                depth_list_aligned = np.concatenate(
                    [depth_list_aligned[:, :-overlap], smooth_overlap,
                        aligned_t[:, overlap:]], axis=1
                )

            return {'depth': depth_list_aligned}

        def get_data(batch, dataset_min, dataset_max):
            '''
            This function is to adapt for the older version of dataset format proposed by Marigold (Ke et al).
            '''
            rgb, depth, valid_mask, sample_id = None, None, None, None
            if 'rgb_int' in batch.keys():
                rgb = batch['rgb_int'].to(torch.float32)/255.0
            else:
                rgb = batch['images']

            if 'depth_raw_linear' in batch.keys():
                depth = batch['depth_raw_linear']
            else:
                depth = batch['disparity']

            if 'valid_mask_raw' in batch.keys():
                valid_mask = batch['valid_mask_raw']
            else:
                valid_mask = batch.get('eval_mask', torch.ones(rgb.shape))
                _range_mask = torch.logical_and((depth > dataset_min), (
                    depth < dataset_max)).bool()
                valid_mask = torch.logical_and(valid_mask, _range_mask)

            if 'index' in batch.keys():
                sample_id = batch['index']
            else:
                sample_id = batch['sample_idx']

            if rgb.ndim == 4:
                rgb = rgb.unsqueeze(1)
                depth = depth.unsqueeze(1)
                valid_mask = valid_mask.unsqueeze(1)

            return rgb, depth, valid_mask, sample_id

        rank = accelerator.process_index
        world_size = accelerator.num_processes
        save_root = os.path.join(output_path, f"val_step_{global_step}")

        for test_set_name, test_dataloader in test_loader_dict.items():
            _dataset_min = dataset_range[test_set_name][0]
            _dataset_max = dataset_range[test_set_name][1]
            metric_funcs = [getattr(metric, _met) for _met in eval_metrics]
            metric_tracker = MetricTracker(*[m.__name__ for m in metric_funcs])
            metric_tracker.reset()
            save_dir = os.path.join(save_root, test_set_name)
            os.makedirs(save_dir, exist_ok=True)
            per_sample_filename = os.path.join(
                save_dir, f"per_sample_metrics_{rank}.json"
            )

            metrics_filename = f"eval_metrics_{rank}.txt"
            _save_to = os.path.join(save_dir, metrics_filename)

            dirs_to_make = ['rgb', 'pred_depth', 'gt_depth', 'pred_depth_rgb',
                            'gt_disp',  'valid_mask', 'pred_rgb']
            for _dir in dirs_to_make:
                os.makedirs(os.path.join(save_dir, _dir), exist_ok=True)

            for idx, batch in enumerate(tqdm(test_dataloader)):
                if idx > 1 and 'vid' in test_set_name:
                    break
                with torch.no_grad():
                    input_rgb, input_depth, valid_mask, sample_idx = get_data(
                        batch, _dataset_min, _dataset_max)

                    # valid_mask = torch.logical_and(valid_mask, _range_mask)
                    res_dict = generate_depth(input_rgb)
                    pred_depth = res_dict.get("depth")
                    # print(
                    #     f"Pred_depth shape {pred_depth.shape}, range{pred_depth.min()}, {pred_depth.max()}")
                    pred_rgb = res_dict.get('rgb', None)

                    _input_depth = (
                        input_depth.cpu().numpy().transpose(0, 1, 3, 4, 2)
                    )  # B T H W 3
                    _input_rgb = (
                        input_rgb.cpu().numpy().transpose(0, 1, 3, 4, 2)
                    )
                    valid_mask = (
                        valid_mask.cpu().numpy().transpose(0, 1, 3, 4, 2)
                    )

                    bs = pred_depth.shape[0]
                    for b in range(bs):
                        _sample_idx = sample_idx[b].item()
                        _pred_depth = pred_depth[b]  # T H W C
                        _valid_mask = valid_mask[b]  # T H W C

                        _pred_rgb = pred_rgb[b] if pred_rgb is not None else None
                        _gt_depth = _input_depth[b]  # T H W C

                        _rgb_depth = _pred_depth
                        _pred_depth = np.mean(
                            _pred_depth, axis=-1, keepdims=True)  # T H W 1
                        _gt_depth = np.mean(_gt_depth, axis=-1,
                                            keepdims=True)  # T H W 1
                        _valid_mask = np.mean(_valid_mask, axis=-1,
                                              keepdims=True).astype(bool)
                        save_idx = _sample_idx
                        # print(f"{save_idx} mask mean: {_valid_mask.mean()}")

                        _gt_disparity, _gt_non_neg_mask = depth2disparity(
                            depth=_gt_depth, return_mask=True
                        )

                        pred_non_neg_mask = _pred_depth > 0
                        valid_nonnegative_mask = _gt_non_neg_mask & pred_non_neg_mask & _valid_mask

                        _vis_disp = (_gt_disparity - _gt_disparity[valid_nonnegative_mask].min()) / (
                            _gt_disparity[valid_nonnegative_mask].max(
                            ) - _gt_disparity[valid_nonnegative_mask].min() + 1e-8
                        )

                        _vis_depth = (_gt_depth - _gt_depth[valid_nonnegative_mask].min()) / (
                            _gt_depth[valid_nonnegative_mask].max(
                            ) - _gt_depth[valid_nonnegative_mask].min() + 1e-8
                        )
                        SAVE_DICT = {
                            'rgb': _input_rgb[b],
                            'pred_depth': _pred_depth,
                            'gt_depth': _vis_depth,
                            'pred_depth_rgb': _rgb_depth,
                            'gt_disp': _vis_disp,
                            'valid_mask': valid_nonnegative_mask.copy().astype(np.float32),
                            'pred_rgb': _pred_rgb
                        }

                        for k, v in SAVE_DICT.items():
                            if v is not None:
                                save_path = os.path.join(
                                    save_dir, k, f"{save_idx:05d}.mp4")
                                save_video(
                                    v,
                                    save_path,
                                    fps=15,
                                    quality=6,
                                    grayscale=False,
                                )

                        disparity_pred, scale, shift = align_depth_least_square_video(
                            gt_arr=_gt_disparity,
                            pred_arr=_pred_depth,
                            valid_mask_arr=valid_nonnegative_mask,
                            return_scale_shift=True,
                            max_resolution=None,
                        )
                        # convert to depth
                        disparity_pred = np.clip(
                            disparity_pred, a_min=1e-3, a_max=None
                        )  # avoid 0 disparity

                        depth_pred = disparity2depth(disparity_pred)
                        # depth_pred = np.clip(depth_pred,a_min=1e-6,a_max=None)
                        # TODO
                        depth_pred = np.clip(
                            depth_pred, _dataset_min, _dataset_max)
                        depth_pred = np.clip(
                            depth_pred, a_min=1e-6, a_max=None)

                        sample_metric = {
                            'idx': f"{save_idx:05d}",
                        }

                        _valid_mask_ts = torch.from_numpy(
                            _valid_mask
                        ).to(accelerator.device).squeeze()
                        depth_pred_ts = torch.from_numpy(
                            depth_pred).to(accelerator.device).squeeze()
                        gt_depth_ts = torch.from_numpy(
                            _gt_depth).to(accelerator.device).squeeze()

                        for met_func in metric_funcs:
                            _metric_name = met_func.__name__
                            _metric = met_func(
                                depth_pred_ts, gt_depth_ts, _valid_mask_ts
                            ).item()
                            sample_metric[_metric_name] = f"{_metric:.6f}"
                            metric_tracker.update(_metric_name, _metric)

                        # Save per-sample metric
                        with open(per_sample_filename, "a+") as f:
                            f.write(json.dumps(sample_metric) + "\n")

            eval_text = f"Evaluation metrics:\n"
            eval_text += tabulate(
                [
                    metric_tracker.result().keys(),
                    metric_tracker.result().values(),
                ]
            )
            eval_text += "\n"
            with open(_save_to, "a+") as f:
                f.write(eval_text)

            local_metrics = metric_tracker.result()  # dict
            metric_names = list(local_metrics.keys())
            metric_values = torch.tensor(
                list(local_metrics.values()), device=accelerator.device)
            # print(f"GPU get values {metric_values}")
            # Gather metrics from all GPUs
            num_gpus = accelerator.num_processes
            all_metrics = accelerator.gather(metric_values).view(num_gpus, -1)
            # print(f"After reduce {all_metrics}")

            # Only main process saves aggregated metrics
            if accelerator.is_main_process:
                avg_metrics = all_metrics.float().mean(dim=0).tolist()
                summary = {name: value for name,
                           value in zip(metric_names, avg_metrics)}
                summary_path = os.path.join(
                    save_root, f"{test_set_name}_summary_metrics_step_{global_step}.json")
                with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=4)

            accelerator.print(
                f"Metrics per sample saving to {per_sample_filename}")
            accelerator.print(f"Validation videos saved to {save_dir}")
            # save_executor.shutdown(wait=True)
            # accelerator.wait_for_everyone()
