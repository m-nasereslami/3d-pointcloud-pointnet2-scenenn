import os
import numpy as np
import torch
from torch.utils.data import Dataset
from plyfile import PlyData

np.random.seed(0)
torch.manual_seed(0)

class SceneNNDataset(Dataset):

    def __init__(
        self,
        root: str,
        scene_ids=None,
        num_points: int = 4096,
        block_size: float = 2.0,
        stride: float = 1.0,
        min_points_in_block: int = 512,
    ):
        super().__init__()

        self.root = root
        self.num_points = num_points
        self.block_size = block_size
        self.stride = stride
        self.min_points_in_block = min_points_in_block
        self.num_classes = 41

        if scene_ids is None:
            scene_ids = sorted(
                d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d)) and d.isdigit()
            )

        self.scenes = []
        self.blocks = []

        for sid in scene_ids:
            ply_path = os.path.join(root, sid, f"{sid}.ply")
            ply = PlyData.read(ply_path)
            v = ply["vertex"].data

            xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)

            rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32)
            rgb = rgb / 255.0 if rgb.max() > 1.5 else rgb
            rgb = np.clip(rgb, 0.0, 1.0)

            nyu = v["nyu_class"]
            labels = np.array([int(x) for x in nyu], dtype=np.int64)

            coord_max = np.maximum(np.max(xyz, axis=0), 1e-6)

            scene_idx = len(self.scenes)
            self.scenes.append({
                "xyz": xyz,
                "rgb": rgb,
                "labels": labels,
                "coord_max": coord_max,
            })

            xy = xyz[:, :2]
            x_min, y_min = xy.min(axis=0)
            x_max, y_max = xy.max(axis=0)

            x_starts = np.array([x_min]) if (x_max - x_min) < block_size else \
                np.arange(x_min, x_max - block_size + 1e-6, stride)
            y_starts = np.array([y_min]) if (y_max - y_min) < block_size else \
                np.arange(y_min, y_max - block_size + 1e-6, stride)

            for xs in x_starts:
                for ys in y_starts:
                    xe, ye = xs + block_size, ys + block_size
                    mask = (xy[:, 0] >= xs) & (xy[:, 0] < xe) & (xy[:, 1] >= ys) & (xy[:, 1] < ye)
                    idx = np.where(mask)[0]
                    if idx.size >= min_points_in_block:
                        center_xy = np.array([xs + block_size / 2.0, ys + block_size / 2.0])
                        self.blocks.append((scene_idx, idx, center_xy))

        counts = np.zeros((self.num_classes,), dtype=np.float32)
        for s in self.scenes:
            counts += np.bincount(s["labels"], minlength=self.num_classes)

        freqs = counts / (counts.sum() + 1e-6)
        self.labelweights = np.power(np.max(freqs) / (freqs + 1e-6), 1.0 / 3.0)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        scene_idx, idx, center_xy = self.blocks[i]
        s = self.scenes[scene_idx]

        xyz = s["xyz"]
        rgb = s["rgb"]
        labels = s["labels"]
        coord_max = s["coord_max"]

        choice = np.random.choice(idx, self.num_points, replace=(idx.size < self.num_points))

        xyz_sel = xyz[choice].copy()
        rgb_sel = rgb[choice].copy()
        lab_sel = labels[choice].copy()

        centered_xyz = xyz_sel.copy()
        centered_xyz[:, 0] -= center_xy[0]
        centered_xyz[:, 1] -= center_xy[1]

        normalized_xyz = xyz_sel / coord_max

        pts = np.concatenate([centered_xyz, rgb_sel, normalized_xyz], axis=1)

        return torch.from_numpy(pts).float(), torch.from_numpy(lab_sel).long()
