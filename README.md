


# 3D Point Cloud Semantic Segmentation

## SceneNN + PointNet++

This project implements **3D semantic segmentation on the SceneNN dataset** using **PointNet++ (PointNet2)** in PyTorch.

The pipeline includes:

* Custom SceneNN dataset loader
* Block-based training
* Full-scene inference via block voting
* Multiple visualization utilities (Open3D)
* NYU40 (41-class) semantic segmentation

---

# 📂 Repository Structure

```
SceneNNDataset.py              # Custom SceneNN dataset loader
train_semseg.py                # Training script (NYU40, 41 classes)

infer_one_block.py             # Inference on a single block
vis_pred_one_block.py          # Visualize prediction for one block
vis_pred_all_scene_blocks.py   # Full-scene prediction using block voting

PLY_Visualization.py           # Generic PLY visualization utility
vis_rgb.py                     # Visualize RGB ground-truth scene
vis_nyu40.py                   # Visualize semantic ground-truth labels
```

---

# Dataset

This project is designed for the **SceneNN dataset**.

Each scene folder should contain:

```
<scene_id>.ply
<scene_id>.xml
```

The `.ply` file contains:

* x, y, z coordinates
* RGB values
* instance labels
* NYU class ids

You can download the dataset from the official page:  
[SceneNN Official Website](https://hkust-vgd.github.io/scenenn/)


---

# Feature Representation

Each point is represented using 9 features:

```
[ centered_xyz(3), rgb(3), normalized_xyz(3) ]
```

* Centered XYZ → local block coordinates
* RGB → normalized to [0,1]
* Normalized XYZ → global spatial context

Total input dimension = **9**

PointNet++ internally uses XYZ again for grouping operations.

---

# Training

Example training command:

```bash
python train_semseg.py \
    --model pointnet2_sem_seg \
    --log_dir pointnet2_sem_seg \
    --batch_size 2 \
    --npoint 2048
```

Recommended for GPUs with ~4GB memory:

* `batch_size = 2`
* `npoint = 2048`

---

# Inference & Visualization

## 1️⃣ Inference on One Block

```bash
python infer_one_block.py
```

or visualize directly:

```bash
python vis_pred_one_block.py
```

This shows prediction results for a single spatial block.

---

## 2️⃣ Full Scene Prediction (Recommended)

```bash
python vis_pred_all_scene_blocks.py
```

This script:

* Runs inference on all blocks of a selected scene
* Merges predictions  
* Reconstructs full-scene semantic segmentation
* Visualizes results using Open3D

---

## 3️⃣ Ground Truth Visualization

Visualize a selected RGB scene:

```bash
python vis_rgb.py
```

Visualize semantic ground truth of that selected scene (NYU40 colors):

```bash
python vis_nyu40.py
```

---

## 4️⃣ Generic PLY Visualization

```bash
python PLY_Visualization.py
```

---

# NYU40 Label Space

The model predicts 41 classes:

```
0  unknown
1  wall
2  floor
...
40 prop
```

Color mapping follows standard NYU40 colormap.

---

# Results

Example outputs:



<table>
  <tr>
    <td align="center">
      <img src="Results/scene_GT_RGB.png" width="300"><br>
      <b>Figure 1:</b> RGB Ground Truth
    </td>
    <td align="center">
      <img src="Results/Prediction.png" width="300"><br>
      <b>Figure 2:</b> Model prediction
    </td>
    <td align="center">
      <img src="Results/scene_GT_semantics.png" width="300"><br>
      <b>Figure 3:</b> Semantics Ground Truth
    </td>
  </tr>
</table>

### Training Notes

The model was trained only for a short number of epochs and with a small batch-size on a small portion of the dataset for now.  
Despite that, the network already achieves strong qualitative results in predicting semantic labels across the scene.

To accelerate convergence, pretrained weights from the **S3DIS 3D Indoor Parsing dataset** were used as initialization.  
Since the SceneNN dataset has a different number of semantic classes (41 classes instead of 13), the final layer was modified to match the new output dimension, while the rest of the network retained the pretrained weights.
 

---



# Based On

This project is built on the PyTorch implementation of:

**PointNet++ (PointNet2)**  
[Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch)

and adapted for:

- [SceneNN dataset](https://hkust-vgd.github.io/scenenn/) with 41-class semantic segmentation  
- Custom visualization and inference pipeline


---


