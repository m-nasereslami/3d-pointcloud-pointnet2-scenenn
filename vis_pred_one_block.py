import os
import numpy as np
import torch
import open3d as o3d
import sys

sys.path.insert(0,"Path to: Pointnet_Pointnet2_pytorch")
from Pointnet_Pointnet2_pytorch.data_utils.SceneNNDataset import SceneNNDataset

NYU40_COLORS=np.array([
    [96,96,96],
    [198,213,181],
    [164,181,215],
    [97,57,195],
    [90,200,86],
    [224,71,40],
    [213,201,63],
    [192,217,128],
    [212,150,51],
    [67,35,119],
    [97,113,222],
    [161,225,66],
    [112,224,170],
    [227,60,126],
    [74,152,112],
    [186,73,225],
    [122,218,223],
    [215,70,84],
    [89,148,207],
    [167,71,33],
    [180,108,207],
    [101,130,50],
    [214,105,165],
    [48,65,36],
    [202,153,211],
    [137,99,42],
    [96,92,156],
    [225,131,87],
    [49,32,65],
    [212,126,132],
    [130,53,111],
    [212,176,127],
    [157,48,85],
    [94,153,161],
    [125,44,38],
    [220,182,191],
    [74,35,37],
    [207,62,178],
    [63,84,106],
    [110,123,97],
    [140,99,101],
],dtype=np.float32)/255.0

def load_model(model_name:str,checkpoint_path:str,num_classes:int=41,device="cuda"):
    import importlib
    MODEL=importlib.import_module(f"models.{model_name}")

    model=MODEL.get_model(num_classes).to(device)
    ckpt=torch.load(checkpoint_path,map_location=device)
    state=ckpt.get("model_state_dict",ckpt)

    missing,unexpected=model.load_state_dict(state,strict=False)
    if missing:
        print("Missing keys:",missing[:5],"..." if len(missing)>5 else "")
    if unexpected:
        print("Unexpected keys:",unexpected[:5],"..." if len(unexpected)>5 else "")

    model.eval()
    return model

@torch.no_grad()
def predict_one_block(model,ds:SceneNNDataset,block_index:int,device="cuda"):
    scene_idx,idx,center_xy=ds.blocks[block_index]
    s=ds.scenes[scene_idx]
    xyz=s["xyz"]
    rgb=s["rgb"]
    labels=s["labels"]

    if idx.size>=ds.num_points:
        choice=np.random.choice(idx,ds.num_points,replace=False)
    else:
        choice=np.random.choice(idx,ds.num_points,replace=True)

    xyz_sel_global=xyz[choice].copy()
    gt_sel=labels[choice].copy()

    xyz_sel_centered=xyz_sel_global.copy()
    xyz_sel_centered[:,0]-=center_xy[0]
    xyz_sel_centered[:,1]-=center_xy[1]

    coord_max=s["coord_max"]
    rgb_sel=rgb[choice].copy()
    norm_xyz=xyz_sel_global/coord_max
    pts9=np.concatenate([xyz_sel_centered,rgb_sel,norm_xyz],axis=1).astype(np.float32)

    pts_t=torch.from_numpy(pts9).unsqueeze(0).to(device)
    pts_t=pts_t.transpose(2,1).contiguous()

    out,_=model(pts_t)
    pred=out.argmax(dim=-1).squeeze(0).cpu().numpy().astype(np.int64)

    return xyz_sel_centered,gt_sel,pred

def main():
    root="Path to: scenenn_dec24_data"
    scene_id="014"
    model_name="pointnet2_sem_seg"
    checkpoint="Path to: Pointnet_Pointnet2_pytorch/log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth"
    block_index=0

    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Device:",device)

    ds=SceneNNDataset(root=root,scene_ids=[scene_id],num_points=4096,block_size=2.0,stride=1.0,min_points_in_block=512)

    ds.num_points=50000

    print("Blocks in this scene:",len(ds))
    if block_index<0 or block_index>=len(ds):
        raise ValueError(f"block_index must be in [0, {len(ds)-1}]")

    model=load_model(model_name,checkpoint,num_classes=41,device=device)

    xyz_centered,gt,pred=predict_one_block(model,ds,block_index,device=device)

    pred=np.clip(pred,0,40)
    colors=NYU40_COLORS[pred]

    print("PRED unique:",np.unique(pred))

    pcd=o3d.geometry.PointCloud()
    pcd.points=o3d.utility.Vector3dVector(xyz_centered.astype(np.float64))
    pcd.colors=o3d.utility.Vector3dVector(colors.astype(np.float64))

    o3d.visualization.draw_geometries([pcd],window_name=f"PRED (aligned local) scene {scene_id} block {block_index}")

if __name__=="__main__":
    main()
