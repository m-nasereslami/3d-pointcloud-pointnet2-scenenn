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
def predict_whole_scene(model,ds,scene_idx=0,device="cuda"):
    s=ds.scenes[scene_idx]
    xyz_global=s["xyz"]
    P=xyz_global.shape[0]
    C=41
    votes=np.zeros((P,C),dtype=np.int32)

    for bi,(sidx,idx,center_xy) in enumerate(ds.blocks):
        if sidx!=scene_idx:
            continue

        xyz_sel=s["xyz"][idx].copy()
        rgb_sel=s["rgb"][idx].copy()
        coord_max=s["coord_max"]

        centered=xyz_sel.copy()
        centered[:,0]-=center_xy[0]
        centered[:,1]-=center_xy[1]
        normed=xyz_sel/coord_max
        pts=np.concatenate([centered,rgb_sel,normed],axis=1).astype(np.float32)

        N=pts.shape[0]
        chunk=2048

        for start in range(0,N,chunk):
            end=min(start+chunk,N)
            pts_chunk=pts[start:end]
            idx_chunk=idx[start:end]

            inp=torch.from_numpy(pts_chunk).unsqueeze(0).to(device)
            inp=inp.transpose(2,1).contiguous()

            out,_=model(inp)
            pred=out.argmax(dim=-1).squeeze(0).cpu().numpy()

            votes[idx_chunk,pred]+=1

    pred_global=votes.argmax(axis=1).astype(np.int64)
    return xyz_global,pred_global

def main():
    root="Path to: scenenn_dec24_data"
    scene_id="014"
    model_name="pointnet2_sem_seg"
    checkpoint="Path to: Pointnet_Pointnet2_pytorch/log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth"

    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Device:",device)

    ds=SceneNNDataset(root=root,scene_ids=[scene_id],num_points=4096,block_size=2.0,stride=1.0,min_points_in_block=128)

    model=load_model(model_name,checkpoint,num_classes=41,device=device)

    xyz_global,pred_global=predict_whole_scene(model,ds,scene_idx=0,device=device)

    pred_global=np.clip(pred_global,0,40)
    colors=NYU40_COLORS[pred_global]

    print("PRED unique:",np.unique(pred_global))

    pcd=o3d.geometry.PointCloud()
    pcd.points=o3d.utility.Vector3dVector(xyz_global.astype(np.float64))
    pcd.colors=o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.visualization.draw_geometries([pcd],window_name="Scene prediction (full)")
    o3d.io.write_point_cloud("ply-files/scene_prediction.ply",pcd)

if __name__=="__main__":
    main()
