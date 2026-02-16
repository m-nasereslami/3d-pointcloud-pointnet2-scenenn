import os
import torch
import sys
import numpy as np
from data_utils.SceneNNDataset import SceneNNDataset

sys.path.append("Path to: Pointnet_Pointnet2_pytorch/models")

NYU40_NAMES = ["unknown","wall","floor","cabinet","bed","chair","sofa","table","door","window","bookshelf","picture","counter","blinds","desk","shelves","curtain","dresser","pillow","mirror","floor mat","clothes","ceiling","books","fridge","television","paper","towel","shower curtain","box","whiteboard","person","night stand","toilet","sink","lamp","bathtub","bag","structure","furniture","prop"]

def main():
    root = "Path to: scenenn_seg_76_raw/scenenn_dec24_data"
    scene_id = "005"

    NUM_CLASSES = 41
    NUM_POINT = 2048
    model_name = "pointnet2_sem_seg"
    ckpt_path = "log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth"

    ds = SceneNNDataset(root=root,scene_ids=[scene_id],num_points=NUM_POINT,block_size=2.0,stride=1.0,min_points_in_block=512)

    print("Blocks in this scene:",len(ds))

    import importlib
    MODEL = importlib.import_module(model_name)
    net = MODEL.get_model(NUM_CLASSES).cuda().eval()

    ckpt = torch.load(ckpt_path)
    net.load_state_dict(ckpt["model_state_dict"],strict=False)

    pts,gt = ds[0]
    pts = pts.unsqueeze(0).cuda()
    pts = pts.permute(0,2,1).contiguous()

    with torch.no_grad():
        pred,_ = net(pts)
        pred_cls = pred.argmax(-1).squeeze(0).cpu().numpy()

    gt = gt.numpy()

    print("GT unique:",np.unique(gt))
    print("PRED unique:",np.unique(pred_cls))

    for c in np.unique(pred_cls):
        name = NYU40_NAMES[c] if c < len(NYU40_NAMES) else str(c)
        print(f"pred {c:02d} {name:15s}: {(pred_cls==c).sum()} points")

if __name__ == "__main__":
    main()
