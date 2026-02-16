import sys
import numpy as np
import open3d as o3d
from plyfile import PlyData

def load_ply_xyz_rgb(ply_path:str):
    ply=PlyData.read(ply_path)
    v=ply["vertex"].data
    names=v.dtype.names

    xyz=np.stack([v["x"],v["y"],v["z"]],axis=1).astype(np.float32)

    if all(k in names for k in ("red","green","blue")):
        rgb=np.stack([v["red"],v["green"],v["blue"]],axis=1).astype(np.float32)
    elif all(k in names for k in ("r","g","b")):
        rgb=np.stack([v["r"],v["g"],v["b"]],axis=1).astype(np.float32)
    else:
        rgb=np.zeros_like(xyz,dtype=np.float32)

    if rgb.max()>1.5:
        rgb=np.clip(rgb/255.0,0.0,1.0)
    else:
        rgb=np.clip(rgb,0.0,1.0)

    return xyz,rgb

def main(ply_path):
    xyz,rgb=load_ply_xyz_rgb(ply_path)
    pcd=o3d.geometry.PointCloud()
    pcd.points=o3d.utility.Vector3dVector(xyz)
    pcd.colors=o3d.utility.Vector3dVector(rgb)

    print("Points:",xyz.shape[0])
    o3d.visualization.draw_geometries([pcd],window_name="SceneNN - RGB")
    o3d.io.write_point_cloud("ply-files/scene_GT_RGB.ply",pcd)

if __name__=="__main__":
    if len(sys.argv)<2:
        print("Usage: python vis_rgb.py /path/to/scene.ply")
        sys.exit(1)
    main(sys.argv[1])
