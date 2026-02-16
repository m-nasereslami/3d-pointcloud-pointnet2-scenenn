import sys
import numpy as np
import open3d as o3d
from plyfile import PlyData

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

def load_ply_xyz_and_nyu(ply_path:str):
    ply=PlyData.read(ply_path)
    v=ply["vertex"].data
    names=v.dtype.names

    xyz=np.stack([v["x"],v["y"],v["z"]],axis=1).astype(np.float32)

    if "nyu_class" not in names:
        raise ValueError(f"'nyu_class' not found in {ply_path}. Available: {names}")

    nyu=v["nyu_class"]

    decoded=np.array([
        int(x.decode("utf-8").strip()) if isinstance(x,(bytes,bytearray)) else int(str(x).strip())
        for x in nyu
    ],dtype=np.int64)

    decoded=np.clip(decoded,0,40)
    return xyz,decoded

def main(ply_path):
    xyz,nyu=load_ply_xyz_and_nyu(ply_path)
    colors=NYU40_COLORS[nyu]

    print("Points:",xyz.shape[0])
    print("Unique NYU40 labels:",np.unique(nyu))

    pcd=o3d.geometry.PointCloud()
    pcd.points=o3d.utility.Vector3dVector(xyz)
    pcd.colors=o3d.utility.Vector3dVector(colors.astype(np.float64))

    o3d.visualization.draw_geometries([pcd],window_name="SceneNN - NYU40 labels")
    o3d.io.write_point_cloud("ply-files/scene_GT_semantics.ply",pcd)

if __name__=="__main__":
    if len(sys.argv)<2:
        print("Usage: python vis_nyu40.py /path/to/scene.ply")
        sys.exit(1)
    main(sys.argv[1])
