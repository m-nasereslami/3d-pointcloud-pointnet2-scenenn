import sys
import os
import open3d as o3d

def main():
    if len(sys.argv)<2:
        print("Usage: python visualize_ply.py <path_to_ply_file>")
        sys.exit(1)

    ply_path=sys.argv[1]

    if not os.path.exists(ply_path):
        print(f"Error: File '{ply_path}' not found.")
        sys.exit(1)

    pcd=o3d.io.read_point_cloud(ply_path)

    if len(pcd.points)==0:
        print("Warning: Loaded point cloud is empty.")
        sys.exit(1)

    print(f"Loaded: {ply_path}")
    print(f"Number of points: {len(pcd.points)}")

    o3d.visualization.draw_geometries([pcd],window_name="PLY Visualization")

if __name__=="__main__":
    main()
