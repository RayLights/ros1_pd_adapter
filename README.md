# ros1_pd_adapter

ROS 1 (Noetic) nodes that apply the perturbations of [PerturbationDrive](https://github.com/RayLights/perturbation-drive) to live camera and LiDAR topics or to a bag file.

## Files

| File | Use |
|---|---|
| `src/thesis_new/src/perturbation_node.py` | Camera node, one perturbation |
| `src/thesis_new/src/lidar_perturbation_node.py` | LiDAR node, one perturbation |
| `src/thesis_new/src/process_bag.py` | Perturb the images of a bag file and measure the time per image |
| `src/thesis_new/src/plot_latency.py` | Chart of these times |
| `src/thesis_new/src/bev_test.py` | Experiment with camera and LiDAR in one callback |
| `move/lidar_perturbations.py` | LiDAR node with bounding boxes; the perturbation is chosen with `_perturbation_index:=N` |
| `move/live_img_perturbations.py` | Camera node with a list of perturbations |
| `move/lidar_test.sh` | Runs every LiDAR perturbation and measures its rate |

## Setup

1. Install ROS Noetic with `ros-noetic-ros-numpy` and `ros-noetic-jsk-recognition-msgs`.
2. Install PerturbationDrive in the same Python environment.
3. Build the workspace with `catkin_make` and run `source devel/setup.bash`.

Topics, perturbation and intensity are set at the top of each node. `installed_packages.txt` lists the packages of the original computer. It is the output of `pip list`, so pip cannot install from it.
