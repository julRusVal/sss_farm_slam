---
venue: IROS
year: 2025
repo: julRusVal__sss_farm_slam
url: https://github.com/julRusVal/sss_farm_slam
commit: 1572056
paper: Side Scan Sonar-based SLAM for Autonomous Algae Farm Monitoring
languages: Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.bash, docker/sss_farm_slam_demo/ (farm_sim_node.py, evaluate_node.py, launch/demo.launch), docker/stubs/smarc_msgs, docker/stubs/python/sss_object_detection
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: "synthetic (lawnmower SSS survey over the real farm geometry from algae_map_markers.py, generated in the container; the Zenodo rosbag 17246234 is access-restricted)"
demo: "unmodified online iSAM2 SLAM node (sam_listener_online_slam_node.py) with the IROS method 1/2/3 parameters, fed by a synthetic survey (GT, biased DR, buoy/rope SSS detections); evaluator compares DR / online / final trajectories with GT"
run_command: docker build --progress=plain -t osrr/julrusval__sss_farm_slam:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=65 --name osrr_sssfarm osrr/julrusval__sss_farm_slam:demo
result: partial
result_detail: "Synthetic 265 s survey, 221 poses, 18 buoy + 101 rope detections: position RMSE vs GT DR 1.91 m -> final method 1 5.63 m, method 2 (proposed) 1.01 m, method 3 0.99 m; RESULT: PASS. Real survey bag restricted, so no paper numbers compared"
fixes: "stub smarc_msgs/Sidescan msg and sss_object_detection.consts.ObjectID (SMaRC packages not vendored in the repo); helper catkin packages symlinked next to sam_slam (catkin does not search nested packages); gtsam==4.2 cp38 wheel; MPLBACKEND=Agg; synthetic publisher replaces rosbag/SMaRC map and detector nodes; map markers republished at 1 Hz (rope priors are only set after the buoys arrive); IROS method 1 run without swath batching (needs bag sequence ids)"
image_size: 3.07 GB
build_minutes: 2
work_minutes: 115
date: "2026-12-17"
---

## Summary

`sam_slam` is a ROS 1 (Python) package. Its online GTSAM/iSAM2 SLAM node fuses dead reckoning with
side-scan-sonar detections of buoys and ropes in a kelp farm. In the proposed method (IROS method 2),
every rope detection is its own landmark, with a prior shaped like the rope. The paper's
experiment replays a real SAM AUV survey. That survey is published as Zenodo record 17246234, but the
record is **access-restricted** (`access_right: restricted`, no files listed), so it cannot be
downloaded without an approved request.

The package and its unmodified online SLAM node run in a ROS Noetic container. The input comes from a
synthetic survey that I wrote. It uses the real farm geometry (6 GPS buoys and 3 ropes from
`algae_map_markers.py`), a lawnmower path, a dead-reckoning track with heading drift and speed-scale
error, noisy buoy priors, and side-scan rope/buoy detections in `sam/base_link`. The SLAM node runs
three times with the parameters of `launch/experiments/iros_method_{1,2,3}.launch`. After each run, its
own end-of-run analysis writes the trajectory CSVs and figures, and an evaluator node computes the
position RMSE against ground truth.

On this data, both method 2 (proposed) and method 3 (buoys only) halve the DR RMSE. Method 1 (one
landmark per rope, the baseline) diverges. Methods 2 and 3 are within about 2 cm of each other, so
this scenario does not show the paper's advantage for method 2. The result is `partial`: the pipeline
runs end to end, but on synthetic data, and no paper numbers were compared.

## Repository

- `scripts/sam_listener_online_slam_node.py` is the main node. `src/sam_slam_utils/sam_slam_ros_classes.py`
  holds the listener (topics, rate limiting) and `sam_slam_proc_classes.py` holds `online_slam_2d`
  (iSAM2, data association, rope priors) and `analyze_slam` (CSV and figure outputs).
- The launch files expect the real rosbag and the SMaRC packages `sss_object_detection` (detector, and
  the `ObjectID` enum imported by sam_slam), `sam_dead_reckoning` and `smarc_msgs` (Sidescan msg),
  plus RViz. None of these are in the repo.
- `processing scripts/plot_ate_error_iros.py` computes the paper's ATE from `processing scripts/data/iros_method_*`
  outputs, which are not in the repo.
- No Dockerfile, tests or sample data are included. `data/` holds only a README.

## Steps

1. Read the README, the data docs, the launch files and the node/listener/graph classes. Checked Zenodo
   17246234 through the API: `access_right: restricted`, `files: []`. The only real input is not
   downloadable.
2. Chose to drive the real node through its real-data topic interface (`simulated_data=False`: GT on
   `/sam/dr/gps_odom`, DR on `/sam/dr/odom`, buoy/rope map markers on `/sam/real/*`, detections as
   `vision_msgs/Detection2DArray` on `/sam/payload/sidescan/detection_hypothesis`, TF map->sam/base_link),
   using sim time.
3. Dockerfile: `ros:noetic-ros-base-focal`, apt for tf/tf2_geometry_msgs/vision_msgs/scipy/matplotlib/
   networkx/opencv, and `pip install gtsam==4.2` (cp38 wheel, works with the system numpy 1.17).
   Stubs: `smarc_msgs/Sidescan` (header, port/starboard uint8[]) and `sss_object_detection.consts.ObjectID`
   (NADIR 0, ROPE 1, BUOY 2, PIPE 3, matching the code comments).
4. First build: catkin found only `sam_slam`, so `No module named 'smarc_msgs'`. Catkin does not look for
   packages nested inside another package's folder. Fix: symlink `docker/stubs/smarc_msgs` and
   `docker/sss_farm_slam_demo` into `/catkin_ws/src`.
5. First run of method 2: PASS (DR 1.90 m -> final 1.01 m). Node output was buffered, so I added
   `PYTHONUNBUFFERED=1` and filtered the `TF_REPEATED_DATA` warnings. Those come from the node's own
   `estimated/base_link` broadcast at identical sim stamps and are harmless.
6. Run of all three methods: method 1 diverged in one run (5.6 m) and gave 1.01 m in another.
   Investigation: the rope markers were latched once. When they arrived before the buoy markers,
   `rope_setup()` returned -1 and was never retried. The node then fell back to "naive" rope priors at
   the buoy centroid, and `save_rope_info` raised `TypeError: iteration over a 0-d array`
   (rope_infos None). Fix in the simulator: republish the buoy and rope markers at 1 Hz, as
   `algae_map_markers.py` does. After the fix, `Rope setup: Complete` appears in all 3 runs, there are no
   exceptions, and method 1 consistently gives ~5.6 m.
7. Pass criterion: every method reaches its analysis, and the proposed method 2 has final RMSE below
   DR. Method 1 is the baseline that the paper reports as worse, so it is not required to beat DR.
   Verified that the default `docker run` (non-root user `slam`) runs all three methods (~22 min wall
   with `--cpus=3`).

Resources: every container ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (CPU only). The
build uses `catkin_make -j3` / `MAKEFLAGS=-j3`.

## Result

Final default run (`docker run --rm ... osrr/julrusval__sss_farm_slam:demo`):

```
[INFO] [farm_sim] survey finished: 101 rope and 18 buoy detections published; final DR error 3.6 m
Rope setup: Complete            (x3)
[demo] ===== summary (position RMSE vs ground truth, metres) =====
method    status  poses  buoy_det  rope_det  rmse_dr  rmse_online  rmse_final  end_err_dr  end_err_final  mean_update_s
method_1  OK      221    18        101       1.912    5.348        5.634       3.512       18.443         0.0118
method_2  OK      221    18        101       1.916    1.003        1.013       3.556       1.646          0.0105
method_3  OK      222    18        101       1.922    1.016        0.991       3.736       1.720          0.0167
[demo] 3/3 methods produced trajectories; final RMSE below dead reckoning: method_2, method_3
[demo] lowest final RMSE: method_3 (0.991 m)
[demo] RESULT: PASS
```

Each method's output directory also contains the node's own `fig-final.png`, `fig-online.png`,
`fig-position-error.png` and `analysis_*.csv`. In method 1, `fig-final.png` shows the estimated buoys
pulled about 3 m off their priors (buoy RMSE 2.88 m).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/julRusVal__sss_farm_slam.git
cd julRusVal__sss_farm_slam
docker build -t sss_farm_slam .
docker run --rm sss_farm_slam                                            # methods 1, 2, 3 (~20 min)
docker run --rm sss_farm_slam /catkin_ws/src/sam_slam/docker/run_demo.bash 2   # one method
mkdir -p out && docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e SSS_DEMO_OUTPUT=/out \
    -v "$PWD/out:/out" sss_farm_slam                                     # keep CSVs and figures
```

Options: `SSS_DEMO_SEED` (default 0) and `SSS_DEMO_RTF` (real-time factor, default 1.0; higher values
can make the node drop detections while it is busy).

## Limitations / notes

- The paper's real survey bag (Zenodo 17246234) is restricted, so the paper's HIL results and ATE tables
  were not reproduced. All numbers above are on synthetic data with my own noise levels: 0.04 deg/s
  heading drift, 3 % speed-scale error, 0.3 m detection noise, 0.5 m buoy-prior noise, 80 %/90 %
  rope/buoy detection probability.
- On this synthetic data, the proposed method 2 is no better than buoys only (method 3). Both beat DR,
  and both clearly beat the single-landmark-per-rope baseline (method 1). The paper's claim that method 2
  is the best of the three is therefore only partly reflected here.
- IROS method 1 also uses `batch_by_swath` with manual swath and buoy associations keyed to rosbag
  sequence ids. Those ids do not exist for synthetic data, so swath batching was turned off, buoy data
  association was automatic (`manual_associations=False`), and the rope detections were batched by line.
- Results depend somewhat on timing: the listener rate-limits with `rospy.Time.now()` and drops
  updates while the graph is busy. Repeated runs vary by a few cm for methods 2 and 3.
- Upstream issue found while building the demo: if the rope markers arrive before the buoy markers,
  `rope_setup()` prints "waiting for buoys" and returns -1, and nothing retries it after the buoys
  arrive, so with a single latched publication the rope priors are never set; `save_rope_info` then
  crashes. Both are harmless with a periodically republishing map node. Also, `rope_callback` stores `[end.x, end.x]` for map-frame ropes
  (a typo; unused when `rope_buoy_ind` is set).
- The SMaRC detector and DR packages are replaced by stubs and by the simulator. No SSS image processing
  (`sss_real_image_process.py`, `sam_slam_mapping.py`) is exercised.

## Reviewer note (2026-12-17)

Checked in the source and logs:
- The Zenodo record 17246234 page shows the files as restricted, with a login link, so the survey rosbag can't be downloaded without an approved request.
- The rope bug is real. src/sam_slam_utils/sam_slam_ros_classes.py:961 stores `[marker_end.pose.position.x, marker_end.pose.position.x]`; the second value should be `.y`.
- run_final.log ends: 3 of 3 methods produced trajectories; method_2 and method_3 are below dead reckoning; lowest is method_3 at 0.991 m; `[demo] RESULT: PASS`.
- Only untracked files were added to the repo.

The result stays partial: the input was a synthetic survey with noise levels the agent chose, and no paper numbers were compared. On this data, methods 2 and 3 are within about 2 cm of each other, so the paper's ranking of method 2 first isn't confirmed.
