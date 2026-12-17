#!/usr/bin/env python3
"""
Waits for sam_listener_online_slam_node.py to finish its end-of-run analysis, then compares the
dead-reckoning, online (iSAM2 at the time of each update) and final (smoothed) trajectories that
it saved against the synthetic ground truth. Prints one summary line, appends it to
<output_dir>/summary.csv and shuts the launch down (the node is marked required).
"""
import math
import os
import time

import numpy as np
import rospy


def load(path):
    return np.atleast_2d(np.genfromtxt(path, delimiter=',', dtype=float))


def rmse_xy(est, gt):
    d = est[:, :2] - gt[:, :2]
    return float(math.sqrt(np.mean(np.sum(d * d, axis=1))))


def main():
    rospy.init_node('slam_evaluator')
    out = rospy.get_param('~output_dir')
    method = rospy.get_param('~method', '-')
    timeout = rospy.get_param('~timeout', 1800.0)
    done_marker = os.path.join(out, 'fig-position-error.png')

    deadline = time.time() + timeout
    while not os.path.exists(done_marker) and time.time() < deadline and not rospy.is_shutdown():
        time.sleep(1.0)
    time.sleep(2.0)

    summary = os.path.join(out, '..', 'summary.csv')
    if not os.path.exists(done_marker):
        line = f'{method},FAIL,no analysis output after {timeout:.0f} s'
    else:
        gt = load(os.path.join(out, 'analysis_gt.csv'))
        dr = load(os.path.join(out, 'analysis_dr.csv'))
        online = load(os.path.join(out, 'analysis_online.csv'))
        final = load(os.path.join(out, 'analysis_est.csv'))
        n = min(len(gt), len(dr), len(online), len(final))
        gt, dr, online, final = gt[:n], dr[:n], online[:n], final[:n]
        perf = load(os.path.join(out, 'performance_metrics.csv'))
        n_buoy = int(np.sum(perf[:, 2] == 1))
        n_rope = int(np.sum(perf[:, 2] == 2))
        end_dr = float(np.linalg.norm(dr[-1, :2] - gt[-1, :2]))
        end_final = float(np.linalg.norm(final[-1, :2] - gt[-1, :2]))
        line = (f'{method},OK,{n},{n_buoy},{n_rope},{rmse_xy(dr, gt):.3f},{rmse_xy(online, gt):.3f},'
                f'{rmse_xy(final, gt):.3f},{end_dr:.3f},{end_final:.3f},{float(np.mean(perf[:, 0])):.4f}')
    with open(summary, 'a') as f:
        f.write(line + '\n')
    print(f'[demo] {method}: {line}', flush=True)
    rospy.signal_shutdown('evaluation done')


if __name__ == '__main__':
    main()
