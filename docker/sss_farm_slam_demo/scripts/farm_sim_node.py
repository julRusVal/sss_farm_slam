#!/usr/bin/env python3
"""
Synthetic algae-farm side-scan sonar survey for the sam_slam online SLAM node.

The real survey (Zenodo record 17246234) is access-restricted, so this node stands in for
`rosbag play` + the SMaRC GPS/buoy map node + the SSS detector. It publishes, in sim time
(it also drives /clock), the topics that sam_slam_listener subscribes to in "real data" mode:

  /sam/dr/gps_odom                         nav_msgs/Odometry      ground truth (map frame)
  /sam/dr/odom                             nav_msgs/Odometry      dead reckoning (biased heading, scale error)
  /sam/real/marked_positions               MarkerArray            surveyed buoy positions (noisy priors)
  /sam/real/rope_outer_marker              MarkerArray            rope end points
  /sam/payload/sidescan/detection_hypothesis  Detection2DArray    rope / buoy detections in sam/base_link
  TF map -> sam/base_link                                         dead-reckoning pose

Farm geometry: the six buoys of algae_map_markers.py (GPS lat/lon converted to local metres),
ropes [[0, 5], [1, 4], [2, 3]] as in sam_listener_online_slam_node.py.
The vehicle flies a lawnmower survey with one pass per lane, parallel to the ropes.
"""
import math
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

ROPE = 1
BUOY = 2

BUOY_LATS = [58.2508586667, 58.25076345, 58.2506673333, 58.2507919833, 58.2509016, 58.25101055]
BUOY_LONS = [11.4514784167, 11.45136245, 11.4512373833, 11.4508920167, 11.45100355, 11.4511224667]
ROPES = [[0, 5], [1, 4], [2, 3]]


def farm_buoys():
    lat0 = float(np.mean(BUOY_LATS))
    lon0 = float(np.mean(BUOY_LONS))
    m_per_deg = 111320.0
    xs = [(lon - lon0) * m_per_deg * math.cos(math.radians(lat0)) for lon in BUOY_LONS]
    ys = [(lat - lat0) * m_per_deg for lat in BUOY_LATS]
    return np.column_stack((xs, ys))


def build_path(buoys, margin, step):
    """Lawnmower path: one straight pass per lane (outside, between ropes, outside), semicircle turns."""
    a, b = buoys[ROPES[0][0]], buoys[ROPES[0][1]]
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    offsets = sorted(float(np.mean([buoys[i] @ n for i in r])) for r in ROPES)
    gaps = np.diff(offsets)
    lanes = [offsets[0] - gaps[0] / 2] + [offsets[i] + gaps[i] / 2 for i in range(len(gaps))] \
        + [offsets[-1] + gaps[-1] / 2]
    along = buoys @ u
    s0, s1 = along.min() - margin, along.max() + margin

    pts = []
    direction = 1
    for k, lane in enumerate(lanes):
        start, end = (s0, s1) if direction > 0 else (s1, s0)
        for s in np.arange(start, end, direction * step):
            pts.append(s * u + lane * n)
        if k + 1 < len(lanes):
            radius = (lanes[k + 1] - lane) / 2.0
            centre = end * u + (lane + radius) * n
            for phi in np.arange(0.0, math.pi, step / radius):
                pts.append(centre + radius * (direction * math.sin(phi) * u - math.cos(phi) * n))
        direction = -direction
    pts = np.array(pts)
    heading = np.arctan2(np.gradient(pts[:, 1]), np.gradient(pts[:, 0]))
    return pts, np.unwrap(heading)


def yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def odom_msg(stamp, x, y, yaw, child):
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = 'map'
    msg.child_frame_id = child
    msg.pose.pose.position.x = x
    msg.pose.pose.position.y = y
    q = yaw_quat(yaw)
    (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
     msg.pose.pose.orientation.z, msg.pose.pose.orientation.w) = q
    return msg


def marker(stamp, idx, x, y):
    m = Marker()
    m.header.stamp = stamp
    m.header.frame_id = 'map'
    m.id = idx
    m.type = Marker.SPHERE
    m.action = Marker.ADD
    m.pose.position.x = x
    m.pose.position.y = y
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = m.scale.z = 1.0
    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
    return m


def ray_segment(p, d, a, b):
    """Signed distance t along ray p + t d to segment [a, b], or None."""
    e = b - a
    den = d[0] * (-e[1]) - d[1] * (-e[0])
    if abs(den) < 1e-9:
        return None
    w = a - p
    t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
    s = (d[0] * w[1] - d[1] * w[0]) / den
    if 0.0 <= s <= 1.0:
        return t
    return None


def main():
    rospy.init_node('farm_sim')
    rng = np.random.default_rng(rospy.get_param('~seed', 0))
    speed = rospy.get_param('~speed', 1.2)                  # m/s
    dt = rospy.get_param('~dt', 0.1)                        # s, odometry period
    ping_period = rospy.get_param('~detection_period', 1.0)  # s, detector output period
    rate_factor = rospy.get_param('~real_time_factor', 1.0)
    max_range = rospy.get_param('~sss_max_range', 20.0)
    min_range = rospy.get_param('~sss_min_range', 2.0)
    det_sigma = rospy.get_param('~detection_sigma', 0.3)
    p_rope = rospy.get_param('~rope_detection_prob', 0.8)
    p_buoy = rospy.get_param('~buoy_detection_prob', 0.9)
    gyro_bias = math.radians(rospy.get_param('~heading_drift_deg_per_s', 0.04))
    speed_scale = rospy.get_param('~speed_scale_error', 0.03)
    buoy_prior_sigma = rospy.get_param('~buoy_prior_sigma', 0.5)

    buoys = farm_buoys()
    surveyed = buoys + rng.normal(0.0, buoy_prior_sigma, buoys.shape)
    path, heading = build_path(buoys, margin=10.0, step=speed * dt)

    clock_pub = rospy.Publisher('/clock', Clock, queue_size=10)
    gt_pub = rospy.Publisher('/sam/dr/gps_odom', Odometry, queue_size=50)
    dr_pub = rospy.Publisher('/sam/dr/odom', Odometry, queue_size=50)
    buoy_pub = rospy.Publisher('/sam/real/marked_positions', MarkerArray, queue_size=1, latch=True)
    rope_pub = rospy.Publisher('/sam/real/rope_outer_marker', MarkerArray, queue_size=1, latch=True)
    det_pub = rospy.Publisher('/sam/payload/sidescan/detection_hypothesis', Detection2DArray, queue_size=10)
    tf_br = tf2_ros.TransformBroadcaster()

    sim_t = 1.0

    def tick():
        clock_pub.publish(Clock(clock=rospy.Time.from_sec(sim_t)))
        time.sleep(dt / rate_factor)

    # Let the SLAM node come up and subscribe (it only acts on received messages).
    wall_deadline = time.time() + 60.0
    while (det_pub.get_num_connections() == 0 or dr_pub.get_num_connections() == 0) \
            and time.time() < wall_deadline and not rospy.is_shutdown():
        tick()
    for _ in range(20):
        tick()
        sim_t += dt

    buoy_msg = MarkerArray(markers=[marker(rospy.Time.from_sec(sim_t), i, *surveyed[i])
                                    for i in range(len(surveyed))])
    rope_msg = MarkerArray()
    for r in ROPES:
        for end in r:
            rope_msg.markers.append(marker(rospy.Time.from_sec(sim_t), len(rope_msg.markers), *surveyed[end]))

    def publish_map():
        # Republished periodically like algae_map_markers.py: the listener sets up the rope priors
        # only once the buoys are known, so a single rope message may arrive too early.
        buoy_pub.publish(buoy_msg)
        rope_pub.publish(rope_msg)

    for k in range(30):
        if k % 10 == 0:
            publish_map()
        tick()
        sim_t += dt

    rospy.loginfo('[farm_sim] path: %d samples, %.0f m, %.0f s', len(path), len(path) * speed * dt, len(path) * dt)
    dr_xy = path[0].copy()
    dr_yaw = float(heading[0])
    next_ping = sim_t + ping_period
    ping = 0
    counts = {'rope': 0, 'buoy': 0}
    for k in range(len(path)):
        if rospy.is_shutdown():
            return
        stamp = rospy.Time.from_sec(sim_t)
        gx, gy = path[k]
        gyaw = float(heading[k])
        if k > 0:
            dr_yaw += (heading[k] - heading[k - 1]) + gyro_bias * dt + rng.normal(0.0, math.radians(0.02))
            dr_xy = dr_xy + speed * dt * (1.0 + speed_scale) * np.array([math.cos(dr_yaw), math.sin(dr_yaw)])

        gt_pub.publish(odom_msg(stamp, gx, gy, gyaw, 'gt/sam/base_link'))
        tfm = TransformStamped()
        tfm.header.stamp = stamp
        tfm.header.frame_id = 'map'
        tfm.child_frame_id = 'sam/base_link'
        tfm.transform.translation.x, tfm.transform.translation.y = float(dr_xy[0]), float(dr_xy[1])
        q = yaw_quat(dr_yaw)
        (tfm.transform.rotation.x, tfm.transform.rotation.y,
         tfm.transform.rotation.z, tfm.transform.rotation.w) = q
        tf_br.sendTransform(tfm)
        dr_pub.publish(odom_msg(stamp, float(dr_xy[0]), float(dr_xy[1]), dr_yaw, 'sam/base_link'))

        if k % int(round(1.0 / dt)) == 0:
            publish_map()

        if sim_t >= next_ping:
            next_ping += ping_period
            ping += 1
            p = np.array([gx, gy])
            fwd = np.array([math.cos(gyaw), math.sin(gyaw)])
            left = np.array([-fwd[1], fwd[0]])
            dets = []
            # Buoys passing abeam during this ping interval
            for i, bpos in enumerate(buoys):
                rel = bpos - p
                ax, ay = rel @ fwd, rel @ left
                if abs(ax) <= speed * ping_period / 2 and min_range <= abs(ay) <= max_range \
                        and rng.random() < p_buoy:
                    dets.append((BUOY, ax, ay))
            # Ropes: nearest rope crossing the across-track beam, port and starboard
            hits = {}
            for r in ROPES:
                t = ray_segment(p, left, buoys[r[0]], buoys[r[1]])
                if t is None or not min_range <= abs(t) <= max_range:
                    continue
                side = t > 0
                if side not in hits or abs(t) < abs(hits[side]):
                    hits[side] = t
            for t in hits.values():
                if rng.random() < p_rope:
                    dets.append((ROPE, 0.0, t))
            if dets:
                msg = Detection2DArray()
                msg.header.stamp = stamp
                msg.header.frame_id = 'sam/base_link'
                for obj, ax, ay in dets:
                    hyp = ObjectHypothesisWithPose()
                    hyp.id = obj
                    hyp.score = float(ping)  # sam_slam reads the detector sequence id from the score
                    hyp.pose.pose.position.x = ax + rng.normal(0.0, det_sigma)
                    hyp.pose.pose.position.y = ay + rng.normal(0.0, det_sigma)
                    hyp.pose.pose.orientation.w = 1.0
                    d = Detection2D()
                    d.header = msg.header
                    d.results.append(hyp)
                    msg.detections.append(d)
                    counts['rope' if obj == ROPE else 'buoy'] += 1
                det_pub.publish(msg)
        tick()
        sim_t += dt

    rospy.loginfo('[farm_sim] survey finished: %d rope and %d buoy detections published; final DR error %.2f m',
                  counts['rope'], counts['buoy'], float(np.linalg.norm(dr_xy - path[-1])))
    # Keep the clock running (no odometry) so the listener times out and runs its analysis;
    # the evaluator node ends the launch once the results are written.
    while not rospy.is_shutdown():
        tick()
        sim_t += dt


if __name__ == '__main__':
    main()
