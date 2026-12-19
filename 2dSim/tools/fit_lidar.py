#!/usr/bin/env python3
"""Measure the Go2's L1 lidar in a bag and compare it with go2_sim2d's fake_cloud model.

The numbers in go2_sim2d/fake_cloud.py (CloudParams) come from this script, run on
RosBag/go2_all_topics_6_10_11_28 (the only bag with both /utlidar/cloud and /utlidar/cloud_base)
and RosBag/2026-11-20/{sherch_1120_0945,Position_nav_lidar_test_1120_0909} (cloud_base only).

  python3 2dSim/tools/fit_lidar.py RosBag/go2_all_topics_6_10_11_28/go2_all_topics_6_10_11_28_0.mcap
  python3 2dSim/tools/fit_lidar.py RosBag/2026-11-20/sherch_1120_0945

Needs rosbag2_py (ROS sourced) and go2_sim2d on the path. Without ROS on the host, in the image:
  docker run --rm --security-opt label=disable -v $PWD:/repo:ro go2_sim2d:latest bash -c \
    '. /opt/ros/lyrical/setup.sh && . /ros2_ws/install/setup.sh && cd /repo && \
     python3 2dSim/tools/fit_lidar.py RosBag/go2_all_topics_6_10_11_28/go2_all_topics_6_10_11_28_0.mcap'
(a bag whose metadata.yaml names a file that was renamed: pass the .mcap file itself)

Prints, per bag:
  scan    points per /utlidar/cloud and /utlidar/cloud_base scan, rate, Go2 clock offset
  pattern step between consecutive points, points per line, azimuth step per line (sensor frame)
  filter  cloud_base as a subset of cloud: the crop box, the share kept by range, and the
          model's spacing rule applied to the same scans (count kept, same decision)
  floor   plane fit per scan: height, tilt (mean, std), residual spread by range, residual
          correlation along the scan (the direction noise model)
"""

import math
import sys

import numpy as np
import rosbag2_py
from nav_msgs.msg import Odometry  # noqa: F401  (registers the type for deserialize)
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2

from go2_sim2d.fake_cloud import CloudParams, _rpy, thin

DT = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}


def xyz(msg):
    d = np.dtype({'names': [f.name for f in msg.fields], 'formats': [DT[f.datatype] for f in msg.fields],
                  'offsets': [f.offset for f in msg.fields], 'itemsize': msg.point_step})
    a = np.frombuffer(bytes(msg.data), dtype=d, count=msg.width * msg.height)
    return np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)


def read(uri):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=uri, storage_id='mcap'),
           rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/utlidar/cloud', '/utlidar/cloud_base']))
    clouds = {'/utlidar/cloud': [], '/utlidar/cloud_base': []}
    while r.has_next():
        topic, data, t = r.read_next()
        m = deserialize_message(data, PointCloud2)
        clouds[topic].append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, t * 1e-9, xyz(m)))
    return clouds['/utlidar/cloud'], clouds['/utlidar/cloud_base']


def fit_plane(p):
    a = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    c, *_ = np.linalg.lstsq(a, p[:, 2], rcond=None)
    return c


def floor_fit(p, lidar, floor_z):
    r = np.linalg.norm(p[:, :2] - lidar[:2], axis=1)
    m = (np.abs(p[:, 2] - floor_z) < 0.1) & (r < 4.0)
    if m.sum() < 100:
        return None
    c = fit_plane(p[m])
    for _ in range(2):
        res = p[:, 2] - (c[0] * p[:, 0] + c[1] * p[:, 1] + c[2])
        m = (np.abs(res) < 0.06) & (r < 4.0)
        c = fit_plane(p[m])
    return c, p[:, 2] - (c[0] * p[:, 0] + c[1] * p[:, 1] + c[2]), m


def mad_std(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v)))) if len(v) else math.nan


def main():
    uri = sys.argv[1]
    params = CloudParams()
    lidar = np.array(params.mount_xyz)
    rot = _rpy(*params.mount_rpy)
    sensor, base = read(uri)
    print(f'== {uri}')
    n = np.array([len(c[2]) for c in base])
    stamps = np.array([c[0] for c in base])
    print(f'scan    cloud_base {len(base)} scans, {n.mean():.0f} points (p5 {np.percentile(n, 5):.0f}, '
          f'p95 {np.percentile(n, 95):.0f}), {1 / np.median(np.diff(stamps)):.2f} Hz, Go2 clock '
          f'{np.median([c[1] - c[0] for c in base]):.1f} s behind the recording PC')
    if sensor:
        ns = np.array([len(c[2]) for c in sensor])
        print(f'        cloud {ns.mean():.0f} +- {ns.std():.0f} points (model: {params.points} +- '
              f'{params.points_std:.0f})')
        steps, lines, dazs = [], [], []
        for _, _, p in sensor[:100]:
            u = p / np.linalg.norm(p, axis=1)[:, None]
            st = np.degrees(np.arccos(np.clip(np.sum(u[1:] * u[:-1], 1), -1, 1)))
            steps.append(st[st < 1.5])
            seg = np.split(np.arange(len(u)), np.flatnonzero(st > 1.5) + 1)
            long_ = [s for s in seg if len(s) > 100]
            lines += [len(s) for s in long_]
            az = np.array([math.degrees(math.atan2(u[s[0], 1], u[s[0], 0])) for s in long_])
            dazs += list(((np.diff(az) + 180) % 360) - 180)
        print(f'pattern step {np.median(np.concatenate(steps)):.3f} deg (model {params.scan_step_deg}), '
              f'{np.median(lines):.0f} points per line, azimuth step per line '
              f'{np.median(dazs):.2f} deg (model {params.line_step_deg})')

        # cloud_base as a subset of cloud: match the scans by stamp and the points exactly.
        by_stamp = {round(c[0], 6): c[2] @ rot.T + lidar for c in sensor}
        edges = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
        kept_n, all_n, model_n = np.zeros(8), np.zeros(8), np.zeros(8)
        crop_kept, crop_all, counts, same = 0, 0, [], []
        for st, _, q in base[:300]:
            p = by_stamp.get(round(st, 6))
            if p is None:
                continue
            k = np.zeros(len(p), bool)   # sensor points that are in cloud_base (within 1 mm)
            for i in range(0, len(q), 256):
                d2 = np.sum((q[i:i + 256, None, :] - p[None, :, :]) ** 2, axis=2)
                j = np.argmin(d2, axis=1)
                k[j[d2[np.arange(len(j)), j] < 1e-6]] = True
            crop = (p[:, 0] < params.crop_x_max) & (np.abs(p[:, 1]) < params.crop_half_width)
            crop_kept += k[crop].sum()
            crop_all += crop.sum()
            out = np.flatnonzero(~crop)
            model = np.zeros(len(p), bool)
            model[out[thin(p[out], params.min_spacing)]] = True
            counts.append((k.sum(), model.sum()))
            same.append(np.mean(model[out] == k[out]))
            b = np.digitize(np.linalg.norm(p - lidar, axis=1), edges) - 1
            for j in range(8):
                m = (b == j) & ~crop
                all_n[j] += m.sum()
                kept_n[j] += k[m].sum()
                model_n[j] += model[m].sum()
        counts = np.array(counts)
        print(f'filter  crop x < {params.crop_x_max}, |y| < {params.crop_half_width}: '
              f'{crop_kept / max(crop_all, 1) * 100:.2f} % of those points kept (model 0)')
        print('        kept by range from the lidar ' + ' '.join(
            f'{lo}-{hi}:{k / max(a, 1) * 100:.0f}%' for lo, hi, k, a in
            zip(edges[:-1], edges[1:], kept_n, all_n)))
        print('        model (same scans)           ' + ' '.join(
            f'{lo}-{hi}:{k / max(a, 1) * 100:.0f}%' for lo, hi, k, a in
            zip(edges[:-1], edges[1:], model_n, all_n)))
        print(f'        per scan: cloud_base {counts[:, 0].mean():.0f}, model {counts[:, 1].mean():.0f}; '
              f'same decision for {np.mean(same) * 100:.1f} % of the points')

    z0, px, py, res_r, ac = [], [], [], {}, []
    for _, _, p in base:
        f = floor_fit(p, lidar, params.floor_z)
        if f is None:
            continue
        c, res, m = f
        z0.append(c[2])
        px.append(math.degrees(math.atan(c[0])))
        py.append(math.degrees(math.atan(c[1])))
        r = np.linalg.norm(p - lidar, axis=1)
        for lo in (0.6, 1.0, 1.5, 2.5, 3.5):
            res_r.setdefault(lo, []).append(res[m & (r >= lo) & (r < lo * 1.4)])
    print(f'floor   z {np.median(z0):.3f} (model {params.floor_z}); dz/dx {np.mean(px):+.2f} deg, std '
          f'{np.std(px):.2f}; dz/dy {np.mean(py):+.2f}, std {np.std(py):.2f} (model {params.floor_pitch_deg:+.1f} '
          f'/ {params.floor_roll_deg:+.1f}, std {params.attitude_std_deg})')
    print('        residual spread ' + ' '.join(
        f'{lo}-{lo * 1.4:.1f}m:{mad_std(np.concatenate(v)) * 100:.2f}cm' for lo, v in res_r.items()))
    if sensor:
        for _, _, p in sensor[::10]:
            p = p @ rot.T + lidar
            f = floor_fit(p, lidar, params.floor_z)
            if f is None:
                continue
            _, res, m = f
            r = np.linalg.norm(p - lidar, axis=1)
            res = np.where(m & (r > 0.6) & (r < 3.0) & (np.abs(res) < 0.05), res, np.nan)
            a, b = res[:-1], res[1:]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 100:
                ac.append(np.corrcoef(a[ok], b[ok])[0, 1])
        print(f'        residual correlation with the next point {np.mean(ac):.2f} '
              f'(model angle_correlation {params.angle_correlation})')


if __name__ == '__main__':
    main()
