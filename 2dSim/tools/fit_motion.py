#!/usr/bin/env python3
"""Fit the 2D sim's motion response (sim_node sport API parameters) to rosbags
of the real Go2.

Reads /api/sport/request (the commands) and /utlidar/robot_odom (what the
robot did) from rosbag2 .mcap files, fits per axis (vx, vy, wz)

    deadband, velocity_gain, max speed, response_time, max_accel

against the body velocity derived from the odom pose (the odom twist wobbles
with the gait), and reports how far off the current and fitted models end up
when the bags' commands are replayed open loop for 3 s.

Runs on the host, no ROS needed:
    pip install mcap mcap-ros2-support numpy scipy
    python3 2dSim/tools/fit_motion.py RosBag/2026-11-20/*/

Copy the printed parameters into go2_sim2d/sim_node.py.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

DT = 0.01
AXES = ('vx', 'vy', 'wz')
API_MOVE = 1008
# The values sim_node.py had before this calibration, and those it has now.
IDEAL = dict(gain=[1, 1, 1], deadband=[0, 0, 0], vmax=[0.6, 0.4, 1.6], tau=[0.1] * 3,
             accel=[0, 0, 0], clamp_command=True)
CURRENT = dict(gain=[0.82, 0.73, 0.86], deadband=[0.04, 0.06, 0.04], vmax=[0.6, 0.75, 1.6],
               tau=[0.14, 0.13, 0.03], accel=[2.0, 1.6, 1.7], clamp_command=False)


def read_bag(bag_dir):
    """(requests [t, api_id, x, y, z], odom [t, x, y, yaw]) or None without Move commands."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    req, odom = [], []
    for path in sorted(Path(bag_dir).glob('*.mcap')):
        with open(path, 'rb') as f:
            reader = make_reader(f, decoder_factories=[DecoderFactory()])
            for _, channel, msg, m in reader.iter_decoded_messages(
                    topics=['/api/sport/request', '/utlidar/robot_odom']):
                t = msg.log_time * 1e-9
                if channel.topic == '/api/sport/request':
                    x = y = z = 0.0
                    if m.header.identity.api_id == API_MOVE:
                        try:
                            p = json.loads(m.parameter)
                            x, y, z = (float(p.get(k, 0.0)) for k in 'xyz')
                        except (ValueError, TypeError, AttributeError):
                            continue
                    req.append((t, m.header.identity.api_id, x, y, z))
                else:
                    p, q = m.pose.pose.position, m.pose.pose.orientation
                    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
                    odom.append((t, p.x, p.y, yaw))
    req, odom = np.array(req), np.array(odom)
    if len(req) == 0 or not np.any(req[:, 1] == API_MOVE):
        return None
    return req, odom


def resample(req, odom):
    """Commands (zero-order hold, StopMove = 0), pose and pose-derived body velocity on a DT grid."""
    t = np.arange(max(req[0, 0], odom[0, 0]), min(req[-1, 0] + 3.0, odom[-1, 0]), DT)
    cmd = np.where(req[:, 1:2] == API_MOVE, req[:, 2:5], 0.0)
    cmd = cmd[np.searchsorted(req[:, 0], t, side='right') - 1]
    x, y = (np.interp(t, odom[:, 0], odom[:, i]) for i in (1, 2))
    yaw = np.interp(t, odom[:, 0], np.unwrap(odom[:, 3]))
    h = 10  # centred difference over 0.2 s: no lag
    def diff(a):
        return np.r_[np.full(h, np.nan), (a[2 * h:] - a[:-2 * h]) / (2 * h * DT), np.full(h, np.nan)]
    dx, dy = diff(x), diff(y)
    c, s = np.cos(yaw), np.sin(yaw)
    vel = np.stack([c * dx + s * dy, -s * dx + c * dy, diff(yaw)], 1)
    return dict(cmd=cmd, vel=vel, pose=np.stack([x, y, yaw], 1))


def respond(u, deadband, gain, vmax, tau, accel, clamp_command=False):
    """Velocity of one axis under command u, as sim_node.py computes it."""
    if clamp_command:
        u = np.clip(u, -vmax, vmax)
    goal = np.where(np.abs(u) < deadband, 0.0, np.clip(u * gain, -vmax, vmax))
    alpha = 1.0 - math.exp(-DT / tau) if tau > 0 else 1.0
    lim = accel * DT if accel > 0 else math.inf
    out = np.empty(len(u))
    v = 0.0
    for i, g in enumerate(goal):
        v += max(-lim, min(lim, alpha * (g - v)))
        out[i] = v
    return out


def model_velocity(cmd, m):
    return np.stack([respond(cmd[:, i], m['deadband'][i], m['gain'][i], m['vmax'][i], m['tau'][i],
                             m['accel'][i], m['clamp_command']) for i in range(3)], 1)


def fit_axis(runs, i):
    def cost(p):
        db, gain, vmax, tau, acc = np.abs(p)
        err = n = 0
        for r in runs:
            y = r['vel'][:, i]
            ok = ~np.isnan(y)
            err += np.sum((respond(r['cmd'][:, i], db, gain, vmax, tau, acc)[ok] - y[ok]) ** 2)
            n += ok.sum()
        return err / n
    start = [CURRENT[k][i] for k in ('deadband', 'gain', 'vmax', 'tau', 'accel')]
    res = minimize(cost, start, method='Nelder-Mead',
                   options=dict(maxiter=300, xatol=1e-3, fatol=1e-8))
    return np.abs(res.x), math.sqrt(res.fun)


def replay_error(runs, m, horizon=3.0):
    """Mean and p90 position (m) and yaw (deg) error after replaying commands open loop."""
    h = int(horizon / DT)
    pos, ang = [], []
    for r in runs:
        v, pose = model_velocity(r['cmd'], m), r['pose']
        moving = np.abs(r['cmd']).sum(1) > 0
        for s in range(0, len(v) - h, 100):
            if not moving[s:s + h].any():
                continue
            x, y, th = pose[s]
            for vx, vy, wz in v[s:s + h]:
                c, sn = math.cos(th), math.sin(th)
                x, y, th = x + (c * vx - sn * vy) * DT, y + (sn * vx + c * vy) * DT, th + wz * DT
            pos.append(math.hypot(x - pose[s + h, 0], y - pose[s + h, 1]))
            ang.append(abs((th - pose[s + h, 2] + math.pi) % (2 * math.pi) - math.pi))
    return np.mean(pos), np.percentile(pos, 90), math.degrees(np.mean(ang)), \
        math.degrees(np.percentile(ang, 90))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bags', nargs='+', help='rosbag2 directories (with .mcap files)')
    args = ap.parse_args()

    runs = []
    for bag in args.bags:
        data = read_bag(bag)
        print(f'{bag}: ' + ('no Move commands, skipped' if data is None else
                            f'{len(data[0])} requests, {len(data[1])} odom'))
        if data is not None:
            runs.append(resample(*data))
    if not runs:
        raise SystemExit('No bag with Move commands.')

    fitted = dict(CURRENT)
    print('\nFitted (deadband, velocity_gain, max speed, response_time, max_accel):')
    params = [fit_axis(runs, i) for i in range(3)]
    for key, j in (('deadband', 0), ('gain', 1), ('vmax', 2), ('tau', 3), ('accel', 4)):
        fitted[key] = [round(float(p[j]), 3) for p, _ in params]
    for i, (p, rmse) in enumerate(params):
        print(f'  {AXES[i]}: ' + ' '.join(f'{v:.3f}' for v in p) + f'   velocity rmse {rmse:.3f}')
    print(f"\n  velocity_gain {fitted['gain']}\n  deadband {fitted['deadband']}\n"
          f"  response_time {fitted['tau']}\n  max_accel {fitted['accel']}\n"
          f"  max_vx/vy/wz {fitted['vmax']} (a limit is only real if the bags drive into it)")

    print('\n3 s open-loop replay error: position mean / p90 (m), yaw mean / p90 (deg)')
    for name, m in (('ideal robot', IDEAL), ('sim_node.py now', CURRENT), ('fitted', fitted)):
        print(f'  {name:16s} {"%.3f / %.3f    %.1f / %.1f" % replay_error(runs, m)}')


if __name__ == '__main__':
    main()
