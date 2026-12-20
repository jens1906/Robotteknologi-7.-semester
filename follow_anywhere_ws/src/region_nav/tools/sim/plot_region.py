# plot.py TRACE WORLD T OUT : region at time T over the world (run in the image: needs go2_sim2d)
import json, math, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from go2_sim2d.world import World
from go2_sim2d.geometry import Box
tr = json.load(open(sys.argv[1])); w = World(sys.argv[2]); T = float(sys.argv[3])
f = min(tr, key=lambda e: abs(e['t'] - T)); x, y, yaw = f['pose']; c, s = math.cos(yaw), math.sin(yaw)
W = lambda p: (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1])
fig, ax = plt.subplots(figsize=(8, 8))
for sh in w.static_shapes:
    k = sh.corners() if isinstance(sh, Box) else sh.corners(48); ax.fill(k[:, 0], k[:, 1], color='0.4')
poly = np.array([W(p) for p in f['poly']]); ax.fill(poly[:, 0], poly[:, 1], color='g', alpha=0.25, label=f"region ({len(f['lines'])} lines, it {f['it']})")
r = np.array([W(p) for p in f['rect']] + [W(f['rect'][0])]); ax.plot(r[:, 0], r[:, 1], 'y-', lw=2, label='rectangle')
e = f['ell']; a = np.linspace(0, 2 * math.pi, 60)
ep = np.array([W((e[0] + e[2] * math.cos(t) + e[3] * math.sin(t), e[1] + e[3] * math.cos(t) + e[4] * math.sin(t))) for t in a]); ax.plot(ep[:, 0], ep[:, 1], 'c-', label='ellipse')
ax.plot(x, y, 'k^', ms=12); ax.arrow(x, y, 0.5 * c, 0.5 * s, head_width=0.1)
if f['leader']: ax.plot(*f['leader'], 'o', color='orange', ms=12, label='leader')
ax.set_xlim(x - 4, x + 4); ax.set_ylim(y - 4, y + 4); ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend(loc='upper left')
ax.set_title(f"{sys.argv[2]} t={f['t']} s robot ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)")
fig.savefig(sys.argv[4], dpi=80)
