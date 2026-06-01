"""调试可视化：路径俯视图、BEV 路径叠加"""

import os
import csv
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import IMAGE_W, IMAGE_H
from .geometry import world_to_img


def save_path_debug_image(path_locs, output_dir, ego_start_loc=None):
    """把整条路径点画成俯视 2D 图，同时保存 CSV"""
    xs = [loc.x for loc in path_locs]
    ys = [loc.y for loc in path_locs]

    csv_path = os.path.join(output_dir, 'path_debug.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['idx', 'x', 'y', 'z'])
        for i, loc in enumerate(path_locs):
            writer.writerow([i, round(loc.x, 3), round(loc.y, 3), round(loc.z, 3)])
    print(f"[路径CSV] 已保存 {len(path_locs)} 个点 → {csv_path}")

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.plot(xs, ys, 'b-', linewidth=1.0, alpha=0.6, label='path')
    for i in range(0, len(xs), 20):
        ax.annotate(str(i), (xs[i], ys[i]), fontsize=6, color='navy', alpha=0.7)
    ax.scatter([xs[0]],  [ys[0]],  c='green', s=80, zorder=5, label='start')
    ax.scatter([xs[-1]], [ys[-1]], c='red',   s=80, zorder=5, label='end')
    if ego_start_loc is not None:
        ax.scatter([ego_start_loc.x], [ego_start_loc.y],
                   c='orange', marker='*', s=200, zorder=6, label='ego spawn')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(f'Road Edge Path  ({len(path_locs)} points)')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)  [inverted]')

    img_path = os.path.join(output_dir, 'path_debug.png')
    plt.savefig(img_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"[路径图] 已保存 → {img_path}")


def draw_path_on_bev(bev_img, path_locs, current_idx, K_bev, w2c_bev,
                     lookahead=40, lookback=5):
    """在 BEV 图上叠加路径点"""
    def _proj(loc):
        uv = world_to_img(loc, K_bev, w2c_bev)
        if uv is None:
            return None
        u, v = int(uv[0]), int(uv[1])
        if 0 <= u < IMAGE_W and 0 <= v < IMAGE_H:
            return (u, v)
        return None

    start_back = max(0, current_idx - lookback)
    for i in range(start_back, current_idx):
        p = _proj(path_locs[i])
        if p:
            cv2.circle(bev_img, p, 3, (120, 120, 120), -1)

    end_fwd = min(len(path_locs), current_idx + lookahead)
    prev_p  = None
    for i in range(current_idx, end_fwd):
        p = _proj(path_locs[i])
        if p:
            cv2.circle(bev_img, p, 3, (255, 180, 0), -1)
            if prev_p:
                cv2.line(bev_img, prev_p, p, (255, 180, 0), 1)
            prev_p = p

    if current_idx < len(path_locs):
        p = _proj(path_locs[current_idx])
        if p:
            cv2.circle(bev_img, p, 7, (0, 255, 0), 2)

    cv2.putText(bev_img,
                f'path {current_idx}/{len(path_locs)}',
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 1, cv2.LINE_AA)
