"""Plots and overlay videos for checking results."""
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

HEAD_TAIL_CMAP = LinearSegmentedColormap.from_list('head_to_tail', ['magenta', 'yellow'])


def show_cells(frame, cells, figsize=(8, 8)):
    """Draw detected wells and their ids on a frame."""
    vis = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    for cid, c in cells.items():
        cv2.circle(vis, c['center'], c['radius'], (0, 255, 0), 2)
        cv2.putText(vis, str(cid), (c['center'][0] - 10, c['center'][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    plt.figure(figsize=figsize)
    plt.imshow(vis[..., ::-1])
    plt.show()


def show_images(images, titles=None, size=3):
    """Show several images side by side."""
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size))
    axes = np.atleast_1d(axes)
    for ax, img, t in zip(axes, images, titles or [''] * len(images)):
        ax.imshow(img if img.ndim == 2 else img[..., ::-1], cmap='gray')
        ax.set_title(t)
        ax.axis('off')
    plt.show()


def plot_skeleton(image, skeleton, ax=None, title=None, pixel_skeleton=None):
    """Crop with the ordered skeleton coloured head (magenta) -> tail (yellow);
    'x' marks point 0 (the head). Falls back to the pixel skeleton in red."""
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(image if image.ndim == 2 else image[..., ::-1], cmap='gray')
    skeleton = np.asarray(skeleton)
    if len(skeleton) > 1 and not np.isnan(skeleton).any():
        pts = skeleton[:, ::-1].reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=HEAD_TAIL_CMAP, linewidth=2)
        lc.set_array(np.arange(len(segs)))
        ax.add_collection(lc)
        ax.plot(skeleton[0, 1], skeleton[0, 0], 'bx', markersize=6)
    elif pixel_skeleton is not None:
        overlay = np.zeros((*pixel_skeleton.shape, 4))
        overlay[pixel_skeleton > 0] = [1, 0, 0, 1]
        ax.imshow(overlay, interpolation='nearest')
    ax.set_title(title or '')
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_tracking_distances(idxs, dists, problems, threshold=None):
    """Frame-to-frame endpoint jump over time, problem frames in red."""
    plt.figure(figsize=(12, 4))
    plt.plot(idxs, dists, 'b.-', alpha=0.6, label='endpoint jump (px)')
    lookup = dict(zip(idxs, dists))
    plt.scatter(problems, [lookup[i] for i in problems], color='red', s=40, label='problem frames')
    if threshold is not None:
        plt.axhline(threshold, color='gray', ls='--')
    plt.xlabel('Frame')
    plt.ylabel('Distance (px)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def write_overlay_video(frames, skeletons, output_path, fps=18, scale=4):
    """Write an mp4 of the crops with the ordered skeleton drawn on top.

    frames    : iterable of crops (grayscale or BGR), same coordinate frame
                as the skeletons.
    skeletons : (n_frames, N, 2) array or list; NaN/empty frames are drawn bare.
    scale     : upsampling factor so the small crops are watchable.
    """
    writer = None
    for i, frame in enumerate(frames):
        img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        skel = np.asarray(skeletons[i]) if i < len(skeletons) else np.array([])
        if len(skel) > 1 and not np.isnan(skel).any():
            pts = (skel[:, ::-1] * scale).astype(int)
            for j in range(len(pts) - 1):
                r = j / (len(pts) - 1)       # magenta -> yellow in BGR
                cv2.line(img, tuple(pts[j]), tuple(pts[j + 1]),
                         (int(255 * (1 - r)), int(255 * r), 255), 2)
            cv2.circle(img, tuple(pts[0]), 4, (0, 0, 0), -1)
            cv2.circle(img, tuple(pts[0]), 2, (255, 255, 255), -1)
        cv2.putText(img, str(i), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        writer.write(img)
    if writer is not None:
        writer.release()
    print(f"Video saved to {output_path}")


def plot_reroutes(records, n=3):
    """Before / rerouted / saved for up to `n` stage-9a corrections.
    Colour runs first -> last point; red dashes = the new bridge."""
    records = records[:n]
    if not records:
        print('no reroutes to show')
        return
    fig, axes = plt.subplots(len(records), 3, figsize=(9, 3 * len(records)), squeeze=False)
    for row, r in enumerate(records):
        for ax, key, title in zip(axes[row], ('original', 'rerouted', 'final'),
                                  ('original', 'rerouted', 'saved (smoothed, 30 pts)')):
            p = np.asarray(r[key])
            ax.scatter(p[:, 1], p[:, 0], c=np.arange(len(p)), cmap='viridis', s=10)
            ax.plot(p[:, 1], p[:, 0], color='gray', lw=0.8)
            if key == 'rerouted':
                j = list(r['junction_indices'])
                ax.plot(p[j, 1], p[j, 0], 'r--', lw=2)
            ax.set_title(f"{r['video_key']} f{r['frame_index']}\n{title}" if key == 'original' else title,
                         fontsize=9)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.axis('off')
    plt.tight_layout()
    plt.show()
