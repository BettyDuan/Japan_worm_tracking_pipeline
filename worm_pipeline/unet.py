"""
Stages 3-4 - U-Net that predicts a centre-line heatmap from a raw well crop.

Training targets are made from the classical skeletons: each skeleton point
becomes a small Gaussian, summed and normalised to [0, 1]. The network learns
image -> heatmap, which is robust to the dark/noisy regions and occlusions
that break classical thresholding. Training data:

  * crops + classical skeletons from several wells/videos, resized to 72x72
  * strongly curled frames (sum |curvature| > 5) oversampled x10
  * one augmented copy of each training frame (elastic deformation of the
    worm, brightness/contrast, blur, noise, gamma, rotation, translation)
"""
import random

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.distance import cdist
from tqdm import tqdm

from .postprocess import get_equidistant_skeletons, ordered_skeleton_curvature
from .video_io import load_crops_hdf5, normalize_image, prepare_model_input, \
    resize_image_and_skeleton


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def load_training_samples(crop_file, skeleton_file, worm_length=40, size=72):
    """Load crops and classical skeletons for one video, resample skeletons to
    `worm_length` equidistant points and resize everything to size x size."""
    frames, _ = load_crops_hdf5(crop_file)
    skels = get_equidistant_skeletons(np.load(skeleton_file), num_points=worm_length)
    n = min(len(frames), len(skels))
    out_f = np.zeros((n, size, size), dtype=frames.dtype)
    out_s = np.zeros((n, worm_length, 2), dtype=np.float32)
    for i in range(n):
        out_f[i], out_s[i] = resize_image_and_skeleton(frames[i], skels[i], (size, size))
    return out_f, out_s


def find_curvature_indices(skeletons, min_total_curvature=5):
    """Indices of strongly bent worms (sum |turning angle| > threshold)."""
    return [i for i, s in enumerate(skeletons)
            if np.sum(np.abs(ordered_skeleton_curvature(s))) > min_total_curvature]


def build_training_set(sources, samples_per_video=3000, worm_length=40, size=72,
                       val_fraction=0.35, curl_multiple=10, seed=42):
    """Assemble augmented, normalised train/val sets for the U-Net.

    sources : list of (crop_h5_path, skeleton_npy_path)
    Returns dict with train_x, train_y (heatmaps), val_x, val_y, and the held-out
    test_frames / test_skeletons (frames not sampled for training).
    """
    d = build_augmented_frames(sources, samples_per_video, worm_length, size, val_fraction,
                               curl_multiple, train_aug_rounds=1, aug_params=DEFAULT_AUG, seed=seed)
    d['train_y'] = skeletons_to_heatmaps(d['train_skeletons'], size)[..., None]
    d['val_y'] = skeletons_to_heatmaps(d['val_skeletons'], size)[..., None]
    return d


def build_augmented_frames(sources, samples_per_video, worm_length, size, val_fraction,
                           curl_multiple, train_aug_rounds, aug_params, seed=42):
    """Shared data preparation for the U-Net and the head/tail classifier:
    sample frames per video, split train/val, oversample curled worms,
    augment the training frames, normalise and shuffle.

    Returns dict: train_x, val_x (N, size, size, 1) in [0, 1], their skeletons,
    and the unsampled test_frames / test_skeletons.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.utils import shuffle

    random.seed(seed)
    np.random.seed(seed)
    frames_all, skels_all, test_f, test_s = [], [], [], []
    for crop_file, skel_file in sources:
        f, s = load_training_samples(crop_file, skel_file, worm_length, size)
        idx = sorted(random.sample(range(len(s)), min(samples_per_video, len(s))))
        frames_all.append(f[idx])
        skels_all.append(s[idx])
        test_f.append(np.delete(f, idx, axis=0))
        test_s.append(np.delete(s, idx, axis=0))
    frames_all, skels_all = np.concatenate(frames_all), np.concatenate(skels_all)

    valid = ~np.isnan(skels_all).any(axis=(1, 2))
    frames_all, skels_all = frames_all[valid], skels_all[valid]
    tr_f, va_f, tr_s, va_s = train_test_split(frames_all, skels_all, test_size=val_fraction,
                                              random_state=seed)

    # oversample curled worms (rare but the hardest case)
    def curls(f, s):
        idx = find_curvature_indices(s)
        print(f"{len(idx)} curled frames, oversampled x{curl_multiple}")
        return np.tile(f[idx], (curl_multiple, 1, 1)), np.tile(s[idx], (curl_multiple, 1, 1))
    tr_cf, tr_cs = curls(tr_f, tr_s)
    va_cf, va_cs = curls(va_f, va_s)

    tr_f, tr_s = augment_dataset(tr_f, tr_s, train_aug_rounds, aug_params)
    tr_cf, tr_cs = augment_dataset(tr_cf, tr_cs, 1, aug_params)
    # (validation sets are not augmented)
    tr_f, tr_s = np.concatenate([tr_cf, tr_f]), np.concatenate([tr_cs, tr_s])
    va_f, va_s = np.concatenate([va_cf, va_f]), np.concatenate([va_cs, va_s])

    tr_x, tr_s = shuffle(normalize_image(tr_f), tr_s, random_state=seed)
    va_x, va_s = shuffle(normalize_image(va_f), va_s, random_state=seed)
    return {
        'train_x': tr_x[..., None], 'val_x': va_x[..., None],
        'train_skeletons': tr_s, 'val_skeletons': va_s,
        'test_frames': np.concatenate(test_f), 'test_skeletons': np.concatenate(test_s),
    }


# ---------------------------------------------------------------------------
# Target heatmaps
# ---------------------------------------------------------------------------
def skeleton_to_single_heatmap(skeleton, size=72, sigma=1.0):
    """Sum of unnormalised Gaussians at every skeleton point, scaled to max 1."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    hm = np.zeros((size, size), dtype=np.float32)
    for y, x in skeleton:
        if 0 <= x < size and 0 <= y < size:
            hm += np.exp(-((x_grid - x) ** 2 + (y_grid - y) ** 2) / (2 * sigma ** 2))
    return hm / hm.max() if hm.max() > 0 else hm


def skeletons_to_heatmaps(skeletons, size=72, sigma=1.0):
    return np.array([skeleton_to_single_heatmap(s, size, sigma)
                     for s in tqdm(skeletons, desc="Building heatmaps")])


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
DEFAULT_AUG = {
    # NB: each augmentation is applied when random() > prob, so prob=0.8
    # means it is applied ~20% of the time (kept exactly as trained).
    'elastic_prob': 0.8, 'elastic_alpha_range': (30, 45), 'elastic_sigma': 3,
    'elastic_head_tail_points': 10, 'elastic_worm_radius': 8, 'elastic_max_influence_radius': 25,
    'brightness_prob': 0.8, 'brightness_range': (0.8, 1.2), 'contrast_range': (0.9, 1.1),
    'filter_prob': 0.8,
    'blur_prob': 0.8, 'blur_kernel_size_range': (3, 5), 'blur_sigma_range': (0.5, 2),
    'noise_prob': 0.8, 'noise_std_range': (1, 3),
    'gamma_prob': 0.9, 'gamma_range': (0.8, 1.2),
    'rotation_prob': 0.8, 'rotation_range': (-90, 90),
    'translation_prob': 0.8, 'max_translation_percent': 0.08,
}

# Augmentation used to train the head/tail classifier (head_tail_identification.ipynb):
# stronger and more frequent, plus simulated cell occlusions and mirror flips.
HEAD_TAIL_AUG = {
    'elastic_prob': 0.5, 'elastic_alpha_range': (35, 50), 'elastic_sigma': 3,
    'elastic_head_tail_points': 10, 'elastic_worm_radius': 8, 'elastic_max_influence_radius': 25,
    'brightness_prob': 0.6, 'brightness_range': (0.8, 1.2), 'contrast_range': (0.9, 1.1),
    'filter_prob': 0.7,
    'blur_prob': 0.5, 'blur_kernel_size_range': (3, 5), 'blur_sigma_range': (0.5, 2),
    'noise_prob': 0.5, 'noise_std_range': (1, 3),
    'gamma_prob': 0.8, 'gamma_range': (0.8, 1.2),
    'cell_occlusion_prob': 0.5, 'head_occlusion_prob': 0.35, 'tail_occlusion_prob': 0.35,
    'middle_occlusion_prob': 0.3,
    'flip_prob': 0.5,
    'rotation_prob': 0.7, 'rotation_range': (-90, 90),
    'translation_prob': 0.6, 'max_translation_percent': 0.08,
}


def apply_cell_like_occlusion_targeted(image, skeleton, head_prob=0.3, tail_prob=0.3,
                                       middle_prob=0.4):
    """Blend 1-2 soft, noisy, semi-transparent discs (like the bacteria/cells
    that sit on the worm in the real videos) over the head, middle or tail."""
    img = image.astype(np.float32).copy()
    h, w = img.shape[:2]
    n = len(skeleton)
    regions = {'head': skeleton[:n // 4], 'middle': skeleton[n // 4:3 * n // 4],
               'tail': skeleton[3 * n // 4:]}
    radius_range = {'head': (10, 20), 'tail': (8, 16), 'middle': (8, 18)}
    yy, xx = np.ogrid[:h, :w]
    for _ in range(np.random.randint(1, 3)):
        region = np.random.choice(['head', 'middle', 'tail'], p=[head_prob, middle_prob, tail_prob])
        pts = regions[region]
        if len(pts) == 0:
            continue
        cy, cx = pts[np.random.randint(len(pts))]
        cx = np.clip(cx + np.random.normal(0, 2), 5, w - 5)
        cy = np.clip(cy + np.random.normal(0, 2), 5, h - 5)
        r = np.random.uniform(*radius_range[region])
        mask = np.clip(np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)), 0, 1)
        texture = np.mean(img) + np.random.normal(0, 15) + np.random.normal(0, 5, (h, w))
        blend = np.where(mask > 0.1, mask * np.random.uniform(0.4, 0.9), 0)
        img = (1 - blend) * img + blend * texture
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_flip_augmentation(image, skeleton):
    """Mirror horizontally (40%), vertically (40%) or both (20%)."""
    h, w = image.shape[:2]
    skel = skeleton.copy()
    choice = np.random.choice(['horizontal', 'vertical', 'both'], p=[0.4, 0.4, 0.2])
    if choice in ('horizontal', 'both'):
        image = cv2.flip(image, 1)
        skel[:, 1] = w - 1 - skel[:, 1]
    if choice in ('vertical', 'both'):
        image = cv2.flip(image, 0)
        skel[:, 0] = h - 1 - skel[:, 0]
    return image, skel


def create_worm_mask(skeleton, shape, radius=8):
    """Thick binary band around the skeleton."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = skeleton.astype(np.int32)
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(mask, (a[1], a[0]), (b[1], b[0]), 1, thickness=radius * 2)
    for p in pts:
        cv2.circle(mask, (p[1], p[0]), radius, 1, -1)
    return mask


def create_head_tail_weight_map(skeleton, shape, head_tail_points=10, max_influence_radius=25):
    """Weights decaying with distance from the first/last `head_tail_points`
    skeleton points (floor 0.2), so the ends of the worm deform most."""
    h, w = shape
    if len(skeleton) < 2 * head_tail_points:
        head_tail_points = len(skeleton) // 4
    if head_tail_points == 0:
        return np.full((h, w), 0.1, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    pix = np.column_stack([yy.ravel(), xx.ravel()])
    d = np.minimum(cdist(pix, skeleton[:head_tail_points]).min(axis=1),
                   cdist(pix, skeleton[-head_tail_points:]).min(axis=1))
    return np.maximum(np.exp(-d / (max_influence_radius / 3)), 0.2).reshape(h, w)


def apply_localized_elastic_deformation(image, skeleton, alpha=15, sigma=3, head_tail_points=10,
                                        worm_radius=8, max_influence_radius=25):
    """Random smooth warp applied only on the worm (strongest at head/tail),
    with the skeleton moved by the same displacement field."""
    h, w = image.shape[:2]
    weight = create_worm_mask(skeleton, (h, w), worm_radius).astype(np.float32) * \
        create_head_tail_weight_map(skeleton, (h, w), head_tail_points, max_influence_radius)
    dx = gaussian_filter(np.random.rand(h, w) - 0.5, sigma) * weight * alpha
    dy = gaussian_filter(np.random.rand(h, w) - 0.5, sigma) * weight * alpha
    yy, xx = np.mgrid[0:h, 0:w]
    src = np.array([(yy - dy).ravel(), (xx - dx).ravel()])
    deformed = map_coordinates(image, src, order=1, mode='reflect').reshape(h, w).astype(image.dtype)
    new_skel = skeleton.astype(np.float64).copy()
    for i, (y, x) in enumerate(skeleton):
        if 0 <= y < h and 0 <= x < w:
            py = map_coordinates(dy, [[y], [x]], order=1, mode='reflect')[0]
            px = map_coordinates(dx, [[y], [x]], order=1, mode='reflect')[0]
            new_skel[i] = [np.clip(y + py, 0, h - 1), np.clip(x + px, 0, w - 1)]
    return deformed, new_skel


def augment_image_and_skeleton(image, skeleton, p=None):
    """Randomly augment one (image, skeleton) pair.
    Returns (image, skeleton, number_of_augmentations_applied)."""
    p = p or DEFAULT_AUG
    img, skel = image.copy(), skeleton.copy()
    h, w = img.shape[:2]
    count = 0
    if np.random.random() > p['elastic_prob']:
        img, skel = apply_localized_elastic_deformation(
            img, skel, alpha=np.random.uniform(*p['elastic_alpha_range']),
            sigma=p['elastic_sigma'], head_tail_points=p['elastic_head_tail_points'],
            worm_radius=p['elastic_worm_radius'],
            max_influence_radius=p['elastic_max_influence_radius'])
        count += 1
    if np.random.random() > p['brightness_prob']:
        b, c = np.random.uniform(*p['brightness_range']), np.random.uniform(*p['contrast_range'])
        img = np.clip(img * c + b * (255 * (1 - c)), 0, 255).astype(np.uint8)
        count += 1
    if np.random.random() > p['filter_prob']:
        img = cv2.bilateralFilter(img, 3, 20, 20)
        count += 1
    if np.random.random() > p['blur_prob']:
        k = np.random.randint(p['blur_kernel_size_range'][0], p['blur_kernel_size_range'][1] + 1)
        k += (k % 2 == 0)
        img = cv2.GaussianBlur(img, (k, k), np.random.uniform(*p['blur_sigma_range']))
        count += 1
    if np.random.random() > p['noise_prob']:
        noise = np.random.normal(0, np.random.uniform(*p['noise_std_range']), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        count += 1
    if np.random.random() > p['gamma_prob']:
        g = np.random.uniform(*p['gamma_range'])
        img = np.clip(255 * ((img / 255) ** g), 0, 255).astype(np.uint8)
        count += 1
    # occlusion / flip: only in the head/tail classifier settings (HEAD_TAIL_AUG)
    if 'cell_occlusion_prob' in p and np.random.random() > p['cell_occlusion_prob']:
        img = apply_cell_like_occlusion_targeted(img, skel, p['head_occlusion_prob'],
                                                 p['tail_occlusion_prob'], p['middle_occlusion_prob'])
        count += 1
    if 'flip_prob' in p and np.random.random() > p['flip_prob']:
        img, skel = apply_flip_augmentation(img, skel)
        count += 1
    if np.random.random() > p['rotation_prob']:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), np.random.uniform(*p['rotation_range']), 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_WRAP)
        xy1 = np.column_stack([skel[:, 1], skel[:, 0], np.ones(len(skel))])
        rot = M @ xy1.T
        skel = np.column_stack([rot[1], rot[0]])
        count += 1
    if np.random.random() > p['translation_prob']:
        m = p['max_translation_percent']
        pos_x = min(int(w * m), w - 1 - skel[:, 1].max()); neg_x = min(int(w * m), skel[:, 1].min())
        pos_y = min(int(h * m), h - 1 - skel[:, 0].max()); neg_y = min(int(h * m), skel[:, 0].min())
        if max(pos_x, neg_x, pos_y, neg_y) > 0:
            sx = np.random.randint(-int(neg_x), int(pos_x) + 1)
            sy = np.random.randint(-int(neg_y), int(pos_y) + 1)
            img = cv2.warpAffine(img, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h),
                                 borderMode=cv2.BORDER_WRAP)
            skel = skel + [sy, sx]
            count += 1
    return img, skel, count


def augment_dataset(images, skeletons, num_augmentations_per_sample=1, params=None):
    """Originals + augmented copies (only copies where >= 1 augmentation fired)."""
    if len(images) == 0:
        return np.asarray(images), np.asarray(skeletons)
    imgs, skels = list(images), list(skeletons)
    for _ in range(num_augmentations_per_sample):
        for im, sk in zip(images, skeletons):
            if np.isnan(sk).any():
                continue
            a_im, a_sk, n = augment_image_and_skeleton(im, sk, params)
            if n > 0:
                imgs.append(a_im)
                skels.append(a_sk)
    return np.array(imgs), np.array(skels)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def heatmap_mse_loss(y_true, y_pred):
    import tensorflow as tf
    return tf.reduce_mean(tf.square(y_true - y_pred))


def make_ohem_loss(top_k_percent=0.7):
    """Online hard-example mining: per batch, average the MSE of only the
    hardest `top_k_percent` of samples, so training focuses on difficult frames."""
    import tensorflow as tf
    from tensorflow import keras

    class OHEMHeatmapLoss(keras.losses.Loss):
        def __init__(self, top_k_percent=0.7, name="ohem_heatmap_loss", **kw):
            super().__init__(name=name, **kw)
            self.top_k_percent = top_k_percent

        def call(self, y_true, y_pred):
            per_sample = tf.reduce_mean(tf.square(y_true - y_pred),
                                        axis=list(range(1, len(y_pred.shape))))
            k = tf.maximum(1, tf.cast(tf.cast(tf.shape(per_sample)[0], tf.float32)
                                      * self.top_k_percent, tf.int32))
            return tf.reduce_mean(tf.nn.top_k(per_sample, k)[0])

        def get_config(self):
            return {**super().get_config(), 'top_k_percent': self.top_k_percent}

    return OHEMHeatmapLoss(top_k_percent)


def create_unet(input_shape=(72, 72, 1), dropout_rate=0.15):
    """3-level U-Net (32-64-128, bottleneck 256) with batch norm and dropout,
    a small refinement head, and a sigmoid single-channel heatmap output."""
    from tensorflow import keras
    from tensorflow.keras import layers

    def block(x, f, drop):
        x = layers.Conv2D(f, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(drop)(x)
        x = layers.Conv2D(f, 3, activation='relu', padding='same')(x)
        return layers.BatchNormalization()(x)

    inputs = keras.Input(shape=input_shape)
    c1 = block(inputs, 32, dropout_rate * 0.5)
    c2 = block(layers.MaxPooling2D(2)(c1), 64, dropout_rate)
    c3 = block(layers.MaxPooling2D(2)(c2), 128, dropout_rate * 1.5)
    c4 = block(layers.MaxPooling2D(2)(c3), 256, dropout_rate * 2)
    c5 = block(layers.concatenate([layers.UpSampling2D(2)(c4), c3]), 128, dropout_rate * 1.2)
    c6 = block(layers.concatenate([layers.UpSampling2D(2)(c5), c2]), 64, dropout_rate * 0.8)
    c7 = block(layers.concatenate([layers.UpSampling2D(2)(c6), c1]), 32, dropout_rate * 0.5)
    c8 = layers.Conv2D(16, 3, activation='relu', padding='same')(c7)
    c8 = layers.Conv2D(8, 3, activation='relu', padding='same')(c8)
    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='heatmap_output')(c8)
    return keras.Model(inputs, outputs, name='unet_single_heatmap_enhanced')


def train_unet(data, model_path, epochs=35, batch_size=32, lr=1e-3, ohem_k=0.7, patience=10):
    """Train on the output of `build_training_set`; best model (by val loss)
    is saved to `model_path`."""
    from tensorflow import keras
    model = create_unet(data['train_x'].shape[1:])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss=make_ohem_loss(ohem_k), metrics=['mae'])
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                      restore_best_weights=True, verbose=1)]
    history = model.fit(data['train_x'], data['train_y'],
                        validation_data=(data['val_x'], data['val_y']),
                        epochs=epochs, batch_size=batch_size, callbacks=callbacks, shuffle=True)
    return model, history


def load_unet(model_path):
    """Load for inference only (compile=False avoids needing the custom loss)."""
    from tensorflow import keras
    return keras.models.load_model(model_path, compile=False)


def predict_heatmaps(model, frames, size=72, batch_size=32):
    """Raw crops (N, h, w) -> heatmaps (N, size, size) in [0, 1]."""
    x = prepare_model_input(frames, size)
    return np.squeeze(model.predict(x, batch_size=batch_size, verbose=1), axis=-1)
