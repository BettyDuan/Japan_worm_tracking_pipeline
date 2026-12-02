"""
Stage 6 - Decide which end of the worm is the head, per video.

Frame-to-frame orientation (postprocess.create_consistent_head) keeps the
head *consistent* within a video, but not necessarily *correct*. A small
classifier (`best_head_tail_model_*.keras`) looks at 24x24 patches around the
two ends and predicts P(first patch is the head). Run over all frames of a
video with label 1 ("point 0 is the head"), its accuracy tells us whether
point 0 is the head in most frames.

Training (optional) is ported from My Drive/head_tail_identification.ipynb:
crops + skeletons whose head is known to be point 0 -> augmented 72x72
frames -> pairs of 24x24 end patches, randomly swapped (label 1 = first
patch is the head, 0 = swapped) -> a small shared-weight CNN that scores
both patches and outputs P(first patch is head).
"""
import cv2
import numpy as np

from .postprocess import compare_video_endpoints


def create_head_tail_patches(image, skeleton, patch_size=24):
    """Square patches centred on skeleton[0] and skeleton[-1], resized to
    patch_size. Returns (None, None) if an endpoint is NaN or a patch is empty."""
    if np.isnan(skeleton[0]).any() or np.isnan(skeleton[-1]).any():
        return None, None
    h, w = image.shape[:2]
    half = patch_size // 2
    patches = []
    for pt in (skeleton[0].astype(int), skeleton[-1].astype(int)):
        y1, y2 = max(0, pt[0] - half), min(h, pt[0] + half)
        x1, x2 = max(0, pt[1] - half), min(w, pt[1] + half)
        if y1 >= y2 or x1 >= x2:
            return None, None
        patches.append(cv2.resize(image[y1:y2, x1:x2], (patch_size, patch_size)))
    return patches[0], patches[1]


def prepare_patches(images, skeletons, patch_size=24, randomize=False):
    """Build classifier inputs. With randomize=False every label is 1
    (patch_1 = skeleton[0] = claimed head). With randomize=True, half the
    pairs are swapped and labelled 0 (useful for training)."""
    p1s, p2s, labels = [], [], []
    for img, skel in zip(images, skeletons):
        if len(skel) < 2:
            continue
        a, b = create_head_tail_patches(img, skel, patch_size)
        if a is None:
            continue
        a, b = a[..., None], b[..., None]
        label = 1.0
        if randomize and np.random.random() > 0.5:
            a, b, label = b, a, 0.0
        p1s.append(a)
        p2s.append(b)
        labels.append(label)
    return np.array(p1s), np.array(p2s), np.array(labels)


def orient_video_with_classifier(model, frames_norm, skeletons, prev_skeletons=None,
                                 accuracy_threshold=0.55, loss_margin=0.1):
    """Return `skeletons` (n_frames, N, 2), reversed if the classifier says
    point 0 is the tail. Logic from the batch loop in skeletonize.ipynb:

      1. accuracy >= threshold -> keep as is
      2. else reverse; if loss drops by > loss_margin -> keep reversed
      3. else (classifier unsure) fall back to matching the previous video,
         or keep reversed if there is no previous video.

    frames_norm : resized (72x72) frames normalised to [0, 1].
    """
    p1, p2, y = prepare_patches(frames_norm, skeletons)
    loss, acc = model.evaluate([p1, p2], y, verbose=0)
    print(f"Head/tail classifier: loss={loss:.3f}, accuracy={acc:.3f}")
    if acc >= accuracy_threshold:
        return skeletons
    flipped = skeletons[:, ::-1, :]
    p1, p2, y = prepare_patches(frames_norm, flipped)
    loss2, acc2 = model.evaluate([p1, p2], y, verbose=0)
    print(f"  reversed: loss={loss2:.3f}, accuracy={acc2:.3f}")
    if loss2 < loss - loss_margin:
        return flipped
    if prev_skeletons is not None:
        # classifier is not confident: keep the same head as the end of the previous video
        return compare_video_endpoints(prev_skeletons, flipped)
    return flipped


# ---------------------------------------------------------------------------
# Training (optional)
# ---------------------------------------------------------------------------
def build_head_tail_training_set(sources, total_samples=30000, worm_length=30, size=72,
                                 patch_size=24, val_fraction=0.4, curl_multiple=10,
                                 train_aug_rounds=2, seed=42):
    """Patch pairs for training the classifier.

    sources : list of (crop_h5_path, skeleton_npy_path). Skeletons must have
              the HEAD AS POINT 0 in every frame (use videos you have checked);
              they are in crop coordinates, like the classical skeletons.
    `total_samples` frames are split evenly across the sources; the rest of
    each video is kept as a test set.
    """
    from .unet import HEAD_TAIL_AUG, build_augmented_frames
    d = build_augmented_frames(sources, total_samples // len(sources), worm_length, size,
                               val_fraction, curl_multiple, train_aug_rounds, HEAD_TAIL_AUG, seed)
    tr = prepare_patches(d['train_x'][..., 0], d['train_skeletons'], patch_size, randomize=True)
    va = prepare_patches(d['val_x'][..., 0], d['val_skeletons'], patch_size, randomize=True)
    return {'train': tr, 'val': va,
            'test_frames': d['test_frames'], 'test_skeletons': d['test_skeletons']}


def create_head_tail_network(patch_size=24, dropout_rate=0.5, lr=1e-4):
    """Siamese CNN (create_regularized_confidence_network in the notebook).

    The same feature extractor (3 conv blocks 32/64/128 + global average pool
    + dense 64, L2 + dropout throughout) is applied to both patches; the two
    feature vectors are concatenated and passed through dense 64 -> 32 -> 1
    (sigmoid). 112,193 parameters - matches the saved best_head_tail_model_*.keras.
    """
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.regularizers import l2

    p1 = keras.Input(shape=(patch_size, patch_size, 1), name='patch_1')
    p2 = keras.Input(shape=(patch_size, patch_size, 1), name='patch_2')
    extractor = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', padding='same', kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(), layers.Dropout(dropout_rate * 0.3), layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu', padding='same', kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(), layers.Dropout(dropout_rate * 0.5), layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation='relu', padding='same', kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(), layers.Dropout(dropout_rate * 0.5), layers.MaxPooling2D(2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
        layers.Dropout(dropout_rate),
    ])
    x = layers.concatenate([extractor(p1), extractor(p2)])
    x = layers.Dropout(dropout_rate)(layers.Dense(64, activation='relu', kernel_regularizer=l2(0.01))(x))
    x = layers.Dropout(dropout_rate)(layers.Dense(32, activation='relu', kernel_regularizer=l2(0.01))(x))
    out = layers.Dense(1, activation='sigmoid', name='head_confidence')(x)
    model = keras.Model(inputs=[p1, p2], outputs=out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_head_tail_classifier(data, model_path, epochs=100, batch_size=64, patience=15):
    """Train on `build_head_tail_training_set` output; best model by val loss
    is saved to `model_path`."""
    from tensorflow import keras
    (tr1, tr2, try_), (va1, va2, vay) = data['train'], data['val']
    model = create_head_tail_network(patch_size=tr1.shape[1])
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience,
                                      restore_best_weights=True, verbose=1)]
    history = model.fit([tr1, tr2], try_, batch_size=batch_size, epochs=epochs,
                        validation_data=([va1, va2], vay), callbacks=callbacks)
    return model, history


def evaluate_head_tail(model, frames, skeletons, size=72):
    """Accuracy on unaugmented 72x72 frames whose skeletons have point 0 = head
    (e.g. the 'test_frames'/'test_skeletons' of the training set).
    Returns (loss, accuracy, indices of patch pairs predicted 'tail first')."""
    from .video_io import normalize_image
    norm = normalize_image(frames)
    p1, p2, y = prepare_patches(norm, skeletons)
    loss, acc = model.evaluate([p1, p2], y, verbose=0)
    wrong = np.flatnonzero(model.predict([p1, p2], verbose=0)[:, 0] <= 0.5)
    return loss, acc, wrong
