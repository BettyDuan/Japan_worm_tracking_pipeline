"""
Worm tracking pipeline: single-worm-per-well videos -> head-to-tail skeletons.

Modules (in pipeline order):
    video_io          detect wells, crop a well from every frame, HDF5 I/O
    classical         background subtraction + segmentation -> skeletons
                      (produces training labels for the U-Net)
    skeleton_ops      endpoint finding / path tracing on pixel skeletons
    postprocess       smoothing, head/tail orientation, gap filling, QC
    unet              training data, augmentation, U-Net model, prediction
    heatmap_skeleton  U-Net heatmaps -> skeletons
    head_tail         head/tail classifier: apply per video, or train one
    posture           curate skeletons: coil reroutes, junction rounding, opening jumps
    posture_gmm       posture + motion GMM training / export / scoring
    visualize         plots and overlay videos
    pipeline          one-call wrappers for whole stages
"""
