# configs/yolov6_tomato.py - Configuration for improved YOLOv6 model with CBAM and BiRepGFPN

# This configuration is based on yolov6s but with modifications for the improved model
model = dict(
    type='YOLOv6s',
    pretrained=None,
    depth_multiple=0.33,
    width_multiple=0.50,
    backbone=dict(
        type='CSPBepBackbone',  # Modified backbone with CBAM
        num_repeats=[1, 6, 12, 18, 6],  # Number of repeats for each block
        out_channels=[64, 128, 256, 512, 1024],  # Output channels for each block
        fuse_P2=True,  # Enable P2 feature map for small object detection
        cspsppf=True,  # Use CSPSPPF for better feature aggregation
    ),
    neck=dict(
        type='BiRepGFPN',  # New neck with bidirectional feature fusion
        # Channel configuration for BiRepGFPN
        # [P2, P3, P4, P5, P6, neck_P6, neck_P5, neck_P4, neck_P3, neck_P2, down_P2, fused_P3, down_P3, fused_P4, down_P4, fused_P5]
        out_channels=[
            64, 128, 256, 512, 1024,  # Backbone output channels (P2-P6)
            256, 128, 64, 32, 16,     # Neck channels for each level
            16, 32, 32, 64, 64, 128   # Downsample and fused channels
        ],
        num_repeats=[3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],  # Repeats for each block in neck
    ),
    head=dict(
        type='EffiDeHead',
        # Input channels from BiRepGFPN outputs (P2, P3, P4, P5)
        in_channels=[16, 32, 64, 128],  # Corresponds to neck_P2, fused_P3, fused_P4, fused_P5
        num_layers=4,  # Number of detection layers (P2, P3, P4, P5)
        begin_indices=24,
        anchors=1,  # Anchor-free detection
        strides=[4, 8, 16, 32],  # Strides for P2, P3, P4, P5
        iou_type='giou',
        use_dfl=True,
        reg_max=16,  # Distribution focal loss parameter
    )
)

# Optimizer configuration
solver = dict(
    optim='SGD',
    lr_scheduler='Cosine',
    lr0=0.01,  # Initial learning rate
    lrf=0.01,  # Final learning rate (fraction of lr0)
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1
)

# Data augmentation configuration
data_aug = dict(
    hsv_h=0.015,  # Hue augmentation range
    hsv_s=0.7,    # Saturation augmentation range
    hsv_v=0.4,    # Value augmentation range
    degrees=0.0,  # Rotation range (degrees)
    translate=0.1,  # Translation range (fraction of image size)
    scale=0.5,    # Scale range (gain)
    shear=0.0,    # Shear range (degrees)
    flipud=0.0,   # Vertical flip probability
    fliplr=0.5,   # Horizontal flip probability
    mosaic=1.0,   # Mosaic augmentation probability
    mixup=0.0,    # MixUp augmentation probability
)

# Additional training parameters can be added here if needed