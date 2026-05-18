"""sam3-mac — make Meta's SAM 3 run on macOS (Apple Silicon MPS or CPU).

Usage:

    import sam3_mac
    sam3_mac.install()           # auto-detects mps / cpu

    # Now SAM 3 imports work and inference runs on Mac:
    import sam3
    from sam3.model.sam3_image_processor import Sam3Processor

    # Or use the convenience builder that handles the float32 cast for you:
    model, processor = sam3_mac.build_image_model(confidence_threshold=0.5)
"""

from sam3_mac._patches import (
    VALID_DEVICES,
    build_image_model,
    get_device,
    install,
)

__all__ = ["install", "build_image_model", "get_device", "VALID_DEVICES"]
__version__ = "0.1.0"
