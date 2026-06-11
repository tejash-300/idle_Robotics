"""
Feature extraction -- SuperPoint with PyTorch and ONNX Runtime backends.

The two classes share the same public interface:
    extractor.extract(bgr_image: np.ndarray) -> ImageFeatures
so they are drop-in replacements inside the pipeline.
"""
from __future__ import annotations

import numpy as np
import cv2
import torch
import torch.nn.functional as F

from .config import Config, DEFAULT_CONFIG
from .types import ImageFeatures


# -- Torch backend -------------------------------------------------------------

class SuperPointExtractor:
    """
    Wraps LightGlue's SuperPoint model for feature extraction.
    Runs on the device specified in Config (GPU if available, else CPU).
    """

    def __init__(self, config: Config = DEFAULT_CONFIG) -> None:
        from lightglue import SuperPoint  # lazy import -- optional dependency
        self.cfg = config
        self.device = torch.device(config.device)
        self.model = (
            SuperPoint(max_num_keypoints=config.max_keypoints)
            .eval()
            .to(self.device)
        )

    def preprocess(self, bgr: np.ndarray) -> torch.Tensor:
        """BGR uint8 -> [1, 1, H, W] float32 tensor on device, range [0, 1]."""
        if self.cfg.image_resize is not None:
            bgr = cv2.resize(bgr, self.cfg.image_resize, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t = torch.from_numpy(gray).float() / 255.0          # [H, W]
        return t.unsqueeze(0).unsqueeze(0).to(self.device)   # [1, 1, H, W]

    def extract(self, bgr: np.ndarray) -> ImageFeatures:
        """Extract keypoints, scores, and descriptors from a BGR image."""
        tensor = self.preprocess(bgr)                        # [1, 1, H, W]
        H, W = tensor.shape[2], tensor.shape[3]

        with torch.no_grad():
            # LightGlue's SuperPoint.extract() expects [C, H, W]
            feats = self.model.extract(tensor.squeeze(0))    # returns batched dict

        # Squeeze batch dim and move to CPU numpy
        kpts = feats["keypoints"].squeeze(0).cpu().numpy()           # (N, 2)
        scrs = feats["keypoint_scores"].squeeze(0).cpu().numpy()     # (N,)
        desc = feats["descriptors"].squeeze(0).cpu().numpy()         # (N, 256)

        return ImageFeatures(
            keypoints=kpts,
            scores=scrs,
            descriptors=desc,
            image_size=(H, W),
        )


# -- ONNX Runtime backend ------------------------------------------------------

class OnnxSuperPointExtractor:
    """
    Runs the exported SuperPoint ONNX model through ONNX Runtime.
    Provides an identical public interface to SuperPointExtractor.

    Input  : image [1, 1, H, W] float32
    Outputs: keypoints [1, N, 2], scores [1, N], descriptors [1, N, 256]
    """

    def __init__(self, onnx_path: str, config: Config = DEFAULT_CONFIG) -> None:
        import onnxruntime as ort

        self.cfg = config
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4

        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=providers
        )
        self._in_name = self.session.get_inputs()[0].name
        self._out_names = [o.name for o in self.session.get_outputs()]

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 -> [1, 1, H, W] float32 numpy array, range [0, 1]."""
        if self.cfg.image_resize is not None:
            bgr = cv2.resize(bgr, self.cfg.image_resize, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        arr = gray.astype(np.float32) / 255.0
        return arr[np.newaxis, np.newaxis, :, :]              # [1, 1, H, W]

    def extract(self, bgr: np.ndarray) -> ImageFeatures:
        """Extract keypoints, scores, and descriptors using ONNX Runtime."""
        tensor_np = self.preprocess(bgr)
        H, W = tensor_np.shape[2], tensor_np.shape[3]

        outputs = self.session.run(self._out_names, {self._in_name: tensor_np})

        # Backbone outputs: semi [1,65,Hc,Wc], desc_map [1,256,Hc,Wc]
        # Decode keypoints in Python (NMS + descriptor sampling)
        from .superpoint_backbone import decode_keypoints
        semi, desc_map = outputs[0], outputs[1]
        kpts, scrs, desc = decode_keypoints(
            semi, desc_map,
            max_keypoints=self.cfg.max_keypoints,
        )

        return ImageFeatures(
            keypoints=kpts,
            scores=scrs,
            descriptors=desc,
            image_size=(H, W),
        )


# -- ONNX export wrapper -------------------------------------------------------

class OnnxExportWrapper(torch.nn.Module):
    """
    Thin wrapper around LightGlue's SuperPoint that produces three plain tensors
    (no dicts) so torch.onnx.export can trace the graph cleanly.

    Outputs:
        keypoints   -- [1, N, 2]   float32
        scores      -- [1, N]      float32
        descriptors -- [1, N, 256] float32
    """

    def __init__(self, superpoint_model: torch.nn.Module) -> None:
        super().__init__()
        self.sp = superpoint_model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # image: [1, 1, H, W]  (grayscale, float32, [0, 1])
        feats = self.sp.extract(image.squeeze(0))   # SP.extract takes [C, H, W]
        kpts = feats["keypoints"]           # [1, N, 2]
        scrs = feats["keypoint_scores"]     # [1, N]
        desc = feats["descriptors"]         # [1, N, 256]
        return kpts, scrs, desc
