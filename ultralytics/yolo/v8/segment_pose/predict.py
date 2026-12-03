# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch

from ultralytics.yolo.engine.results import Results
from ultralytics.yolo.utils import DEFAULT_CFG, ROOT, ops
from ultralytics.yolo.v8.detect.predict import DetectionPredictor


class SegmentationPosePredictor(DetectionPredictor):

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = 'segment_pose'

    def get_kpt_shape(self):
        """Automatically obtain keypoint shape from the loaded model."""

        # AutoBackend metadata (PT / exported models)
        kpt_shape = getattr(self.model, 'kpt_shape', None)

        # Fallback: read from PyTorch model
        if kpt_shape is None:
            net = getattr(self.model, 'model', None)

            if net is not None:
                net = getattr(net, 'module', net)

                kpt_shape = getattr(net, 'kpt_shape', None)

                if kpt_shape is None and hasattr(net, 'model'):
                    kpt_shape = getattr(
                        net.model[-1], 'kpt_shape', None
                    )

                if kpt_shape is None and hasattr(net, 'yaml'):
                    kpt_shape = net.yaml.get('kpt_shape')

        if kpt_shape is None:
            raise ValueError(
                "Cannot determine kpt_shape from model. "
                "Please check model configuration or export metadata."
            )

        nkpt, ndim = map(int, kpt_shape)

        if nkpt <= 0 or ndim not in (2, 3):
            raise ValueError(f"Invalid kpt_shape: {kpt_shape}")

        return nkpt, ndim

    def postprocess(self, preds, img, orig_imgs):

        # Get keypoint configuration automatically
        nkpt, ndim = self.get_kpt_shape()
        nk = nkpt * ndim

        # Non-Maximum Suppression
        p = ops.non_max_suppression(
            preds[0],
            self.args.conf,
            self.args.iou,
            agnostic=self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=len(self.model.names),
            classes=self.args.classes
        )

        results = []

        # PyTorch returns (features, mask_coeff, proto, keypoints)
        # Exported models return proto directly
        if isinstance(preds[1], (tuple, list)):
            proto = preds[1][-2]
        else:
            proto = preds[1]

        # Number of mask coefficients
        nm = proto.shape[1]

        for i, pred in enumerate(p):

            orig_img = (
                orig_imgs[i]
                if isinstance(orig_imgs, list)
                else orig_imgs
            )

            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path

            # Empty detections
            if not len(pred):
                results.append(
                    Results(
                        orig_img=orig_img,
                        path=img_path,
                        names=self.model.names,
                        boxes=pred[:, :6]
                    )
                )
                continue

            # Prediction layout:
            # [xyxy(4), conf(1), cls(1), masks(nm), keypoints(nk)]
            expected_cols = 6 + nm + nk

            if pred.shape[1] != expected_cols:
                raise ValueError(
                    f"Unexpected prediction shape: {pred.shape}. "
                    f"Expected {expected_cols} columns "
                    f"(6 box/class + {nm} masks + {nk} keypoints)."
                )

            mask_coeff = pred[:, 6:6 + nm]

            pred_kpts = pred[:, 6 + nm:].reshape(
                len(pred), nkpt, ndim
            )

            # Instance segmentation
            if self.args.retina_masks:

                if not isinstance(orig_imgs, torch.Tensor):
                    pred[:, :4] = ops.scale_boxes(
                        img.shape[2:],
                        pred[:, :4],
                        orig_img.shape
                    )

                masks = ops.process_mask_native(
                    proto[i],
                    mask_coeff,
                    pred[:, :4],
                    orig_img.shape[:2]
                )

            else:

                masks = ops.process_mask(
                    proto[i],
                    mask_coeff,
                    pred[:, :4],
                    img.shape[2:],
                    upsample=True
                )

                if not isinstance(orig_imgs, torch.Tensor):
                    pred[:, :4] = ops.scale_boxes(
                        img.shape[2:],
                        pred[:, :4],
                        orig_img.shape
                    )

            # Scale keypoints to original image
            pred_kpts = ops.scale_coords(
                img.shape[2:],
                pred_kpts,
                orig_img.shape
            )

            # Detection + Segmentation + Pose
            results.append(
                Results(
                    orig_img=orig_img,
                    path=img_path,
                    names=self.model.names,
                    boxes=pred[:, :6],
                    masks=masks,
                    keypoints=pred_kpts
                )
            )

        return results



def predict(cfg=DEFAULT_CFG, use_python=False):
    """Runs YOLO object detection on an image or video source."""
    model = cfg.model or 'yolov8n-seg.pt'
    source = cfg.source if cfg.source is not None else ROOT / 'assets' if (ROOT / 'assets').exists() \
        else 'https://ultralytics.com/images/bus.jpg'

    args = dict(model=model, source=source)
    if use_python:
        from ultralytics import YOLO
        YOLO(model)(**args)
    else:
        predictor = SegmentationPosePredictor(overrides=args)
        predictor.predict_cli()


if __name__ == '__main__':
    predict()
