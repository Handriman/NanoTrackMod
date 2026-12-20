"""Isolated crop candidates for parity/profiling, not enabled in tracking.

Exact candidates preserve uint8 BGR, legacy floor coordinates, truncated border
color and cv2.INTER_LINEAR. Direct remapping is approximate and needs quality
validation before it can replace the tracker crop.
"""
import cv2
import numpy as np


def geometry(image, pos, size):
    h, w = image.shape[:2]
    c = (size + 1) / 2
    x = int(np.floor(pos[0] - c + .5))
    y = int(np.floor(pos[1] - c + .5))
    return x, y, max(0, -x), max(0, -y), max(0, x + size - w), max(0, y + size - h)


def legacy_crop(image, pos, model_size, original_size, average, quantize_border=False):
    """Current ONNX crop, optionally preconverting its three border values."""
    x, y, left, top, right, bottom = geometry(image, pos, original_size)
    h, w = image.shape[:2]
    if any((left, top, right, bottom)):
        padded = np.zeros((h + top + bottom, w + left + right, 3), dtype=np.uint8)
        padded[top:top + h, left:left + w] = image
        color = np.asarray(average, dtype=np.uint8) if quantize_border else average
        if top:
            padded[:top, left:left + w] = color
        if bottom:
            padded[top + h:, left:left + w] = color
        if left:
            padded[:, :left] = color
        if right:
            padded[:, left + w:] = color
        patch = padded[y + top:y + top + original_size, x + left:x + left + original_size]
    else:
        patch = image[y:y + original_size, x:x + original_size]
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size), interpolation=cv2.INTER_LINEAR)
    return patch.transpose(2, 0, 1)[None].astype(np.float32)


def legacy_uint8_crop(*args):
    return legacy_crop(*args, quantize_border=True)


def nchw(patch, output=None):
    """One cast/layout pass directly into contiguous FP32; optionally reuse it."""
    if output is None:
        output = np.empty((1, 3, patch.shape[0], patch.shape[1]), dtype=np.float32)
    if output.shape != (1, 3, patch.shape[0], patch.shape[1]) or \
            output.dtype != np.float32 or not output.flags.c_contiguous:
        raise ValueError('Output must be contiguous FP32 NCHW with the matching shape')
    np.copyto(output[0], patch.transpose(2, 0, 1), casting='unsafe')
    return output


def roi_crop(image, pos, model_size, original_size, average, output=None):
    x, y, left, top, right, bottom = geometry(image, pos, original_size)
    h, w = image.shape[:2]
    if not any((left, top, right, bottom)):
        patch = image[y:y + original_size, x:x + original_size]
    else:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + original_size), min(h, y + original_size)
        # NumPy assignment to legacy uint8 padding truncates fractional means.
        # Quantize before calling OpenCV, whose float-to-uint8 rounding differs.
        color = tuple(int(v) for v in np.asarray(average, dtype=np.uint8))
        if x1 > x0 and y1 > y0:
            patch = cv2.copyMakeBorder(image[y0:y1, x0:x1],
                y0 - y, y + original_size - y1, x0 - x, x + original_size - x1,
                cv2.BORDER_CONSTANT | cv2.BORDER_ISOLATED, value=color)
        else:
            # Entirely outside the image: still produce the legacy constant crop.
            patch = np.empty((original_size, original_size, 3), dtype=np.uint8)
            patch[:] = color
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size), interpolation=cv2.INTER_LINEAR)
    return nchw(patch, output)


class ReusableROICropper:
    """Own one output per model size for the synchronous benchmark adapter.

    A returned buffer is overwritten on the next call with the same size.
    Do not share this instance between concurrent/asynchronous tracker updates.
    """
    def __init__(self):
        self.outputs = {}

    def __call__(self, image, pos, model_size, original_size, average):
        if model_size not in self.outputs:
            self.outputs[model_size] = np.empty((1, 3, model_size, model_size), dtype=np.float32)
        return roi_crop(image, pos, model_size, original_size, average,
                        output=self.outputs[model_size])


def configure_pytorch_crop(tracker, method, device):
    """Select crop for one synchronous PyTorch tracker, without changing core code.

    CPU tensors share the reusable numpy storage. Consume each crop before the
    next crop of that size; each tracker owns its own template/search buffers.
    The blocking .to(device) keeps reuse safe for the current CUDA pipeline.
    """
    if method == 'legacy':
        return
    if method != 'roi_opencv':
        raise ValueError('Unknown PyTorch crop method: ' + method)
    import torch
    cropper = ReusableROICropper()

    def get_subwindow(im, pos, model_sz, original_sz, avg_chans):
        if isinstance(pos, float):
            pos = [pos, pos]
        patch = cropper(im, pos, model_sz, original_sz, avg_chans)
        return torch.from_numpy(patch).to(device)

    tracker.get_subwindow = get_subwindow


def direct_remap_crop(image, pos, model_size, original_size, average, output=None):
    """Sample the virtual padded crop at output resolution; NOT bit-exact resize."""
    x, y, *_ = geometry(image, pos, original_size)
    coordinates = (np.arange(model_size, dtype=np.float64) + .5) * original_size / model_size - .5
    # resize clamps samples to crop edges when upsampling; preserve that geometry.
    coordinates = np.clip(coordinates, 0, original_size - 1)
    map_x, map_y = np.meshgrid((coordinates + x).astype(np.float32),
                             (coordinates + y).astype(np.float32))
    color = tuple(int(v) for v in np.asarray(average, dtype=np.uint8))
    patch = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=color)
    return nchw(patch, output)


METHODS = {'legacy': legacy_crop, 'legacy_uint8': legacy_uint8_crop,
           'roi_opencv': roi_crop, 'direct_remap': direct_remap_crop}
