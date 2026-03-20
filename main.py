import os
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"]  = "1"

import os
import cv2
import glob
import copy
import numpy as np
import pywt
from scipy import ndimage
import matplotlib.pyplot as plt
from tqdm import tqdm
import concurrent.futures
import time
import seaborn as sns
import json

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models

# Scikit-learn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize


# ==========================================
# HELPER FUNCTIONS (UNCHANGED)
# ==========================================

def centroid(X, d):
    Sx = np.cov(X, rowvar=False)
    eigValue, V = np.linalg.eigh(Sx)
    idx = np.argsort(eigValue)[::-1]
    V = V[:, idx]
    center = V[:, idx]
    norm_center = np.sqrt(np.sum(center**2, axis=0))
    center = center / np.tile(norm_center, (center.shape[0], 1))
    Y = np.dot(X, center[:, :d])
    return Y

def crop2(data, ny, nx):
    ysize, xsize = data.shape
    return data[ny:ysize-ny, nx:xsize-nx]

def extend2(data, ny, nx):
    return np.pad(data, ((ny, ny), (nx, nx)), mode='edge')

def il_rgb2gray(rgb):
    if rgb.ndim < 3:
        return rgb
    else:
        return np.sum(rgb, axis=2) / rgb.shape[2]

def mydiscgaussfft(inpic, sigma2):
    ftransform = np.fft.fft2(inpic)
    ysize, xsize = ftransform.shape
    x, y = np.meshgrid(np.arange(xsize), np.arange(ysize))
    mask = np.exp(sigma2 * (np.cos(2 * np.pi * (x / xsize)) +
                             np.cos(2 * np.pi * (y / ysize)) - 2))
    pixels = np.fft.ifft2(mask * ftransform)
    return np.real(pixels)

def maxsupression(A):
    neighborhood_size = 3
    data_max = ndimage.maximum_filter(A, neighborhood_size)
    maxima = (A == data_max)
    labeled, num_objects = ndimage.label(maxima)
    slices = ndimage.find_objects(labeled)
    pos, val = [], []
    anms = np.zeros_like(A)
    for dy, dx in slices:
        y, x = int(dy.start), int(dx.start)
        pos.append([y, x])
        val.append(A[y, x])
        anms[y, x] = A[y, x]
    return np.array(pos), np.array(val), anms

def STIP(f, kparam=0.04, sxl2=4, sxi2=8, pointtype=1, npoints=40):
    ysize, xsize = f.shape
    padded_f = extend2(f, 4, 4)
    L = mydiscgaussfft(padded_f, sxl2)
    dy, dx = np.gradient(L)
    Lx = crop2(dx, 4, 4) * np.sqrt(sxl2)
    Ly = crop2(dy, 4, 4) * np.sqrt(sxl2)
    Lxm2 = Lx * Lx;  Lym2 = Ly * Ly;  Lxmy = Lx * Ly
    Lxm2s = mydiscgaussfft(Lxm2, sxi2)
    Lym2s = mydiscgaussfft(Lym2, sxi2)
    Lxmys = mydiscgaussfft(Lxmy, sxi2)
    if pointtype == 1:
        detC = (Lxm2s * Lym2s) - (Lxmys**2)
        trace2C = (Lxm2s + Lym2s)**2
        cimg = detC - kparam * trace2C
    elif pointtype == 4:
        Lxx = crop2(np.gradient(np.gradient(padded_f, axis=1), axis=1), 4, 4) * sxl2
        Lyy = crop2(np.gradient(np.gradient(padded_f, axis=0), axis=0), 4, 4) * sxl2
        Lxy = crop2(np.gradient(np.gradient(padded_f, axis=1), axis=0), 4, 4) * sxl2
        cimg = np.abs((Lxx - Lyy)**2 + 4*(Lxy**2))
    else:
        cimg = np.zeros_like(f)
    pos_all, val_all, anms = maxsupression(cimg)
    if len(val_all) > 0:
        idx = np.argsort(-val_all)[:npoints]
        return pos_all[idx], val_all[idx]
    return np.array([]), np.array([])

def estimate_sharpness(img):
    return np.var(cv2.Laplacian(img, cv2.CV_64F))

def wthresh(arr, thresh_type, value):
    if thresh_type == 's':
        return np.sign(arr) * np.maximum(np.abs(arr) - value, 0)
    return arr

def custom_histogram(datos):
    datos = np.ravel(datos).astype(np.float64)
    datos = np.nan_to_num(datos, nan=0.0, posinf=0.0, neginf=0.0)
    m = int(np.ceil(np.max(datos)) + 1)
    h = np.zeros(m)
    f = np.floor(datos).astype(int)
    valid_idx = (f > 0) & (f < (m - 1))
    f_valid = f[valid_idx]
    a2 = datos[valid_idx] - f_valid;  a1 = 1.0 - a2
    np.add.at(h, f_valid - 1, a1);  np.add.at(h, f_valid, a2)
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float64)
    h = np.convolve(h, kernel, mode='full')
    h = h[2:-2]
    if np.sum(h) > 0:
        h = h / np.sum(h)
    return h

def gaussian_distribution(m, v, g, x):
    x = np.ravel(x);  m = np.ravel(m)
    v = np.ravel(v);  g = np.ravel(g)
    y = np.zeros((len(x), len(m)))
    for i in range(len(m)):
        d = x - m[i]
        amp = g[i] / np.sqrt(2 * np.pi * v[i])
        y[:, i] = amp * np.exp(-0.5 * (d * d) / v[i])
    return y

def EMSeg_python(ima, k, downsample_size=64):
    h_orig, w_orig = ima.shape[:2]
    ima_small = cv2.resize(ima, (downsample_size, downsample_size),
                           interpolation=cv2.INTER_AREA)
    copy_img = ima_small.astype(np.float64)
    ima_flat = copy_img.flatten()
    mi = np.min(ima_flat)
    ima_shifted = ima_flat - mi + 1
    m_val = np.max(ima_shifted)
    h = custom_histogram(ima_shifted)
    x_idx = np.nonzero(h)[0]; h_vals = h[x_idx]; x = x_idx + 1.0
    mu = np.arange(1, k + 1) * m_val / (k + 1)
    v = np.ones(k) * m_val
    p = np.ones(k) * (1.0 / k)
    sml = 0.001
    for _ in range(50):
        prb = gaussian_distribution(mu, v, p, x)
        scal = np.sum(prb, axis=1) + np.finfo(float).eps
        loglik = np.sum(h_vals * np.log(scal))
        for j in range(k):
            pp = h_vals * prb[:, j] / scal
            p[j] = np.sum(pp)
            if p[j] > 0:
                mu[j] = np.sum(x * pp) / p[j]
                vr = x - mu[j]
                v[j] = np.sum(vr * vr * pp) / p[j] + sml
        p = p + 1e-3; p = p / np.sum(p)
        prb = gaussian_distribution(mu, v, p, x)
        scal = np.sum(prb, axis=1) + np.finfo(float).eps
        nloglik = np.sum(h_vals * np.log(scal))
        if abs(nloglik - loglik) < 0.01:
            break
    mu = mu + mi - 1
    full_img_flat = ima.flatten().astype(np.float64)
    c_probs = gaussian_distribution(mu, v, p, full_img_flat)
    mask_flat = np.argmax(c_probs, axis=1)
    return mask_flat.reshape(ima.shape)


# ==========================================
# OPTICAL FLOW (FARNEBACK)
# ==========================================
def compute_optical_flow_farneback(prev_gray, curr_gray):
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    return flow


# ==========================================
# RECURSIVE VIDEO DISCOVERY
# ==========================================
def discover_videos_recursive(class_dir,
                              valid_ext=('.mp4', '.avi', '.mkv', '.mov', '.mpg')):
    video_paths = []
    for root, dirs, files in os.walk(class_dir):
        for f in files:
            if f.lower().endswith(valid_ext):
                video_paths.append(os.path.join(root, f))
    video_paths.sort()
    return video_paths


# ==========================================
# SCENARIO-AWARE VIDEO PROCESSOR
# ==========================================
# def process_single_video_scenario(task_data):
#     vid_path, unique_id, class_name, class_idx, \
#         trained_data_path, scenario_id = task_data

#     scenario_dir = os.path.join(trained_data_path, f'scenario_{scenario_id}')
#     vid_out_dir  = os.path.join(scenario_dir, class_name, unique_id)

#     # Skip check
#     existing_npy = (glob.glob(os.path.join(vid_out_dir, '*.npy'))
#                     if os.path.isdir(vid_out_dir) else [])
#     if len(existing_npy) > 0:
#         sharpness_val = 0.0
#         Testfeature   = np.zeros(40)
#         try:
#             last_npy = sorted(existing_npy)[-1]
#             data = np.load(last_npy)
#             img  = data[:, :, :3].astype(np.uint8)
#             f1   = il_rgb2gray(img.astype(float))
#             _, valinit = STIP(f1, kparam=0.04, sxl2=4, sxi2=8,
#                               pointtype=4, npoints=40)
#             if len(valinit) > 0:
#                 lim = min(40, len(valinit))
#                 Testfeature[:lim] = valinit[:lim]
#             G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
#             sharpness_val = estimate_sharpness(cv2.blur(G, (7, 7)))
#         except Exception:
#             pass
#         return np.append(Testfeature, sharpness_val), class_idx

#     # Flags based on scenario
#     use_wavelet = (scenario_id == 5)
#     use_em      = (scenario_id in [4, 5])
#     use_flow    = (scenario_id in [3, 4, 5])

#     hog = cv2.HOGDescriptor()
#     hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

#     cap = cv2.VideoCapture(vid_path)
#     if not cap.isOpened():
#         return None

#     raw_frames  = []
#     frame_count = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         if frame_count % 5 == 0:
#             raw_frames.append(cv2.resize(frame, (256, 256)))
#         frame_count += 1
#     cap.release()

#     if len(raw_frames) == 0:
#         return None

#     os.makedirs(vid_out_dir, exist_ok=True)

#     sharpness_val = 0.0
#     Testfeature   = np.zeros(40)
#     prev_gray     = None

#     for k, I1 in enumerate(raw_frames):

#         # STEP A: Wavelet Denoising (Scenario 5 only)
#         if use_wavelet:
#             Filt = cv2.GaussianBlur(I1, (3, 3), 0.5)
#             b    = cv2.cvtColor(Filt, cv2.COLOR_BGR2GRAY).astype(np.float64)
#             a1, (b1, c1, d1) = pywt.dwt2(b, 'db2')
#             b1 = wthresh(b1, 's', np.median(np.abs(b1)) / 0.6745)
#             c1 = wthresh(c1, 's', np.median(np.abs(c1)) / 0.6745)
#             d1 = wthresh(d1, 's', np.median(np.abs(d1)) / 0.6745)
#             processing_gray = np.uint8(np.clip(
#                 pywt.idwt2((a1, (b1, c1, d1)), 'db2'), 0, 255))
#         else:
#             processing_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY)

#         # STEP B: EM Segmentation (Scenarios 4, 5)
#         if use_em:
#             mask       = EMSeg_python(processing_gray, k=3, downsample_size=64)
#             counts     = np.bincount(mask.flatten())
#             bg_val     = np.argmax(counts)
#             binary_mask = np.where(mask == bg_val, 0, 255).astype(np.uint8)
#             I1_cleaned = cv2.bitwise_and(I1, I1, mask=binary_mask)
#         else:
#             I1_cleaned = I1.copy()

#         # STEP C: HOG Detection
#         detect_frame = cv2.resize(I1_cleaned, (300, 300))
#         bboxes, _    = hog.detectMultiScale(
#             detect_frame, winStride=(8, 8), scale=1.05)
#         I4 = I1_cleaned.copy()
#         sx, sy = I4.shape[1] / 300.0, I4.shape[0] / 300.0
#         for (x, y, w, h) in bboxes:
#             cv2.rectangle(I4,
#                           (int(x * sx), int(y * sy)),
#                           (int((x + w) * sx), int((y + h) * sy)),
#                           (0, 255, 0), 2)
#         I8 = cv2.resize(I4, (128, 128))

#         # STEP D: Optical Flow (Scenarios 3, 4, 5)
#         curr_gray = cv2.resize(
#             cv2.cvtColor(I1_cleaned, cv2.COLOR_BGR2GRAY), (128, 128))
#         if use_flow:
#             if prev_gray is not None:
#                 flow = compute_optical_flow_farneback(prev_gray, curr_gray)
#             else:
#                 flow = np.zeros((128, 128, 2), dtype=np.float32)
#         prev_gray = curr_gray

#         # STEP E: Save .npy
#         if use_flow:
#             five_ch = np.concatenate(
#                 [I8.astype(np.float32), flow.astype(np.float32)], axis=2)
#             np.save(os.path.join(vid_out_dir, f'frame_{k:04d}.npy'), five_ch)
#         else:
#             np.save(os.path.join(vid_out_dir, f'frame_{k:04d}.npy'),
#                     I8.astype(np.float32))

#         cv2.imwrite(os.path.join(vid_out_dir, f'frame_{k:04d}.jpg'), I8)

#         # STEP F: STIP & Sharpness
#         f1 = il_rgb2gray(I4.astype(float))
#         _, valinit = STIP(f1, pointtype=4, npoints=40)
#         if len(valinit) > 0:
#             Testfeature[:min(40, len(valinit))] = valinit[:min(40, len(valinit))]
#         sharpness_val = estimate_sharpness(
#             cv2.blur(cv2.cvtColor(I4, cv2.COLOR_BGR2GRAY), (7, 7)))

#     return np.append(Testfeature, sharpness_val), class_idx
def process_single_video_scenario(task_data):
    vid_path, unique_id, class_name, class_idx, \
        trained_data_path, scenario_id = task_data

    scenario_dir = os.path.join(trained_data_path, f'scenario_{scenario_id}')
    vid_out_dir  = os.path.join(scenario_dir, class_name, unique_id)

    # Skip check
    existing_npy = (glob.glob(os.path.join(vid_out_dir, '*.npy'))
                    if os.path.isdir(vid_out_dir) else [])
    if len(existing_npy) > 0:
        sharpness_val = 0.0
        Testfeature   = np.zeros(40)
        try:
            last_npy = sorted(existing_npy)[-1]
            data = np.load(last_npy)
            img  = data[:, :, :3].astype(np.uint8)
            f1   = il_rgb2gray(img.astype(float))
            _, valinit = STIP(f1, kparam=0.04, sxl2=4, sxi2=8,
                              pointtype=4, npoints=40)
            if len(valinit) > 0:
                lim = min(40, len(valinit))
                Testfeature[:lim] = valinit[:lim]
            G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
            sharpness_val = estimate_sharpness(cv2.blur(G, (7, 7)))
        except Exception:
            pass
        return np.append(Testfeature, sharpness_val), class_idx

    # ══════════════════════════════════════════════
    # >>>>>> THIS IS THE FIX — 3 LINES CHANGED <<<<<<
    # OLD (broken for scenarios 6, 7, 8):
    #   use_wavelet = (scenario_id == 5)
    #   use_em      = (scenario_id in [4, 5])
    #   use_flow    = (scenario_id in [3, 4, 5])
    #
    # NEW (reads from SCENARIO_CONFIG — works for ANY scenario):
    use_wavelet = SCENARIO_CONFIG[scenario_id]['use_wavelet']
    use_em      = SCENARIO_CONFIG[scenario_id]['use_em']
    use_flow    = SCENARIO_CONFIG[scenario_id]['use_flow']
    # ══════════════════════════════════════════════

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        return None

    raw_frames  = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % 5 == 0:
            raw_frames.append(cv2.resize(frame, (256, 256)))
        frame_count += 1
    cap.release()

    if len(raw_frames) == 0:
        return None

    os.makedirs(vid_out_dir, exist_ok=True)

    sharpness_val = 0.0
    Testfeature   = np.zeros(40)
    prev_gray     = None

    for k, I1 in enumerate(raw_frames):

        # STEP A: Wavelet Denoising
        if use_wavelet:
            Filt = cv2.GaussianBlur(I1, (3, 3), 0.5)
            b    = cv2.cvtColor(Filt, cv2.COLOR_BGR2GRAY).astype(np.float64)
            a1, (b1, c1, d1) = pywt.dwt2(b, 'db2')
            b1 = wthresh(b1, 's', np.median(np.abs(b1)) / 0.6745)
            c1 = wthresh(c1, 's', np.median(np.abs(c1)) / 0.6745)
            d1 = wthresh(d1, 's', np.median(np.abs(d1)) / 0.6745)
            processing_gray = np.uint8(np.clip(
                pywt.idwt2((a1, (b1, c1, d1)), 'db2'), 0, 255))
        else:
            processing_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY)

        # STEP B: EM Segmentation
        if use_em:
            mask       = EMSeg_python(processing_gray, k=3, downsample_size=64)
            counts     = np.bincount(mask.flatten())
            bg_val     = np.argmax(counts)
            binary_mask = np.where(mask == bg_val, 0, 255).astype(np.uint8)
            I1_cleaned = cv2.bitwise_and(I1, I1, mask=binary_mask)
        else:
            I1_cleaned = I1.copy()

        # STEP C: HOG Detection
        detect_frame = cv2.resize(I1_cleaned, (300, 300))
        bboxes, _    = hog.detectMultiScale(
            detect_frame, winStride=(8, 8), scale=1.05)
        I4 = I1_cleaned.copy()
        sx, sy = I4.shape[1] / 300.0, I4.shape[0] / 300.0
        for (x, y, w, h) in bboxes:
            cv2.rectangle(I4,
                          (int(x * sx), int(y * sy)),
                          (int((x + w) * sx), int((y + h) * sy)),
                          (0, 255, 0), 2)
        I8 = cv2.resize(I4, (128, 128))

        # STEP D: Optical Flow
        curr_gray = cv2.resize(
            cv2.cvtColor(I1_cleaned, cv2.COLOR_BGR2GRAY), (128, 128))
        if use_flow:
            if prev_gray is not None:
                flow = compute_optical_flow_farneback(prev_gray, curr_gray)
            else:
                flow = np.zeros((128, 128, 2), dtype=np.float32)
        prev_gray = curr_gray

        # STEP E: Save .npy
        if use_flow:
            five_ch = np.concatenate(
                [I8.astype(np.float32), flow.astype(np.float32)], axis=2)
            np.save(os.path.join(vid_out_dir, f'frame_{k:04d}.npy'), five_ch)
        else:
            np.save(os.path.join(vid_out_dir, f'frame_{k:04d}.npy'),
                    I8.astype(np.float32))

        cv2.imwrite(os.path.join(vid_out_dir, f'frame_{k:04d}.jpg'), I8)

        # STEP F: STIP & Sharpness
        f1 = il_rgb2gray(I4.astype(float))
        _, valinit = STIP(f1, pointtype=4, npoints=40)
        if len(valinit) > 0:
            Testfeature[:min(40, len(valinit))] = valinit[:min(40, len(valinit))]
        sharpness_val = estimate_sharpness(
            cv2.blur(cv2.cvtColor(I4, cv2.COLOR_BGR2GRAY), (7, 7)))

    return np.append(Testfeature, sharpness_val), class_idx

# ==========================================
# SCENARIO-AWARE DATASET
# ==========================================
class VideoSequenceDataset(Dataset):
    def __init__(self, video_dirs, labels, seq_len=16, img_size=128,
                 num_channels=5):
        self.video_dirs   = video_dirs
        self.labels       = labels
        self.seq_len      = seq_len
        self.img_size     = img_size
        self.num_channels = num_channels
        self.flow_clip    = 20.0

    def __len__(self):
        return len(self.video_dirs)

    def __getitem__(self, idx):
        vid_dir = self.video_dirs[idx]
        label   = self.labels[idx]

        frame_files = sorted(glob.glob(os.path.join(vid_dir, '*.npy')))

        if len(frame_files) == 0:
            return (torch.zeros(self.seq_len, self.num_channels,
                                self.img_size, self.img_size), label)

        n = len(frame_files)
        if n >= self.seq_len:
            indices = np.linspace(0, n - 1, self.seq_len, dtype=int)
        else:
            indices = list(range(n))
            while len(indices) < self.seq_len:
                indices.append(indices[-1])

        frames = []
        for i in indices:
            data = np.load(frame_files[i])
            rgb  = data[:, :, :3] / 255.0

            if self.num_channels == 5 and data.shape[2] >= 5:
                flow = np.clip(data[:, :, 3:5],
                               -self.flow_clip, self.flow_clip)
                flow     = (flow + self.flow_clip) / (2.0 * self.flow_clip)
                combined = np.concatenate([rgb, flow], axis=2).astype(np.float32)
            else:
                combined = rgb.astype(np.float32)

            frames.append(
                torch.from_numpy(combined).permute(2, 0, 1))

        return torch.stack(frames), label


# ==========================================
# MODELS
# ==========================================
class BaselineMobileNetV2(nn.Module):
    """Scenario 1: No temporal attention, mean-pool over T frames."""
    def __init__(self, num_classes, seq_len=16, in_channels=3,
                 freeze_backbone=True):
        super().__init__()
        try:
            from torchvision.models import MobileNet_V2_Weights
            backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        except (ImportError, AttributeError):
            backbone = models.mobilenet_v2(pretrained=True)

        if in_channels != 3:
            old_conv = backbone.features[0][0]
            new_conv = nn.Conv2d(
                in_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None))
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight.clone()
                if in_channels > 3:
                    nn.init.kaiming_normal_(
                        new_conv.weight[:, 3:], mode='fan_out')
                    new_conv.weight[:, 3:] *= 0.1
            backbone.features[0][0] = new_conv

        if freeze_backbone:
            for name, param in backbone.features.named_parameters():
                if in_channels != 3:
                    param.requires_grad = name.startswith('0.0.')
                else:
                    param.requires_grad = False

        self.backbone = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.dropout  = nn.Dropout(0.3)
        self.fc       = nn.Linear(1280, num_classes)

    def forward(self, x, return_features=False):
        B, T, C, H, W = x.shape
        x     = x.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.pool(feats).flatten(1)
        feats = feats.view(B, T, -1)
        pooled = feats.mean(dim=1)
        out    = self.fc(self.dropout(pooled))
        if return_features:
            return out, pooled
        return out
    


class TemporalAttentionModel(nn.Module):
    """Scenarios 2-5: MobileNetV2 + Temporal Self-Attention."""
    def __init__(self, num_classes, seq_len=16, in_channels=5,
                 freeze_backbone=True):
        super().__init__()
        try:
            from torchvision.models import MobileNet_V2_Weights
            backbone = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        except (ImportError, AttributeError):
            backbone = models.mobilenet_v2(pretrained=True)

        if in_channels != 3:
            old_conv = backbone.features[0][0]
            new_conv = nn.Conv2d(
                in_channels, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None))
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight.clone()
                if in_channels > 3:
                    nn.init.kaiming_normal_(
                        new_conv.weight[:, 3:], mode='fan_out')
                    new_conv.weight[:, 3:] *= 0.1
            backbone.features[0][0] = new_conv

        if freeze_backbone:
            for name, param in backbone.features.named_parameters():
                if in_channels != 3:
                    param.requires_grad = name.startswith('0.0.')
                else:
                    param.requires_grad = False

        self.backbone = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d(1)
        feat_dim      = 1280
        self.feat_dim = feat_dim

        self.pos_encoding = nn.Parameter(
            torch.randn(1, seq_len, feat_dim) * 0.02)
        self.attention    = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=4,
            dropout=0.1, batch_first=True)
        self.layer_norm   = nn.LayerNorm(feat_dim)
        self.dropout      = nn.Dropout(0.3)
        self.fc           = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_features=False):
        B, T, C, H, W = x.shape
        x     = x.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.pool(feats).flatten(1)
        feats = feats.view(B, T, -1)
        feats = feats + self.pos_encoding[:, :T, :]
        attn_out, _ = self.attention(feats, feats, feats)
        attn_out    = self.layer_norm(attn_out + feats)
        pooled = attn_out.mean(dim=1)
        out    = self.fc(self.dropout(pooled))
        if return_features:
            return out, pooled
        return out


# ==========================================
# SCENARIO CONFIGURATION
# ==========================================
SCENARIO_CONFIG = {
    1: {
        'name':          'MobileNetV2 (Baseline)',
        'preprocessing': 'Raw RGB (3-Ch)',
        'model_class':   'BaselineMobileNetV2',       # ← STRING not class
        'in_channels':   3,
        'use_attention':  False,
        'use_wavelet':    False,
        'use_em':         False,
        'use_flow':       False,
    },
    2: {
        'name':          'MobileNetV2 + Attention',
        'preprocessing': 'Raw RGB (3-Ch)',
        'model_class':   'TemporalAttentionModel',
        'in_channels':   3,
        'use_attention':  True,
        'use_wavelet':    False,
        'use_em':         False,
        'use_flow':       False,
    },
    3: {
        'name':          'MobileNetV2 + Attention',
        'preprocessing': 'Raw RGB + Flow (5-Ch)',
        'model_class':   'TemporalAttentionModel',
        'in_channels':   5,
        'use_attention':  True,
        'use_wavelet':    False,
        'use_em':         False,
        'use_flow':       True,
    },
    4: {
        'name':          'MobileNetV2 + Attention',
        'preprocessing': 'EM-Masked RGB + Flow (5-Ch)',
        'model_class':   'TemporalAttentionModel',
        'in_channels':   5,
        'use_attention':  True,
        'use_wavelet':    False,
        'use_em':         True,
        'use_flow':       True,
    },
    5: {
        'name':          'Proposed (Full Pipeline)',
        'preprocessing': 'Wavelet-EM RGB + Flow (5-Ch)',
        'model_class':   'TemporalAttentionModel',
        'in_channels':   5,
        'use_attention':  True,
        'use_wavelet':    True,
        'use_em':         True,
        'use_flow':       True,
    },
    6: {
        'name':          'MobileNetV2 + Optical Flow',
        'preprocessing': 'Raw RGB + Flow (5-Ch)',
        'model_class':   'BaselineMobileNetV2',
        'in_channels':   5,
        'use_attention': False,
        'use_wavelet':   False,
        'use_em':        False,
        'use_flow':      True,
    },
    7: {
        'name':          'MobileNetV2 + EM + Flow',
        'preprocessing': 'EM-Masked RGB + Flow (5-Ch)',
        'model_class':   'BaselineMobileNetV2',
        'in_channels':   5,
        'use_attention': False,
        'use_wavelet':   False,
        'use_em':        True,
        'use_flow':      True,
    },
    8: {
        'name':          'MobileNetV2 + Wavelet + EM + Flow',
        'preprocessing': 'Wavelet-EM RGB + Flow (5-Ch)',
        'model_class':   'BaselineMobileNetV2',
        'in_channels':   5,
        'use_attention': False,
        'use_wavelet':   True,
        'use_em':        True,
        'use_flow':      True,
    },
    9: {'name': 'MobileNetV2 + Attention + Wavelet + EM',           'preprocessing': 'Raw RGB (3-Ch)',              'model_class': 'TemporalAttentionModel','in_channels': 3, 'use_attention': True,  'use_wavelet': True,  'use_em': True,  'use_flow': False},
    10: {'name': 'MobileNetV2 + Attention + Wavelet + Flow', 'preprocessing': 'Raw RGB (3-Ch)', 'model_class':   'TemporalAttentionModel', 'in_channels':   5,  'use_attention':  True, 'use_wavelet': True, 'use_em': False,'use_flow': True, },

}

# ==========================================
# >>>>>> FIX 1: STRING → CLASS RESOLVER <<<<<<
# So we can save the class name as a string
# in JSON and reconstruct later for inference
# ==========================================
MODEL_REGISTRY = {
    'BaselineMobileNetV2':   BaselineMobileNetV2,
    'TemporalAttentionModel': TemporalAttentionModel,
}

def get_model_class(name_str):
    """Resolve a model class string to the actual class."""
    if name_str in MODEL_REGISTRY:
        return MODEL_REGISTRY[name_str]
    raise ValueError(f"Unknown model class: {name_str}")


# ==========================================
# >>>>>> FIX 2: SAVE COMPLETE MODEL BUNDLE <<<<<<
# Saves weights + metadata together so any
# scenario can be loaded standalone later.
#
# Bundle contents:
#   - model_state_dict    (weights)
#   - scenario_id
#   - model_class_name    (string → used to reconstruct)
#   - in_channels
#   - num_classes
#   - seq_len
#   - img_size
#   - class_names         (list: idx → name)
#   - scenario_config     (full config dict)
#   - training_info       (accuracy, fold details)
# ==========================================
def save_model_bundle(model_state_dict, scenario_id, cfg,
                      num_classes, seq_len, img_size,
                      class_names, fold_accs, inference_ms,
                      save_dir):
    """Save a complete self-contained model bundle."""
    bundle = {
        'model_state_dict': model_state_dict,
        'scenario_id':      scenario_id,
        'model_class_name': cfg['model_class'],       # string
        'in_channels':      cfg['in_channels'],
        'num_classes':      num_classes,
        'seq_len':          seq_len,
        'img_size':         img_size,
        'class_names':      class_names,               # ['suspicious', 'non-suspicious']
        'scenario_config': {                           # JSON-safe copy
            k: v for k, v in cfg.items()
        },
        'training_info': {
            'mean_accuracy':  float(np.mean(fold_accs)),
            'std_accuracy':   float(np.std(fold_accs)),
            'fold_accuracies': [float(a) for a in fold_accs],
            'inference_ms':   float(inference_ms),
        },
    }

    bundle_path = os.path.join(
        save_dir, f'model_bundle_scenario_{scenario_id}.pth')
    torch.save(bundle, bundle_path)
    print(f"  ✅ Model bundle saved: {bundle_path}")
    print(f"     Contains: weights + metadata + class_names + config")

    # Also save a human-readable JSON summary (no weights)
    json_summary = {k: v for k, v in bundle.items()
                    if k != 'model_state_dict'}
    json_path = os.path.join(
        save_dir, f'model_info_scenario_{scenario_id}.json')
    with open(json_path, 'w') as f:
        json.dump(json_summary, f, indent=2, default=str)
    print(f"     JSON info: {json_path}")

    return bundle_path


# ==========================================
# >>>>>> FIX 3: LOAD MODEL FROM BUNDLE <<<<<<
# Standalone function — works without the
# training code. Used during inference.
# ==========================================
def load_model_from_bundle(bundle_path, device=None):
    """
    Load a saved model bundle and reconstruct the model.

    Returns:
        model       : nn.Module (loaded, eval mode, on device)
        class_names : list of class name strings
        bundle      : full bundle dict (for any extra info)

    Usage:
        model, classes, info = load_model_from_bundle(
            'scenario_5/model_bundle_scenario_5.pth')
        # model is ready for inference
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(bundle_path, map_location=device)

    # Reconstruct model from saved metadata
    ModelClass = get_model_class(bundle['model_class_name'])
    model = ModelClass(
        num_classes=bundle['num_classes'],
        seq_len=bundle['seq_len'],
        in_channels=bundle['in_channels'],
    ).to(device)

    model.load_state_dict(bundle['model_state_dict'])
    model.eval()

    class_names = bundle['class_names']

    print(f"Loaded Scenario {bundle['scenario_id']}: "
          f"{bundle['scenario_config']['name']}")
    print(f"  Classes: {class_names}")
    print(f"  Channels: {bundle['in_channels']}, "
          f"SeqLen: {bundle['seq_len']}")
    print(f"  Training Acc: "
          f"{bundle['training_info']['mean_accuracy']:.2f}% "
          f"± {bundle['training_info']['std_accuracy']:.2f}%")

    return model, class_names, bundle


# ==========================================
# >>>>>> FIX 4: STANDALONE INFERENCE FUNCTION <<<<<<
# For paper reproducibility — classifies a
# single video using any saved scenario model.
# ==========================================
def inference_single_video(video_path, bundle_path, device=None):
    """
    Run inference on a single video using a saved model bundle.

    Args:
        video_path  : path to .mp4/.avi video file
        bundle_path : path to model_bundle_scenario_X.pth

    Returns:
        predicted_class : str
        confidence      : float
        all_probs       : dict {class_name: probability}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, class_names, bundle = load_model_from_bundle(bundle_path, device)

    scenario_id = bundle['scenario_id']
    in_channels = bundle['in_channels']
    seq_len     = bundle['seq_len']
    img_size    = bundle['img_size']

    use_wavelet = SCENARIO_CONFIG[scenario_id]['use_wavelet']
    use_em      = SCENARIO_CONFIG[scenario_id]['use_em']
    use_flow    = SCENARIO_CONFIG[scenario_id]['use_flow']

    # ---- Read video frames ----
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    raw_frames  = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % 5 == 0:
            raw_frames.append(cv2.resize(frame, (256, 256)))
        frame_count += 1
    cap.release()

    if len(raw_frames) == 0:
        raise ValueError(f"No frames read from: {video_path}")

    # ---- Process frames with scenario pipeline ----
    processed_frames = []
    prev_gray = None
    flow_clip = 20.0

    for I1 in raw_frames:
        # Wavelet
        if use_wavelet:
            Filt = cv2.GaussianBlur(I1, (3, 3), 0.5)
            b = cv2.cvtColor(Filt, cv2.COLOR_BGR2GRAY).astype(np.float64)
            a1, (b1, c1, d1) = pywt.dwt2(b, 'db2')
            b1 = wthresh(b1, 's', np.median(np.abs(b1)) / 0.6745)
            c1 = wthresh(c1, 's', np.median(np.abs(c1)) / 0.6745)
            d1 = wthresh(d1, 's', np.median(np.abs(d1)) / 0.6745)
            processing_gray = np.uint8(np.clip(
                pywt.idwt2((a1, (b1, c1, d1)), 'db2'), 0, 255))
        else:
            processing_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY)

        # EM
        if use_em:
            mask = EMSeg_python(processing_gray, k=3, downsample_size=64)
            counts = np.bincount(mask.flatten())
            bg_val = np.argmax(counts)
            binary_mask = np.where(mask == bg_val, 0, 255).astype(np.uint8)
            I1_cleaned = cv2.bitwise_and(I1, I1, mask=binary_mask)
        else:
            I1_cleaned = I1.copy()

        I8 = cv2.resize(I1_cleaned, (img_size, img_size))

        # Optical Flow
        curr_gray = cv2.resize(
            cv2.cvtColor(I1_cleaned, cv2.COLOR_BGR2GRAY),
            (img_size, img_size))
        if use_flow:
            if prev_gray is not None:
                flow = compute_optical_flow_farneback(prev_gray, curr_gray)
            else:
                flow = np.zeros((img_size, img_size, 2), dtype=np.float32)
        prev_gray = curr_gray

        # Normalize
        rgb = I8.astype(np.float32) / 255.0
        if use_flow:
            flow_norm = np.clip(flow, -flow_clip, flow_clip)
            flow_norm = (flow_norm + flow_clip) / (2.0 * flow_clip)
            combined  = np.concatenate(
                [rgb, flow_norm.astype(np.float32)], axis=2)
        else:
            combined = rgb

        processed_frames.append(
            torch.from_numpy(combined).permute(2, 0, 1))

    # ---- Temporal sampling ----
    n = len(processed_frames)
    if n >= seq_len:
        indices = np.linspace(0, n - 1, seq_len, dtype=int)
    else:
        indices = list(range(n))
        while len(indices) < seq_len:
            indices.append(indices[-1])

    seq = torch.stack([processed_frames[i] for i in indices])
    seq = seq.unsqueeze(0).to(device)              # (1, T, C, H, W)

    # ---- Forward pass ----
    with torch.no_grad():
        t0  = time.time()
        out = model(seq)
        dt  = (time.time() - t0) * 1000

    probs     = torch.softmax(out, dim=1).cpu().numpy()[0]
    pred_idx  = int(np.argmax(probs))
    pred_name = class_names[pred_idx]

    all_probs = {class_names[i]: float(probs[i])
                 for i in range(len(class_names))}

    print(f"\n{'─' * 50}")
    print(f"Video     : {os.path.basename(video_path)}")
    print(f"Scenario  : {scenario_id} ({SCENARIO_CONFIG[scenario_id]['name']})")
    print(f"Prediction: {pred_name} ({probs[pred_idx]*100:.1f}%)")
    print(f"All probs : {all_probs}")
    print(f"Time      : {dt:.2f} ms")
    print(f"{'─' * 50}")

    return pred_name, float(probs[pred_idx]), all_probs


# ==========================================
# >>>>>> FIX 5: MULTI-SCENARIO INFERENCE <<<<<<
# Compare all scenarios on the same video.
# ==========================================
def compare_all_scenarios_on_video(video_path, trained_data_path,
                                   scenarios=None):
    """
    Run inference on a single video using ALL saved scenario models.
    Prints a comparison table.

    Args:
        video_path      : path to a video file
        trained_data_path : root output directory containing scenario_X/
        scenarios       : list of scenario IDs, or None for all found
    """
    if scenarios is None:
        scenarios = sorted([
            int(d.split('_')[1])
            for d in os.listdir(trained_data_path)
            if d.startswith('scenario_') and
               os.path.isdir(os.path.join(trained_data_path, d))
        ])

    print(f"\n{'=' * 70}")
    print(f"COMPARING ALL SCENARIOS ON: {os.path.basename(video_path)}")
    print(f"{'=' * 70}")

    results = []
    for sid in scenarios:
        bundle_path = os.path.join(
            trained_data_path, f'scenario_{sid}',
            f'model_bundle_scenario_{sid}.pth')
        if not os.path.exists(bundle_path):
            print(f"  [SKIP] Scenario {sid}: bundle not found at {bundle_path}")
            continue
        try:
            pred, conf, probs = inference_single_video(
                video_path, bundle_path)
            results.append({
                'scenario': sid,
                'prediction': pred,
                'confidence': conf,
                'probs': probs,
            })
        except Exception as e:
            print(f"  [ERROR] Scenario {sid}: {e}")

    # Print comparison table
    if results:
        print(f"\n{'Scenario':<12} {'Prediction':<20} {'Confidence':<12}")
        print('-' * 44)
        for r in results:
            print(f"S{r['scenario']:<11} {r['prediction']:<20} "
                  f"{r['confidence']*100:.1f}%")

    return results


# ==========================================
# RUN SINGLE SCENARIO
# ==========================================
def run_scenario(scenario_id, dataset_path, trained_data_path,
                 MAX_VIDEOS_PER_CLASS, MAX_WORKER, SEQ_LEN, IMG_SIZE,
                 BATCH_SIZE, EPOCHS, LEARNING_RATE, N_FOLDS):

    cfg         = SCENARIO_CONFIG[scenario_id]
    in_channels = cfg['in_channels']

    print(f"\n{'#' * 70}")
    print(f"# SCENARIO {scenario_id}: {cfg['name']}")
    print(f"# Input: {cfg['preprocessing']}")
    print(f"# Wavelet={cfg['use_wavelet']}  EM={cfg['use_em']}  "
          f"Flow={cfg['use_flow']}  Attention={cfg['use_attention']}")
    print(f"{'#' * 70}")

    scenario_out = os.path.join(trained_data_path, f'scenario_{scenario_id}')
    os.makedirs(scenario_out, exist_ok=True)

    # ---- Discover classes ----
    classes = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    num_classes = len(classes)
    if num_classes == 0:
        print(f"ERROR: No class folders in '{dataset_path}'.")
        return None
    print(f"Found {num_classes} classes: {classes}")

    for cn in classes:
        os.makedirs(os.path.join(scenario_out, cn), exist_ok=True)

    # ---- Build video task list ----
    video_tasks = []
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(dataset_path, class_name)
        all_vids  = discover_videos_recursive(class_dir)
        print(f"  Class '{class_name}': {len(all_vids)} videos")
        if MAX_VIDEOS_PER_CLASS:
            all_vids = all_vids[:MAX_VIDEOS_PER_CLASS]
        for vp in all_vids:
            rel = os.path.relpath(vp, class_dir)
            uid = rel.replace(os.sep, '_').rsplit('.', 1)[0]
            video_tasks.append(
                (vp, uid, class_name, class_idx,
                 trained_data_path, scenario_id))

    print(f"\nTotal videos to process: {len(video_tasks)}")

    # ---- Parallel video processing ----
    Trainfea_5 = []
    knn_labels = []
    cv2.setNumThreads(0)

    n_cpus = min(MAX_WORKER, os.cpu_count() or 4)
    print(f"Processing with {n_cpus} PROCESSES...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_cpus) as executor:
        futures = {
            executor.submit(process_single_video_scenario, t): t
            for t in video_tasks}
        for future in tqdm(concurrent.futures.as_completed(futures),
                           total=len(video_tasks),
                           desc=f"S{scenario_id} Video Processing"):
            try:
                result = future.result(timeout=300)
                if result is not None:
                    feat, lbl = result
                    Trainfea_5.append(feat)
                    knn_labels.append(lbl)
            except concurrent.futures.TimeoutError:
                task = futures[future]
                print(f"  [TIMEOUT] Skipped: {task[0]}")
            except Exception as e:
                print(f"  [ERROR] {e}")

    Trainfea_5 = np.array(Trainfea_5, dtype=np.float32)
    knn_labels = np.array(knn_labels, dtype=np.float32)

    if len(Trainfea_5) == 0:
        print("ERROR: No features extracted.")
        return None

    print(f"\nFeatures from {len(Trainfea_5)} videos")
    for i, c in enumerate(classes):
        print(f"  '{c}': {int(np.sum(knn_labels == i))}")

    # ---- KNN sanity ----
    knn = cv2.ml.KNearest_create()
    knn.train(Trainfea_5, cv2.ml.ROW_SAMPLE, knn_labels)
    _, results_knn, _, _ = knn.findNearest(Trainfea_5, k=1)
    knn_acc = np.mean(results_knn.flatten() == knn_labels) * 100
    print(f"\nKNN Accuracy (train-on-train): {knn_acc:.2f}%")

    # ---- Prepare CNN data ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CNN Device: {device}")

    for fn in os.listdir(scenario_out):
        fp = os.path.join(scenario_out, fn)
        if os.path.isdir(fp) and len(os.listdir(fp)) == 0:
            os.rmdir(fp)

    actual_classes = sorted([
        d for d in os.listdir(scenario_out)
        if os.path.isdir(os.path.join(scenario_out, d))
    ])
    num_classes = len(actual_classes)
    print(f"CNN classes ({num_classes}): {actual_classes}")

    video_dirs   = []
    video_labels = []
    for ci, cn in enumerate(actual_classes):
        cp = os.path.join(scenario_out, cn)
        for vid_name in sorted(os.listdir(cp)):
            vd = os.path.join(cp, vid_name)
            if os.path.isdir(vd):
                npy_count = len(glob.glob(os.path.join(vd, '*.npy')))
                if npy_count > 0:
                    video_dirs.append(vd)
                    video_labels.append(ci)

    video_labels = np.array(video_labels)
    print(f"\nVideo sequences for CNN: {len(video_dirs)}")
    for ci, cn in enumerate(actual_classes):
        print(f"  '{cn}': {int(np.sum(video_labels == ci))}")

    if len(video_dirs) < N_FOLDS:
        print(f"ERROR: Only {len(video_dirs)} videos — need >= {N_FOLDS}.")
        return None

    # ---- Stratified K-Fold ----
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    agg_preds    = np.zeros(len(video_dirs), dtype=int)
    agg_probs    = np.zeros((len(video_dirs), num_classes))
    agg_features = [None] * len(video_dirs)

    fold_accs              = []
    all_train_loss_curves  = []
    all_val_loss_curves    = []
    all_train_acc_curves   = []
    all_val_acc_curves     = []

    best_model_state = None
    best_fold_acc    = 0.0

    # >>>>>> FIX 6: ALSO SAVE ALL FOLD MODELS <<<<<<
    all_fold_models = {}

    for fold_num, (train_idx, val_idx) in enumerate(
            skf.split(video_dirs, video_labels)):

        print(f"\n{'=' * 60}")
        print(f"S{scenario_id} FOLD {fold_num + 1}/{N_FOLDS}  "
              f"(Train: {len(train_idx)} | Val: {len(val_idx)})")
        print(f"{'=' * 60}")

        train_ds = VideoSequenceDataset(
            [video_dirs[i] for i in train_idx],
            [video_labels[i] for i in train_idx],
            seq_len=SEQ_LEN, img_size=IMG_SIZE,
            num_channels=in_channels)
        val_ds = VideoSequenceDataset(
            [video_dirs[i] for i in val_idx],
            [video_labels[i] for i in val_idx],
            seq_len=SEQ_LEN, img_size=IMG_SIZE,
            num_channels=in_channels)

        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=8, pin_memory=True,
            persistent_workers=True)
        val_loader = DataLoader(
            val_ds, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=8, pin_memory=True,
            persistent_workers=True)

        ModelClass = get_model_class(cfg['model_class'])
        model = ModelClass(
            num_classes=num_classes,
            seq_len=SEQ_LEN,
            in_channels=in_channels
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS)

        n_trainable = sum(
            p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        if fold_num == 0:
            print(f"  Trainable params: {n_trainable:,} / {n_total:,} "
                  f"({100*n_trainable/n_total:.1f}%)")

        fold_tl, fold_vl = [], []
        fold_ta, fold_va = [], []

        for epoch in range(EPOCHS):
            model.train()
            rloss = rcorrect = rtotal = 0
            t0 = time.time()

            pbar = tqdm(train_loader,
                        desc=f"S{scenario_id} F{fold_num+1} "
                             f"E{epoch+1}/{EPOCHS}",
                        leave=False)
            for seqs, lbls in pbar:
                seqs = seqs.to(device)
                lbls = lbls.to(device).long()
                optimizer.zero_grad()
                out  = model(seqs)
                loss = criterion(out, lbls)
                loss.backward()
                optimizer.step()

                rloss    += loss.item() * seqs.size(0)
                _, pred   = torch.max(out, 1)
                rtotal   += lbls.size(0)
                rcorrect += (pred == lbls).sum().item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()
            t_loss = rloss / len(train_loader.dataset)
            t_acc  = 100 * rcorrect / rtotal
            fold_tl.append(t_loss);  fold_ta.append(t_acc)

            model.eval()
            vloss = vcorrect = vtotal = 0
            with torch.no_grad():
                for seqs, lbls in val_loader:
                    seqs = seqs.to(device)
                    lbls = lbls.to(device).long()
                    out  = model(seqs)
                    loss = criterion(out, lbls)
                    vloss    += loss.item() * seqs.size(0)
                    _, pred   = torch.max(out, 1)
                    vtotal   += lbls.size(0)
                    vcorrect += (pred == lbls).sum().item()

            v_loss = vloss / len(val_loader.dataset)
            v_acc  = 100 * vcorrect / vtotal
            fold_vl.append(v_loss);  fold_va.append(v_acc)

            et = time.time() - t0
            print(f"  E{epoch+1:02d}/{EPOCHS} [{et:.1f}s]  "
                  f"Train {t_loss:.4f} / {t_acc:.1f}%  |  "
                  f"Val {v_loss:.4f} / {v_acc:.1f}%")

        all_train_loss_curves.append(fold_tl)
        all_val_loss_curves.append(fold_vl)
        all_train_acc_curves.append(fold_ta)
        all_val_acc_curves.append(fold_va)

        # Collect val predictions
        model.eval()
        f_preds, f_probs, f_feats = [], [], []
        with torch.no_grad():
            for seqs, lbls in val_loader:
                seqs = seqs.to(device)
                out, feats = model(seqs, return_features=True)
                probs = torch.softmax(out, dim=1)
                _, preds = torch.max(out, 1)
                f_preds.extend(preds.cpu().numpy())
                f_probs.extend(probs.cpu().numpy())
                f_feats.extend(feats.cpu().numpy())

        for i, idx in enumerate(val_idx):
            agg_preds[idx]    = f_preds[i]
            agg_probs[idx]    = f_probs[i]
            agg_features[idx] = f_feats[i]

        fold_acc = 100 * np.mean(
            np.array(f_preds) == video_labels[val_idx])
        fold_accs.append(fold_acc)
        print(f"\n  ➜ S{scenario_id} Fold {fold_num+1} "
              f"Accuracy: {fold_acc:.2f}%")

        # >>>>>> FIX 6 continued: save every fold's state <<<<<<
        fold_state = copy.deepcopy(model.state_dict())
        all_fold_models[fold_num + 1] = fold_state

        if fold_acc > best_fold_acc:
            best_fold_acc    = fold_acc
            best_model_state = fold_state

    # ---- Results ----
    agg_features = np.array(agg_features)
    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)

    print(f"\n{'=' * 60}")
    print(f"SCENARIO {scenario_id} — {N_FOLDS}-FOLD RESULTS")
    print(f"  Mean Accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"  Per-fold      : {[f'{a:.2f}%' for a in fold_accs]}")
    print(f"{'=' * 60}")

    report_str = classification_report(
        video_labels, agg_preds, target_names=actual_classes)
    print("\nAggregated Classification Report:")
    print(report_str)

    with open(os.path.join(scenario_out, 'classification_report.txt'), 'w') as f:
        f.write(f"Scenario {scenario_id}: {cfg['name']}\n")
        f.write(f"Input: {cfg['preprocessing']}\n")
        f.write(f"Mean Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%\n")
        f.write(f"Per-fold: {fold_accs}\n\n")
        f.write(report_str)

    # ---- Inference benchmark ----
    ModelClass = get_model_class(cfg['model_class'])
    bench_model = ModelClass(
        num_classes=num_classes,
        seq_len=SEQ_LEN,
        in_channels=in_channels
    ).to(device)
    bench_model.load_state_dict(best_model_state)
    bench_model.eval()

    dummy = torch.randn(
        1, SEQ_LEN, in_channels, IMG_SIZE, IMG_SIZE).to(device)
    with torch.no_grad():
        _ = bench_model(dummy)
    inf_times = []
    with torch.no_grad():
        for _ in range(50):
            t0 = time.time()
            _ = bench_model(dummy)
            inf_times.append(time.time() - t0)
    mean_inf_ms        = np.mean(inf_times) * 1000
    mean_inf_per_frame = mean_inf_ms / SEQ_LEN
    print(f"Inference Time: {mean_inf_ms:.2f} ms/video  "
          f"({mean_inf_per_frame:.2f} ms/frame)")

    # ==========================================
    # >>>>>> FIX 7: SAVE ALL MODELS <<<<<<
    # Best model as self-contained bundle
    # + every fold model separately
    # ==========================================
    save_model_bundle(
        model_state_dict=best_model_state,
        scenario_id=scenario_id,
        cfg=cfg,
        num_classes=num_classes,
        seq_len=SEQ_LEN,
        img_size=IMG_SIZE,
        class_names=actual_classes,
        fold_accs=fold_accs,
        inference_ms=mean_inf_ms,
        save_dir=scenario_out,
    )

    # Save every fold model (for ensemble or per-fold analysis)
    folds_dir = os.path.join(scenario_out, 'fold_models')
    os.makedirs(folds_dir, exist_ok=True)
    for fold_id, state in all_fold_models.items():
        fold_bundle = {
            'model_state_dict': state,
            'scenario_id':      scenario_id,
            'model_class_name': cfg['model_class'],
            'in_channels':      in_channels,
            'num_classes':      num_classes,
            'seq_len':          SEQ_LEN,
            'img_size':         IMG_SIZE,
            'class_names':      actual_classes,
            'fold_id':          fold_id,
            'fold_accuracy':    fold_accs[fold_id - 1],
        }
        torch.save(fold_bundle, os.path.join(
            folds_dir, f'fold_{fold_id}_model.pth'))
    print(f"  ✅ All {N_FOLDS} fold models saved to: {folds_dir}")

    # ---- Plotting ----
    prefix = f's{scenario_id}_'

    def save_and_display(fig, filename):
        sp = os.path.join(scenario_out, filename)
        fig.savefig(sp, dpi=300, bbox_inches='tight')
        print(f"  Saved: {sp}")
        plt.show(block=False)
        plt.pause(1)
        plt.close(fig)

    # Training curves
    fig1, axes = plt.subplots(1, 2, figsize=(15, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.5, N_FOLDS))
    for i in range(N_FOLDS):
        axes[0].plot(all_train_loss_curves[i], color=colors[i],
                     alpha=0.5, label=f'Train F{i+1}')
        axes[0].plot(all_val_loss_curves[i], color=colors[i],
                     alpha=0.9, linestyle='--', label=f'Val F{i+1}')
    axes[0].set_title(f'S{scenario_id} Loss')
    axes[0].set_xlabel('Epoch');  axes[0].set_ylabel('Loss')
    axes[0].legend(fontsize=7);   axes[0].grid(True)
    for i in range(N_FOLDS):
        axes[1].plot(all_train_acc_curves[i], color=colors[i],
                     alpha=0.5, label=f'Train F{i+1}')
        axes[1].plot(all_val_acc_curves[i], color=colors[i],
                     alpha=0.9, linestyle='--', label=f'Val F{i+1}')
    axes[1].set_title(f'S{scenario_id} Accuracy')
    axes[1].set_xlabel('Epoch');  axes[1].set_ylabel('Acc %')
    axes[1].legend(fontsize=7);   axes[1].grid(True)
    plt.suptitle(f"Scenario {scenario_id}: {cfg['name']} | "
                 f"{cfg['preprocessing']}", fontsize=13)
    plt.tight_layout()
    save_and_display(fig1, prefix + 'training_curves.png')

    # Confusion matrix
    fig2 = plt.figure(figsize=(10, 8))
    cmat = confusion_matrix(video_labels, agg_preds)
    sns.heatmap(cmat, annot=True, fmt='d', cmap='Blues',
                xticklabels=actual_classes, yticklabels=actual_classes)
    plt.title(f'S{scenario_id} Confusion Matrix ({N_FOLDS}-Fold)\n'
              f'{cfg["name"]} — Acc: {mean_acc:.2f}% ± {std_acc:.2f}%')
    plt.xlabel('Predicted');  plt.ylabel('True')
    save_and_display(fig2, prefix + 'confusion_matrix.png')

    # ROC curve
    fig3 = plt.figure(figsize=(10, 8))
    binarized = label_binarize(video_labels, classes=range(num_classes))
    if num_classes == 2:
        binarized = np.hstack([1 - binarized, binarized])
    auc_scores = {}
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(binarized[:, i], agg_probs[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[actual_classes[i]] = roc_auc
        plt.plot(fpr, tpr, lw=2,
                 label=f'{actual_classes[i]} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'navy', lw=2, linestyle='--')
    plt.title(f'S{scenario_id} ROC Curve ({N_FOLDS}-Fold)')
    plt.xlabel('FPR');  plt.ylabel('TPR')
    plt.legend(loc='lower right')
    save_and_display(fig3, prefix + 'roc_curve.png')

    # Per-fold bar chart
    fig5 = plt.figure(figsize=(8, 5))
    bars = plt.bar(range(1, N_FOLDS + 1), fold_accs,
                   color='steelblue', edgecolor='navy', alpha=0.8)
    plt.axhline(y=mean_acc, color='red', linestyle='--',
                label=f'Mean: {mean_acc:.2f}%')
    plt.fill_between(
        [0.5, N_FOLDS + 0.5],
        mean_acc - std_acc, mean_acc + std_acc,
        alpha=0.15, color='red',
        label=f'±1 Std: {std_acc:.2f}%')
    for bar, acc in zip(bars, fold_accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{acc:.1f}%', ha='center', fontsize=10, fontweight='bold')
    plt.xlabel('Fold');  plt.ylabel('Accuracy (%)')
    plt.title(f'S{scenario_id} Per-Fold Accuracy — {cfg["name"]}')
    plt.xticks(range(1, N_FOLDS + 1))
    plt.legend();  plt.grid(axis='y', alpha=0.3)
    save_and_display(fig5, prefix + 'fold_accuracy_bars.png')

    # t-SNE
    print(f"\nComputing t-SNE for S{scenario_id}...")
    perp = min(30, len(agg_features) - 1)
    perp = max(perp, 2)
    tsne     = TSNE(n_components=2, random_state=42, perplexity=perp)
    tsne_res = tsne.fit_transform(agg_features)

    fig4 = plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_res[:, 0], tsne_res[:, 1],
                          c=video_labels, cmap='tab10', alpha=0.7, s=40)
    plt.title(f'S{scenario_id} t-SNE — {cfg["name"]}')
    plt.xlabel('Dim 1');  plt.ylabel('Dim 2')
    plt.legend(handles=scatter.legend_elements()[0],
               labels=actual_classes, title='Classes')
    save_and_display(fig4, prefix + 'tsne.png')

    return {
        'scenario_id':    scenario_id,
        'model_name':     cfg['name'],
        'preprocessing':  cfg['preprocessing'],
        'mean_accuracy':  mean_acc,
        'std_accuracy':   std_acc,
        'fold_accs':      fold_accs,
        'inference_ms':   mean_inf_ms,
        'inf_per_frame':  mean_inf_per_frame,
        'knn_accuracy':   knn_acc,
        'auc_scores':     auc_scores,
        'num_videos':     len(video_dirs),
    }


# ==========================================
# COMPARISON TABLE & PLOTS
# ==========================================
def generate_comparison_outputs(all_results, trained_data_path, N_FOLDS):
    comp_dir = os.path.join(trained_data_path, 'comparison')
    os.makedirs(comp_dir, exist_ok=True)

    # Text table
    header = (f"{'Scenario':<10} {'Model Architecture':<30} "
              f"{'Preprocessing Input':<35} "
              f"{'Accuracy':<18} {'Inference Time':<15}")
    sep = '-' * len(header)
    lines = [header, sep]
    for r in all_results:
        acc_str = f"{r['mean_accuracy']:.2f}% ± {r['std_accuracy']:.2f}%"
        inf_str = f"{r['inference_ms']:.2f} ms"
        line = (f"{r['scenario_id']:<10} {r['model_name']:<30} "
                f"{r['preprocessing']:<35} "
                f"{acc_str:<18} {inf_str:<15}")
        lines.append(line)
    table_str = '\n'.join(lines)
    print(f"\n{'=' * 80}")
    print("ABLATION STUDY COMPARISON TABLE")
    print(f"{'=' * 80}")
    print(table_str)

    with open(os.path.join(comp_dir, 'ablation_table.txt'), 'w') as f:
        f.write(table_str)

    # LaTeX table
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation study results with "
        f"{N_FOLDS}-fold cross-validation.}}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{clllr}",
        r"\hline",
        r"\textbf{Scenario} & \textbf{Model Architecture} & "
        r"\textbf{Preprocessing Input} & \textbf{Accuracy} & "
        r"\textbf{Inference} \\",
        r"\hline",
    ]
    for r in all_results:
        acc  = (f"${r['mean_accuracy']:.2f}\\% "
                f"\\pm {r['std_accuracy']:.2f}\\%$")
        inf  = f"{r['inference_ms']:.2f} ms"
        name = r['model_name'].replace('(', r'\textrm{(').replace(')', r')}')
        pre  = r['preprocessing'].replace('+', r'{+}')
        latex_lines.append(
            f"  {r['scenario_id']} & {name} & {pre} & {acc} & {inf} \\\\")
    latex_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(comp_dir, 'ablation_table.tex'), 'w') as f:
        f.write('\n'.join(latex_lines))

    # JSON
    json_safe = []
    for r in all_results:
        rc = dict(r)
        rc['fold_accs']   = [float(a) for a in rc['fold_accs']]
        rc['auc_scores']  = {k: float(v) for k, v in rc['auc_scores'].items()}
        json_safe.append(rc)
    with open(os.path.join(comp_dir, 'all_scenario_metrics.json'), 'w') as f:
        json.dump(json_safe, f, indent=2)

    # ---- Combined accuracy bar chart ----
    fig, ax = plt.subplots(figsize=(14, 6))
    means    = [r['mean_accuracy'] for r in all_results]
    stds     = [r['std_accuracy'] for r in all_results]
    x_labels = [f"S{r['scenario_id']}\n{r['model_name']}\n"
                f"{r['preprocessing']}" for r in all_results]
    colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(all_results)))
    bars = ax.bar(range(len(all_results)), means, yerr=stds,
                  color=colors_bar, edgecolor='black', capsize=5, alpha=0.85)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.5,
                f'{m:.2f}%', ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(range(len(all_results)))
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'Ablation Study: {N_FOLDS}-Fold Accuracy')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    sp = os.path.join(comp_dir, 'ablation_accuracy_comparison.png')
    fig.savefig(sp, dpi=300, bbox_inches='tight')
    plt.show(block=False);  plt.pause(2);  plt.close(fig)

    # ---- Inference time comparison ----
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    inf_times = [r['inference_ms'] for r in all_results]
    bars2 = ax2.bar(range(len(all_results)), inf_times,
                    color='coral', edgecolor='darkred', alpha=0.8)
    for bar, t in zip(bars2, inf_times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{t:.2f} ms', ha='center', fontsize=10, fontweight='bold')
    ax2.set_xticks(range(len(all_results)))
    ax2.set_xticklabels([f"S{r['scenario_id']}" for r in all_results])
    ax2.set_ylabel('Inference Time (ms)')
    ax2.set_title('Inference Time per Scenario')
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    sp2 = os.path.join(comp_dir, 'inference_time_comparison.png')
    fig2.savefig(sp2, dpi=300, bbox_inches='tight')
    plt.show(block=False);  plt.pause(2);  plt.close(fig2)

    # ---- Accuracy vs inference scatter ----
    fig3, ax3 = plt.subplots(figsize=(10, 7))
    for r in all_results:
        ax3.scatter(r['inference_ms'], r['mean_accuracy'],
                    s=200, zorder=5, edgecolors='black')
        ax3.annotate(
            f"S{r['scenario_id']}\n{r['mean_accuracy']:.1f}%",
            (r['inference_ms'], r['mean_accuracy']),
            textcoords='offset points', xytext=(10, 10),
            fontsize=9, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='gray'))
    ax3.set_xlabel('Inference Time (ms)')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Accuracy vs. Inference Time Trade-off')
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    sp3 = os.path.join(comp_dir, 'accuracy_vs_inference.png')
    fig3.savefig(sp3, dpi=300, bbox_inches='tight')
    plt.show(block=False);  plt.pause(2);  plt.close(fig3)

    # ---- Per-fold grouped bars ----
    fig4, ax4 = plt.subplots(figsize=(14, 6))
    n_s = len(all_results)
    n_f = len(all_results[0]['fold_accs'])
    w   = 0.8 / n_s
    x_base = np.arange(n_f)
    colors_g = plt.cm.Set2(np.linspace(0, 1, n_s))
    for si, r in enumerate(all_results):
        offsets = x_base + si * w - (n_s - 1) * w / 2
        ax4.bar(offsets, r['fold_accs'], w * 0.9,
                label=f"S{r['scenario_id']}: {r['model_name']}",
                color=colors_g[si], edgecolor='black', alpha=0.85)
    ax4.set_xticks(x_base)
    ax4.set_xticklabels([f'Fold {i+1}' for i in range(n_f)])
    ax4.set_ylabel('Accuracy (%)')
    ax4.set_title('Per-Fold Accuracy Across Scenarios')
    ax4.legend(fontsize=8)
    ax4.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    sp4 = os.path.join(comp_dir, 'per_fold_grouped_bars.png')
    fig4.savefig(sp4, dpi=300, bbox_inches='tight')
    plt.show(block=False);  plt.pause(2);  plt.close(fig4)

    # >>>>>> FIX 8: MODEL INVENTORY TABLE <<<<<<
    print(f"\n{'=' * 70}")
    print("SAVED MODEL INVENTORY")
    print(f"{'=' * 70}")
    print(f"{'Scenario':<10} {'Model File':<50} {'Accuracy':<15}")
    print('-' * 75)
    for r in all_results:
        sid = r['scenario_id']
        bundle_file = f"scenario_{sid}/model_bundle_scenario_{sid}.pth"
        acc_str = f"{r['mean_accuracy']:.2f}%"
        print(f"S{sid:<9} {bundle_file:<50} {acc_str:<15}")
        for fold_i in range(1, N_FOLDS + 1):
            fold_file = f"scenario_{sid}/fold_models/fold_{fold_i}_model.pth"
            fold_acc  = f"{r['fold_accs'][fold_i-1]:.2f}%"
            print(f"{'':>10} {fold_file:<50} {fold_acc:<15}")

    print(f"\n✅ All comparison outputs saved to: {comp_dir}")


# ==========================================
# MAIN
# ==========================================
def main():
    # ──────────── CONFIGURATION ────────────
    dataset_path       = r'C:\Image_subtraction_dataset\susp_nonsusp'
    trained_data_path  = r'C:\Image_subtraction_dataset\susp_nonsusp_trained'

    MAX_VIDEOS_PER_CLASS = None
    MAX_WORKER           = 31
    SEQ_LEN              = 16
    IMG_SIZE             = 128
    BATCH_SIZE           = 12
    EPOCHS               = 22
    LEARNING_RATE        = 3e-3
    N_FOLDS              = 5

    SCENARIOS_TO_RUN = [9, 10]
    # ───────────────────────────────────────

    os.makedirs(trained_data_path, exist_ok=True)

    all_results = []

    for scenario_id in SCENARIOS_TO_RUN:
        result = run_scenario(
            scenario_id=scenario_id,
            dataset_path=dataset_path,
            trained_data_path=trained_data_path,
            MAX_VIDEOS_PER_CLASS=MAX_VIDEOS_PER_CLASS,
            MAX_WORKER=MAX_WORKER,
            SEQ_LEN=SEQ_LEN,
            IMG_SIZE=IMG_SIZE,
            BATCH_SIZE=BATCH_SIZE,
            EPOCHS=EPOCHS,
            LEARNING_RATE=LEARNING_RATE,
            N_FOLDS=N_FOLDS)
        if result is not None:
            all_results.append(result)

    if len(all_results) > 0:
        generate_comparison_outputs(all_results, trained_data_path, N_FOLDS)

    print(f"\n{'=' * 70}")
    print("✅ ALL SCENARIOS AND COMPARISONS COMPLETED!")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()