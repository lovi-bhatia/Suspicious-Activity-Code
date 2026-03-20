# import os
# import cv2
# import torch
# import torch.nn as nn
# from torchvision import transforms
# import numpy as np
# import pywt
# from collections import Counter
# from tqdm import tqdm
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import (
#     classification_report, 
#     confusion_matrix, 
#     accuracy_score, 
#     precision_recall_fscore_support,
#     roc_curve,
#     auc
# )
# from sklearn.preprocessing import label_binarize

# # ==========================================
# # 1. SETUP PATHS
# # ==========================================
# TEST_DIR = 'F:\\ucf101\\test' # Update this if your test folder is named differently
# MODEL_WEIGHTS = 'F:\\ucf101\\Trained_data\\action_cnn_model.pth'
# TRAIN_DIR = 'F:\\ucf101\\train2' # <--- ADD THIS

# # ==========================================
# # 2. DEFINE THE CNN MODEL (Matches Training)
# # ==========================================
# class ActionCNN(nn.Module):
#     def __init__(self, num_classes=1):
#         super(ActionCNN, self).__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(3, 8, kernel_size=3, padding=1),
#             nn.BatchNorm2d(8),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=3, stride=2, padding=1), 
#             nn.Conv2d(8, 16, kernel_size=3, padding=1),
#             nn.BatchNorm2d(16),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=3, stride=2, padding=1), 
#             nn.Conv2d(16, 32, kernel_size=3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
#             nn.Conv2d(32, 32, kernel_size=3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2, stride=2) 
#         )
#         self.flatten = nn.Flatten()
#         self.dropout = nn.Dropout(0.1)
#         self.fc = nn.Linear(32 * 8 * 8, num_classes)

#     def forward(self, x):
#         x = self.features(x)
#         features = self.flatten(x)
#         out = self.dropout(features)
#         return self.fc(out)

# # ==========================================
# # 3. FAST PREPROCESSING FUNCTIONS
# # ==========================================
# def wthresh(arr, thresh_type, value):
#     if thresh_type == 's':
#         return np.sign(arr) * np.maximum(np.abs(arr) - value, 0)
#     return arr

# def process_frame_for_cnn(frame, hog):
#     """Applies Wavelet Transform and HOG, skipping EMSeg for speed."""
#     I1 = cv2.resize(frame, (128, 128))
    
#     Filt = cv2.GaussianBlur(I1, (3, 3), 0.5)
#     b = cv2.cvtColor(Filt, cv2.COLOR_BGR2GRAY).astype(np.float64)
    
#     coeffs = pywt.dwt2(b, 'db2')
#     a1, (b1, c1, d1) = coeffs
    
#     v1 = (np.median(np.abs(b1)) / 0.6745)
#     b1 = wthresh(b1, 's', v1)
#     v2 = (np.median(np.abs(c1)) / 0.6745)
#     c1 = wthresh(c1, 's', v2)
#     v3 = (np.median(np.abs(d1)) / 0.6745)
#     d1 = wthresh(d1, 's', v3)
    
#     c = pywt.idwt2((a1, (b1, c1, d1)), 'db2')
#     curvelet_img = np.uint8(np.clip(c, 0, 255))
#     curvelet_rgb = cv2.cvtColor(curvelet_img, cv2.COLOR_GRAY2BGR)
    
#     detect_frame = cv2.resize(I1, (300, 300))
#     (bboxes, weights) = hog.detectMultiScale(detect_frame, winStride=(6,6), padding=(8,8), scale=1.05)
    
#     I4 = curvelet_rgb.copy()
#     scale_x = I4.shape[1] / 300.0
#     scale_y = I4.shape[0] / 300.0
    
#     for (x, y, w, h) in bboxes:
#         x_scaled = int(x * scale_x)
#         y_scaled = int(y * scale_y)
#         w_scaled = int(w * scale_x)
#         h_scaled = int(h * scale_y)
#         cv2.rectangle(I4, (x_scaled, y_scaled), (x_scaled+w_scaled, y_scaled+h_scaled), (0, 255, 0), 1)
        
#     final_img = cv2.cvtColor(cv2.resize(I4, (128, 128)), cv2.COLOR_BGR2RGB)
#     return final_img

# # ==========================================
# # 4. MAIN EVALUATION LOOP
# # ==========================================
# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")

#     # Grab the 53 classes directly from the training folder
#     classes = [d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))]
#     classes.sort()
#     num_classes = len(classes)
    
#     if num_classes == 0:
#         print(f"Error: No class folders found in {TEST_DIR}")
#         return
        
#     print(f"Found {num_classes} classes: {classes}")

#     # Load Model
#     model = ActionCNN(num_classes=num_classes).to(device)
#     if os.path.exists(MODEL_WEIGHTS):
#         model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
#         print("Successfully loaded model weights.")
#     else:
#         print(f"Error: Could not find model weights at {MODEL_WEIGHTS}")
#         return
#     model.eval()

#     transform = transforms.Compose([transforms.ToTensor()])
#     hog = cv2.HOGDescriptor()
#     hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

#     y_true_video = []
#     y_pred_video = []
#     y_probs_video = []

#     print("\nStarting Evaluation on a subset of 20 Raw Videos per class...")
    
#     for class_idx, class_name in enumerate(classes):
#         class_dir = os.path.join(TEST_DIR, class_name)
        
#         # 1. Get ALL valid video files
#         all_videos = [f for f in os.listdir(class_dir) if f.endswith(('.mp4', '.avi'))]
        
#         # 2. Slice to keep only the first 20 videos (THE NEW FIX)
#         selected_videos = all_videos[:20]
        
#         pbar = tqdm(selected_videos, desc=f"Evaluating {class_name}")
        
#         for vid_file in pbar:
#             vid_path = os.path.join(class_dir, vid_file)
#             cap = cv2.VideoCapture(vid_path)
            
#             frame_count = 0
#             vid_frame_preds = []
#             vid_frame_probs = []
            
#             while True:
#                 ret, frame = cap.read()
#                 if not ret: break
                
#                 if frame_count % 5 == 0:
#                     processed_img = process_frame_for_cnn(frame, hog)
#                     img_tensor = transform(processed_img).unsqueeze(0).to(device)
                    
#                     with torch.no_grad():
#                         outputs = model(img_tensor)
#                         probs = torch.softmax(outputs, dim=1)
#                         _, predicted_idx = torch.max(probs, 1)
                        
#                         vid_frame_preds.append(predicted_idx.item())
#                         vid_frame_probs.append(probs.cpu().numpy()[0])
                        
#                 frame_count += 1
                
#             cap.release()
            
#             if vid_frame_preds:
#                 most_common_pred = Counter(vid_frame_preds).most_common(1)[0][0]
#                 avg_vid_probs = np.mean(vid_frame_probs, axis=0)
                
#                 y_true_video.append(class_idx)
#                 y_pred_video.append(most_common_pred)
#                 y_probs_video.append(avg_vid_probs)

#     # ==========================================
#     # 5. GENERATE FINAL REPORT
#     # ==========================================
#     y_true_video = np.array(y_true_video)
#     y_pred_video = np.array(y_pred_video)
#     y_probs_video = np.array(y_probs_video)

#     if len(y_true_video) == 0:
#         print("No videos were processed successfully.")
#         return

#     accuracy = accuracy_score(y_true_video, y_pred_video)
#     precision, recall, f1, _ = precision_recall_fscore_support(y_true_video, y_pred_video, average='weighted', zero_division=0)

#     print("\n" + "="*50)
#     print("     VIDEO-LEVEL TEST SET PERFORMANCE (20/CLASS)")
#     print("="*50)
#     print(f"Total Videos Tested : {len(y_true_video)}")
#     print(f"Overall Accuracy    : {accuracy*100:.2f}%")
#     print(f"Weighted Precision  : {precision:.4f}")
#     print(f"Weighted Recall     : {recall:.4f}")
#     print(f"Weighted F1-Score   : {f1:.4f}")
#     print("="*50)

#     print("\nDETAILED CLASSIFICATION REPORT:")
#     print(classification_report(y_true_video, y_pred_video, target_names=classes, zero_division=0))

#     # --- Plot Confusion Matrix ---
#     plt.figure(figsize=(10, 8))
#     cmat = confusion_matrix(y_true_video, y_pred_video)
#     sns.heatmap(cmat, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
#     plt.title(f'Test Set Confusion Matrix (Acc: {accuracy*100:.1f}%)')
#     plt.xlabel('Predicted Class')
#     plt.ylabel('True Class')
#     plt.tight_layout()
#     cmat_path = os.path.join(TEST_DIR, 'test_subset_confusion_matrix.png')
#     plt.savefig(cmat_path, dpi=300)
#     print(f"\nSaved Confusion Matrix to: {cmat_path}")
    
#     # --- Plot ROC Curve ---
#     if num_classes > 1:
#         plt.figure(figsize=(10, 8))
#         binarized_labels = label_binarize(y_true_video, classes=range(num_classes))
        
#         for i in range(num_classes):
#             if np.sum(binarized_labels[:, i]) > 0: 
#                 fpr, tpr, _ = roc_curve(binarized_labels[:, i], y_probs_video[:, i])
#                 roc_auc = auc(fpr, tpr)
#                 plt.plot(fpr, tpr, lw=2, label=f'{classes[i]} (AUC = {roc_auc:.2f})')
                
#         plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
#         plt.title('Multi-Class ROC Curve (Video-Level)')
#         plt.xlabel('False Positive Rate')
#         plt.ylabel('True Positive Rate')
#         plt.legend(loc="lower right")
#         roc_path = os.path.join(TEST_DIR, 'test_subset_roc_curve.png')
#         plt.savefig(roc_path, dpi=300)
#         print(f"Saved ROC Curve to: {roc_path}")

# if __name__ == '__main__':
#     main()



import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import os
import cv2
import glob
import numpy as np
import pywt
import json
import time
import torch
import torch.nn as nn
from torchvision import models
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ==========================================
# 1. HELPER FUNCTIONS (SAME AS TRAINING)
# ==========================================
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
    a2 = datos[valid_idx] - f_valid; a1 = 1.0 - a2
    np.add.at(h, f_valid - 1, a1); np.add.at(h, f_valid, a2)
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float64)
    h = np.convolve(h, kernel, mode='full')
    h = h[2:-2]
    if np.sum(h) > 0:
        h = h / np.sum(h)
    return h

def gaussian_distribution(m, v, g, x):
    x = np.ravel(x); m = np.ravel(m)
    v = np.ravel(v); g = np.ravel(g)
    y = np.zeros((len(x), len(m)))
    for i in range(len(m)):
        d = x - m[i]
        amp = g[i] / np.sqrt(2 * np.pi * v[i])
        y[:, i] = amp * np.exp(-0.5 * (d * d) / v[i])
    return y

def EMSeg_python(ima, k, downsample_size=64):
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

def compute_optical_flow_farneback(prev_gray, curr_gray):
    return cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


# ==========================================
# 2. MODEL DEFINITIONS (SAME AS TRAINING)
# ==========================================
class BaselineMobileNetV2(nn.Module):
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
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride,
                                 padding=old_conv.padding,
                                 bias=(old_conv.bias is not None))
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight.clone()
                if in_channels > 3:
                    nn.init.kaiming_normal_(new_conv.weight[:, 3:], mode='fan_out')
                    new_conv.weight[:, 3:] *= 0.1
            backbone.features[0][0] = new_conv
        if freeze_backbone:
            for name, param in backbone.features.named_parameters():
                if in_channels != 3:
                    param.requires_grad = name.startswith('0.0.')
                else:
                    param.requires_grad = False
        self.backbone = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x, return_features=False):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.pool(feats).flatten(1)
        feats = feats.view(B, T, -1)
        pooled = feats.mean(dim=1)
        out = self.fc(self.dropout(pooled))
        if return_features:
            return out, pooled
        return out


class TemporalAttentionModel(nn.Module):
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
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                 kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride,
                                 padding=old_conv.padding,
                                 bias=(old_conv.bias is not None))
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight.clone()
                if in_channels > 3:
                    nn.init.kaiming_normal_(new_conv.weight[:, 3:], mode='fan_out')
                    new_conv.weight[:, 3:] *= 0.1
            backbone.features[0][0] = new_conv
        if freeze_backbone:
            for name, param in backbone.features.named_parameters():
                if in_channels != 3:
                    param.requires_grad = name.startswith('0.0.')
                else:
                    param.requires_grad = False
        self.backbone = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 1280
        self.feat_dim = feat_dim
        self.pos_encoding = nn.Parameter(torch.randn(1, seq_len, feat_dim) * 0.02)
        self.attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=4,
                                               dropout=0.1, batch_first=True)
        self.layer_norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_features=False):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.pool(feats).flatten(1)
        feats = feats.view(B, T, -1)
        feats = feats + self.pos_encoding[:, :T, :]
        attn_out, _ = self.attention(feats, feats, feats)
        attn_out = self.layer_norm(attn_out + feats)
        pooled = attn_out.mean(dim=1)
        out = self.fc(self.dropout(pooled))
        if return_features:
            return out, pooled
        return out


MODEL_REGISTRY = {
    'BaselineMobileNetV2': BaselineMobileNetV2,
    'TemporalAttentionModel': TemporalAttentionModel,
}

SCENARIO_CONFIG = {
    1: {'name': 'MobileNetV2 (Baseline)',            'preprocessing': 'Raw RGB (3-Ch)',              'model_class': 'BaselineMobileNetV2',   'in_channels': 3, 'use_attention': False, 'use_wavelet': False, 'use_em': False, 'use_flow': False},
    2: {'name': 'MobileNetV2 + Attention',           'preprocessing': 'Raw RGB (3-Ch)',              'model_class': 'TemporalAttentionModel','in_channels': 3, 'use_attention': True,  'use_wavelet': False, 'use_em': False, 'use_flow': False},
    3: {'name': 'MobileNetV2 + Attention',           'preprocessing': 'Raw RGB + Flow (5-Ch)',       'model_class': 'TemporalAttentionModel','in_channels': 5, 'use_attention': True,  'use_wavelet': False, 'use_em': False, 'use_flow': True},
    4: {'name': 'MobileNetV2 + Attention',           'preprocessing': 'EM-Masked RGB + Flow (5-Ch)', 'model_class': 'TemporalAttentionModel','in_channels': 5, 'use_attention': True,  'use_wavelet': False, 'use_em': True,  'use_flow': True},
    5: {'name': 'Proposed (Full Pipeline)',           'preprocessing': 'Wavelet-EM RGB + Flow (5-Ch)','model_class': 'TemporalAttentionModel','in_channels': 5, 'use_attention': True,  'use_wavelet': True,  'use_em': True,  'use_flow': True},
    6: {'name': 'MobileNetV2 + Optical Flow',        'preprocessing': 'Raw RGB + Flow (5-Ch)',       'model_class': 'BaselineMobileNetV2',   'in_channels': 5, 'use_attention': False, 'use_wavelet': False, 'use_em': False, 'use_flow': True},
    7: {'name': 'MobileNetV2 + EM + Flow',           'preprocessing': 'EM-Masked RGB + Flow (5-Ch)', 'model_class': 'BaselineMobileNetV2',   'in_channels': 5, 'use_attention': False, 'use_wavelet': False, 'use_em': True,  'use_flow': True},
    8: {'name': 'MobileNetV2 + Wavelet + EM + Flow', 'preprocessing': 'Wavelet-EM RGB + Flow (5-Ch)','model_class': 'BaselineMobileNetV2',   'in_channels': 5, 'use_attention': False, 'use_wavelet': True,  'use_em': True,  'use_flow': True},
    9: {'name': 'MobileNetV2 + Attention + Wavelet + EM',           'preprocessing': 'Raw RGB (3-Ch)',              'model_class': 'TemporalAttentionModel','in_channels': 3, 'use_attention': True,  'use_wavelet': True,  'use_em': True,  'use_flow': False},
    10: {'name': 'MobileNetV2 + Attention + Wavelet + Flow', 'preprocessing': 'Raw RGB (3-Ch)', 'model_class':   'TemporalAttentionModel', 'in_channels':   5,  'use_attention':  True, 'use_wavelet': True, 'use_em': False,'use_flow': True, },
}


# ==========================================
# 3. LOAD MODEL FROM SAVED BUNDLE
# ==========================================
def load_model_from_bundle(bundle_path, device):
    bundle = torch.load(bundle_path, map_location=device, weights_only=False)
    ModelClass = MODEL_REGISTRY[bundle['model_class_name']]
    model = ModelClass(
        num_classes=bundle['num_classes'],
        seq_len=bundle['seq_len'],
        in_channels=bundle['in_channels'],
    ).to(device)
    model.load_state_dict(bundle['model_state_dict'])
    model.eval()
    return model, bundle['class_names'], bundle


# ==========================================
# 4. PREPROCESSING PIPELINE (PER-SCENARIO)
#    Also returns intermediate visualizations
# ==========================================
def preprocess_video_for_scenario(video_path, scenario_id, seq_len=16,
                                   img_size=128, return_viz=False):
    """
    Preprocess a video according to scenario flags.
    
    Returns:
        tensor     : (1, T, C, H, W) ready for model
        viz_stages : dict of intermediate images (if return_viz=True)
    """
    cfg = SCENARIO_CONFIG[scenario_id]
    use_wavelet = cfg['use_wavelet']
    use_em      = cfg['use_em']
    use_flow    = cfg['use_flow']
    in_channels = cfg['in_channels']

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    raw_frames = []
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
        raise ValueError(f"No frames in: {video_path}")

    # Storage for visualization
    viz = {
        'raw': [],
        'wavelet_denoised': [],
        'em_mask': [],
        'em_cleaned': [],
        'flow_mag': [],
        'final': [],
    }

    processed_frames = []
    prev_gray = None
    flow_clip = 20.0

    for I1 in raw_frames:
        if return_viz:
            viz['raw'].append(cv2.cvtColor(
                cv2.resize(I1, (img_size, img_size)), cv2.COLOR_BGR2RGB))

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
            if return_viz:
                viz['wavelet_denoised'].append(
                    cv2.resize(processing_gray, (img_size, img_size)))
        else:
            processing_gray = cv2.cvtColor(I1, cv2.COLOR_BGR2GRAY)
            if return_viz:
                viz['wavelet_denoised'].append(
                    cv2.resize(processing_gray, (img_size, img_size)))

        # EM
        if use_em:
            mask = EMSeg_python(processing_gray, k=3, downsample_size=64)
            counts = np.bincount(mask.flatten())
            bg_val = np.argmax(counts)
            binary_mask = np.where(mask == bg_val, 0, 255).astype(np.uint8)
            I1_cleaned = cv2.bitwise_and(I1, I1, mask=binary_mask)
            if return_viz:
                viz['em_mask'].append(
                    cv2.resize(binary_mask, (img_size, img_size)))
                viz['em_cleaned'].append(cv2.cvtColor(
                    cv2.resize(I1_cleaned, (img_size, img_size)),
                    cv2.COLOR_BGR2RGB))
        else:
            I1_cleaned = I1.copy()
            if return_viz:
                viz['em_mask'].append(
                    np.ones((img_size, img_size), dtype=np.uint8) * 255)
                viz['em_cleaned'].append(cv2.cvtColor(
                    cv2.resize(I1_cleaned, (img_size, img_size)),
                    cv2.COLOR_BGR2RGB))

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
            if return_viz:
                mag = np.sqrt(flow[:, :, 0]**2 + flow[:, :, 1]**2)
                mag_norm = np.uint8(np.clip(mag / 20.0 * 255, 0, 255))
                viz['flow_mag'].append(
                    cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET))
        else:
            if return_viz:
                viz['flow_mag'].append(
                    np.zeros((img_size, img_size, 3), dtype=np.uint8))
        prev_gray = curr_gray

        # Normalize & stack
        rgb = I8.astype(np.float32) / 255.0
        if use_flow:
            flow_norm = np.clip(flow, -flow_clip, flow_clip)
            flow_norm = (flow_norm + flow_clip) / (2.0 * flow_clip)
            combined = np.concatenate(
                [rgb, flow_norm.astype(np.float32)], axis=2)
        else:
            combined = rgb

        if return_viz:
            viz['final'].append(cv2.cvtColor(I8, cv2.COLOR_BGR2RGB))

        processed_frames.append(
            torch.from_numpy(combined).permute(2, 0, 1))

    # Temporal sampling
    n = len(processed_frames)
    if n >= seq_len:
        indices = np.linspace(0, n - 1, seq_len, dtype=int)
    else:
        indices = list(range(n))
        while len(indices) < seq_len:
            indices.append(indices[-1])

    seq = torch.stack([processed_frames[i] for i in indices])
    seq = seq.unsqueeze(0)  # (1, T, C, H, W)

    return seq, viz if return_viz else None, indices


# ==========================================
# 5. SINGLE VIDEO → ALL SCENARIOS INFERENCE
# ==========================================
def infer_all_scenarios(video_path, trained_data_path, device,
                        scenarios=None, seq_len=16, img_size=128,
                        num_warmup=3, num_runs=20):
    """
    Run inference on ONE video through ALL scenario models.
    
    Returns:
        results : list of dicts with prediction, probs, timing, viz
    """
    if scenarios is None:
        scenarios = sorted([
            int(d.split('_')[1])
            for d in os.listdir(trained_data_path)
            if d.startswith('scenario_') and
               os.path.isdir(os.path.join(trained_data_path, d))
        ])

    results = []
    for sid in tqdm(scenarios, desc="Scenarios"):
        bundle_path = os.path.join(
            trained_data_path, f'scenario_{sid}',
            f'model_bundle_scenario_{sid}.pth')
        if not os.path.exists(bundle_path):
            print(f"  [SKIP] S{sid}: bundle not found")
            continue

        model, class_names, bundle = load_model_from_bundle(
            bundle_path, device)

        # Preprocess with visualization for first scenario only to save time
        # (and for scenario 5 always, since it's the proposed method)
        get_viz = True #(sid == scenarios[0] or sid == 5)
        seq_tensor, viz, sample_indices = preprocess_video_for_scenario(
            video_path, sid, seq_len=seq_len,
            img_size=img_size, return_viz=get_viz)
        seq_tensor = seq_tensor.to(device)

        # ---- Warmup ----
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(seq_tensor)

        # ---- Timed inference ----
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timings = []
        with torch.no_grad():
            for _ in range(num_runs):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out, feats = model(seq_tensor, return_features=True)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                timings.append((time.perf_counter() - t0) * 1000)

        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

        # ---- Preprocessing time measurement ----
        t_pre_start = time.perf_counter()
        _ = preprocess_video_for_scenario(
            video_path, sid, seq_len=seq_len,
            img_size=img_size, return_viz=False)
        preprocess_ms = (time.perf_counter() - t_pre_start) * 1000

        results.append({
            'scenario_id':      sid,
            'scenario_name':    SCENARIO_CONFIG[sid]['name'],
            'preprocessing':    SCENARIO_CONFIG[sid]['preprocessing'],
            'class_names':      class_names,
            'predicted_class':  class_names[pred_idx],
            'predicted_idx':    pred_idx,
            'probabilities':    {class_names[i]: float(probs[i])
                                 for i in range(len(class_names))},
            'confidence':       float(probs[pred_idx]),
            'inference_ms':     float(np.mean(timings)),
            'inference_std_ms': float(np.std(timings)),
            'preprocess_ms':    preprocess_ms,
            'total_ms':         float(np.mean(timings)) + preprocess_ms,
            'features':         feats.cpu().numpy()[0],
            'viz':              viz,
            'training_acc':     bundle['training_info']['mean_accuracy'],
            'training_std':     bundle['training_info']['std_accuracy'],
        })

        del model
        torch.cuda.empty_cache() if device.type == 'cuda' else None

    return results


# ==========================================
# 6. FIGURE 1: PREPROCESSING PIPELINE VIZ
#    Shows raw → wavelet → EM mask →
#    EM cleaned → optical flow → final
# ==========================================
def plot_preprocessing_pipeline(results, video_name, save_dir,
                                frame_idx=4):
    """
    Create preprocessing pipeline figure for EVERY scenario that has viz,
    plus the original S5-only figure.
    """
    for r in results:
        if r['viz'] is None:
            continue

        sid = r['scenario_id']
        viz = r['viz']
        fi = min(frame_idx, len(viz['raw']) - 1)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        stages = [
            ('raw',              'Step 1: Raw Input Frame',        True),
            ('wavelet_denoised', 'Step 2: Wavelet Denoised',       False),
            ('em_mask',          'Step 3: EM Segmentation Mask',   False),
            ('em_cleaned',       'Step 4: Background Removed',     True),
            ('flow_mag',         'Step 5: Optical Flow Magnitude', True),
            ('final',            'Step 6: Final Processed Frame',  True),
        ]

        cfg = SCENARIO_CONFIG[sid]
        # Mark which stages are active
        active = {
            'raw': True,
            'wavelet_denoised': cfg['use_wavelet'],
            'em_mask': cfg['use_em'],
            'em_cleaned': cfg['use_em'],
            'flow_mag': cfg['use_flow'],
            'final': True,
        }

        for idx, (key, title, is_color) in enumerate(stages):
            ax = axes[idx // 3][idx % 3]
            img = viz[key][fi]

            if is_color and img.ndim == 3:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap='gray')

            # Grey out inactive stages
            if not active[key]:
                title += ' [SKIPPED]'
                ax.set_facecolor('#f0f0f0')
                # Add a semi-transparent overlay
                ax.text(0.5, 0.5, 'NOT USED\nIN THIS\nSCENARIO',
                        transform=ax.transAxes,
                        ha='center', va='center',
                        fontsize=14, fontweight='bold',
                        color='red', alpha=0.6,
                        bbox=dict(boxstyle='round,pad=0.5',
                                  facecolor='white', alpha=0.7))

            ax.set_title(title, fontsize=11, fontweight='bold',
                         color='green' if active[key] else 'gray')
            ax.axis('off')

        plt.suptitle(
            f'S{sid}: {r["scenario_name"]} | {r["preprocessing"]}\n'
            f'Video: {video_name} | Frame #{fi} | '
            f'Prediction: {r["predicted_class"]} '
            f'({r["confidence"]*100:.1f}%)',
            fontsize=13, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(save_dir,
                            f'{video_name}_pipeline_S{sid}.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {path}")
# ==========================================
# 7. FIGURE 2: CONFIDENCE COMPARISON BAR CHART
# ==========================================
def plot_confidence_comparison(results, video_name, save_dir,
                               ground_truth=None):
    fig, ax = plt.subplots(figsize=(16, 7))

    scenarios   = [f"S{r['scenario_id']}" for r in results]
    confidences = [r['confidence'] * 100 for r in results]
    predictions = [r['predicted_class'] for r in results]
    colors      = []

    for r in results:
        if ground_truth is not None:
            colors.append('#2ecc71' if r['predicted_class'] == ground_truth
                          else '#e74c3c')
        else:
            colors.append('#3498db')

    bars = ax.bar(range(len(results)), confidences,
                  color=colors, edgecolor='black', alpha=0.85)

    for i, (bar, pred, conf) in enumerate(
            zip(bars, predictions, confidences)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{pred}\n{conf:.1f}%',
                ha='center', fontsize=8, fontweight='bold')

    ax.set_xticks(range(len(results)))
    x_labels = [f"S{r['scenario_id']}\n{r['scenario_name']}"
                for r in results]
    ax.set_xticklabels(x_labels, fontsize=7, rotation=0)
    ax.set_ylabel('Confidence (%)', fontsize=12)
    ax.set_ylim(0, 110)

    title = f'Prediction Confidence Across All Scenarios\nVideo: {video_name}'
    if ground_truth:
        title += f' | Ground Truth: {ground_truth}'
    ax.set_title(title, fontsize=14, fontweight='bold')

    if ground_truth:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2ecc71', edgecolor='black', label='Correct'),
            Patch(facecolor='#e74c3c', edgecolor='black', label='Incorrect'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, f'{video_name}_confidence_comparison.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ==========================================
# 8. FIGURE 3: PROBABILITY DISTRIBUTION HEATMAP
# ==========================================
def plot_probability_heatmap(results, video_name, save_dir):
    class_names = results[0]['class_names']
    n_scenarios = len(results)
    n_classes   = len(class_names)

    prob_matrix = np.zeros((n_scenarios, n_classes))
    y_labels    = []
    for i, r in enumerate(results):
        for j, cn in enumerate(class_names):
            prob_matrix[i, j] = r['probabilities'].get(cn, 0) * 100
        y_labels.append(f"S{r['scenario_id']}: {r['scenario_name']}")

    fig, ax = plt.subplots(figsize=(10, max(6, n_scenarios * 0.6)))
    sns.heatmap(prob_matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=y_labels,
                cbar_kws={'label': 'Probability (%)'}, ax=ax,
                vmin=0, vmax=100, linewidths=0.5)
    ax.set_title(f'Class Probability Distribution Across Scenarios\n'
                 f'Video: {video_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Class', fontsize=11)
    ax.set_ylabel('Scenario', fontsize=11)
    plt.tight_layout()
    path = os.path.join(save_dir, f'{video_name}_probability_heatmap.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ==========================================
# 9. FIGURE 4: INFERENCE TIME BREAKDOWN
# ==========================================
def plot_inference_time_breakdown(results, video_name, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    scenarios  = [f"S{r['scenario_id']}" for r in results]
    model_ms   = [r['inference_ms'] for r in results]
    preproc_ms = [r['preprocess_ms'] for r in results]
    total_ms   = [r['total_ms'] for r in results]

    # Left: stacked bar
    x = np.arange(len(results))
    w = 0.5
    axes[0].bar(x, preproc_ms, w, label='Preprocessing', color='#f39c12',
                edgecolor='black')
    axes[0].bar(x, model_ms, w, bottom=preproc_ms, label='Model Inference',
                color='#3498db', edgecolor='black')
    for i in range(len(results)):
        axes[0].text(i, total_ms[i] + 2,
                     f'{total_ms[i]:.1f}ms', ha='center', fontsize=8,
                     fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scenarios, fontsize=9)
    axes[0].set_ylabel('Time (ms)')
    axes[0].set_title('Inference Time Breakdown', fontsize=13,
                      fontweight='bold')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Right: model-only comparison with error bars
    model_stds = [r['inference_std_ms'] for r in results]
    bars = axes[1].bar(x, model_ms, w, yerr=model_stds,
                       color='#2ecc71', edgecolor='black', capsize=4)
    for i, (b, m) in enumerate(zip(bars, model_ms)):
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                     f'{m:.2f}ms', ha='center', fontsize=8, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(scenarios, fontsize=9)
    axes[1].set_ylabel('Model Inference Time (ms)')
    axes[1].set_title('Model Inference Time (±1σ)', fontsize=13,
                      fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    plt.suptitle(f'Timing Analysis — Video: {video_name}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, f'{video_name}_inference_timing.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ==========================================
# 10. FIGURE 5: ANNOTATED KEY FRAMES
# ==========================================
def plot_annotated_keyframes(results, video_path, video_name,
                             save_dir, num_frames=8):
    """
    Show key frames with prediction overlaid — ONE figure PER SCENARIO.
    Also generates a combined comparison grid.
    """
    # ── Per-scenario keyframes ──
    for r in results:
        if r['viz'] is None:
            continue

        sid = r['scenario_id']
        viz_frames = r['viz']['final']
        n = len(viz_frames)
        if n == 0:
            continue

        indices = np.linspace(0, n - 1, min(num_frames, n), dtype=int)

        n_cols = 4
        n_rows = int(np.ceil(len(indices) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(4 * n_cols, 4 * n_rows))
        if n_rows == 1 and n_cols > 1:
            axes = axes.reshape(1, -1)
        elif n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])

        pred = r['predicted_class']
        conf = r['confidence'] * 100
        color = '#2ecc71' if 'normal' in pred.lower() or \
            'non' in pred.lower() else '#e74c3c'

        for i, fi in enumerate(indices):
            row, col = i // n_cols, i % n_cols
            axes[row][col].imshow(viz_frames[fi])
            axes[row][col].set_title(f'Frame {fi}', fontsize=10)
            axes[row][col].axis('off')
            axes[row][col].text(
                0.5, 0.02, f'{pred} ({conf:.1f}%)',
                transform=axes[row][col].transAxes,
                ha='center', va='bottom', fontsize=9,
                fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor=color, alpha=0.8))

        for i in range(len(indices), n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            axes[row][col].axis('off')

        plt.suptitle(
            f'S{sid}: {r["scenario_name"]}\n'
            f'Video: {video_name} | Prediction: {pred} ({conf:.1f}%)',
            fontsize=13, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(save_dir,
                            f'{video_name}_keyframes_S{sid}.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {path}")

    # ── Combined comparison: 1 row per scenario, showing 4 key frames ──
    valid_results = [r for r in results if r['viz'] is not None
                     and len(r['viz']['final']) > 0]
    if len(valid_results) == 0:
        return

    compare_frames = 4
    n_scenarios = len(valid_results)

    fig, axes = plt.subplots(n_scenarios, compare_frames,
                             figsize=(4 * compare_frames,
                                      3 * n_scenarios))
    if n_scenarios == 1:
        axes = axes.reshape(1, -1)

    for si, r in enumerate(valid_results):
        viz_frames = r['viz']['final']
        n = len(viz_frames)
        indices = np.linspace(0, n - 1, min(compare_frames, n), dtype=int)

        pred = r['predicted_class']
        conf = r['confidence'] * 100
        color = '#2ecc71' if 'normal' in pred.lower() or \
            'non' in pred.lower() else '#e74c3c'

        for fi_idx, fi in enumerate(indices):
            if fi_idx >= compare_frames:
                break
            axes[si][fi_idx].imshow(viz_frames[fi])
            axes[si][fi_idx].axis('off')
            if fi_idx == 0:
                axes[si][fi_idx].set_ylabel(
                    f'S{r["scenario_id"]}',
                    fontsize=10, fontweight='bold',
                    rotation=0, labelpad=40, va='center')
            if si == 0:
                axes[si][fi_idx].set_title(
                    f'Frame {fi}', fontsize=9)

        # Prediction label on the last frame
        last_col = min(len(indices), compare_frames) - 1
        axes[si][last_col].text(
            1.05, 0.5,
            f'{pred}\n{conf:.1f}%',
            transform=axes[si][last_col].transAxes,
            ha='left', va='center', fontsize=8,
            fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.3',
                      facecolor=color, alpha=0.85))

        # Fill unused columns
        for fi_idx in range(len(indices), compare_frames):
            axes[si][fi_idx].axis('off')

    plt.suptitle(
        f'Key Frame Comparison Across All Scenarios\n'
        f'Video: {video_name}',
        fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir,
                        f'{video_name}_keyframes_ALL_scenarios.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")

# ==========================================
# 11. FIGURE 6: SCENARIO COMPARISON SUMMARY
#     (Training Accuracy vs Test Prediction)
# ==========================================
def plot_training_vs_test_summary(results, video_name, save_dir,
                                  ground_truth=None):
    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(results))
    w = 0.35

    train_accs = [r['training_acc'] for r in results]
    test_confs = [r['confidence'] * 100 for r in results]

    bars1 = ax.bar(x - w/2, train_accs, w, label='Training Accuracy (5-Fold)',
                   color='#3498db', edgecolor='black', alpha=0.8)
    bars2 = ax.bar(x + w/2, test_confs, w, label='Test Confidence',
                   color='#e67e22', edgecolor='black', alpha=0.8)

    # Mark correct/incorrect if ground truth is known
    if ground_truth:
        for i, r in enumerate(results):
            marker = '✓' if r['predicted_class'] == ground_truth else '✗'
            color = '#2ecc71' if r['predicted_class'] == ground_truth \
                else '#e74c3c'
            ax.text(x[i] + w/2, test_confs[i] + 1.5, marker,
                    ha='center', fontsize=14, fontweight='bold', color=color)

    ax.set_xticks(x)
    ax.set_xticklabels([f"S{r['scenario_id']}\n{r['scenario_name']}"
                        for r in results], fontsize=7)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_ylim(0, 110)

    title = f'Training Accuracy vs. Test Confidence\nVideo: {video_name}'
    if ground_truth:
        title += f' | GT: {ground_truth}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, f'{video_name}_train_vs_test.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ==========================================
# 12. TABLE: COMPREHENSIVE RESULTS TABLE
# ==========================================
def generate_results_table(results, video_name, save_dir,
                           ground_truth=None):
    """Generate text + LaTeX comparison table for ONE video."""
    lines = []
    lines.append(f"{'='*120}")
    lines.append(f"INFERENCE RESULTS — Video: {video_name}")
    if ground_truth:
        lines.append(f"Ground Truth: {ground_truth}")
    lines.append(f"{'='*120}")

    header = (f"{'S#':<4} {'Model Architecture':<35} "
              f"{'Preprocessing':<35} "
              f"{'Prediction':<15} {'Conf%':<8} "
              f"{'Model(ms)':<10} {'Preproc(ms)':<12} "
              f"{'Total(ms)':<10} {'TrainAcc':<10} "
              f"{'Correct':<8}")
    lines.append(header)
    lines.append('-' * 120)

    for r in results:
        correct = ''
        if ground_truth:
            correct = '✓' if r['predicted_class'] == ground_truth else '✗'

        line = (f"S{r['scenario_id']:<3} "
                f"{r['scenario_name']:<35} "
                f"{r['preprocessing']:<35} "
                f"{r['predicted_class']:<15} "
                f"{r['confidence']*100:<8.1f} "
                f"{r['inference_ms']:<10.2f} "
                f"{r['preprocess_ms']:<12.1f} "
                f"{r['total_ms']:<10.1f} "
                f"{r['training_acc']:<10.2f} "
                f"{correct:<8}")
        lines.append(line)

    lines.append(f"{'='*120}")
    table_str = '\n'.join(lines)
    print(table_str)

    # Save text
    path_txt = os.path.join(save_dir, f'{video_name}_results_table.txt')
    with open(path_txt, 'w', encoding='utf-8') as f:
        f.write(table_str)

    # Save LaTeX
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Inference results for video: " + video_name + r"}",
        r"\label{tab:inference_" + video_name + r"}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{cl l l r r r r" +
        (r" c" if ground_truth else r"") + r"}",
        r"\hline",
        r"\textbf{S\#} & \textbf{Architecture} & "
        r"\textbf{Input} & \textbf{Prediction} & "
        r"\textbf{Conf.} & \textbf{Model} & "
        r"\textbf{Preproc.} & \textbf{Total}" +
        (r" & \textbf{Correct}" if ground_truth else r"") + r" \\",
        r" & & & & \textbf{(\%)} & \textbf{(ms)} & "
        r"\textbf{(ms)} & \textbf{(ms)}" +
        (r" & " if ground_truth else r"") + r" \\",
        r"\hline",
    ]
    for r in results:
        correct_tex = ''
        if ground_truth:
            correct_tex = (r" & \checkmark"
                          if r['predicted_class'] == ground_truth
                          else r" & $\times$")
        name_esc = r['scenario_name'].replace('(', r'\textrm{(}').replace(
            ')', r'\textrm{)}').replace('+', r'\textrm{+}')
        pre_esc = r['preprocessing'].replace('+', r'\textrm{+}')
        latex_lines.append(
            f"  {r['scenario_id']} & {name_esc} & {pre_esc} & "
            f"{r['predicted_class']} & "
            f"{r['confidence']*100:.1f} & "
            f"{r['inference_ms']:.2f} & "
            f"{r['preprocess_ms']:.1f} & "
            f"{r['total_ms']:.1f}"
            f"{correct_tex} \\\\")
    latex_lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]

    path_tex = os.path.join(save_dir, f'{video_name}_results_table.tex')
    with open(path_tex, 'w') as f:
        f.write('\n'.join(latex_lines))

    print(f"  Saved: {path_txt}")
    print(f"  Saved: {path_tex}")


# ==========================================
# 13. ANNOTATED OUTPUT VIDEO
# ==========================================
def create_annotated_video(video_path, results, save_dir, video_name):
    """
    Create annotated output videos — ONE per scenario + one combined
    side-by-side comparison video (proposed vs baseline).
    """
    cap_test = cv2.VideoCapture(video_path)
    if not cap_test.isOpened():
        return
    fps = cap_test.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap_test.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_test.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_test.release()

    # ── One annotated video per scenario ──
    for r in results:
        sid  = r['scenario_id']
        pred = r['predicted_class']
        conf = r['confidence'] * 100

        is_suspicious = ('suspicious' in pred.lower() and
                         'non' not in pred.lower())
        box_color = (0, 0, 255) if is_suspicious else (0, 255, 0)
        label = f"S{sid}: {pred} ({conf:.1f}%)"
        sub_label = f"{r['scenario_name']} | {r['preprocessing']}"

        out_path = os.path.join(
            save_dir, f'{video_name}_annotated_S{sid}.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        cap = cv2.VideoCapture(video_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Top banner — prediction
            cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
            cv2.putText(frame, label, (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
            # Sub-label — scenario info
            cv2.putText(frame, sub_label, (10, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (200, 200, 200), 1)
            # Border
            cv2.rectangle(frame, (3, 3), (w - 3, h - 3), box_color, 3)

            out.write(frame)

        cap.release()
        out.release()
        print(f"  Saved annotated video: {out_path}")

    # ── Combined side-by-side: S1 (baseline) vs S5 (proposed) ──
    s1 = None
    s5 = None
    for r in results:
        if r['scenario_id'] == 1:
            s1 = r
        if r['scenario_id'] == 5:
            s5 = r
    # Fallback: first and last scenario
    if s1 is None and len(results) > 0:
        s1 = results[0]
    if s5 is None and len(results) > 1:
        s5 = results[-1]
    elif s5 is None:
        s5 = s1

    if s1 is not None and s5 is not None and s1 != s5:
        panel_w = w // 2
        panel_h = h
        combined_w = panel_w * 2
        combined_h = panel_h + 60  # extra for top banner

        out_path = os.path.join(
            save_dir, f'{video_name}_comparison_S{s1["scenario_id"]}'
                      f'_vs_S{s5["scenario_id"]}.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps,
                              (combined_w, combined_h))

        def get_color(r_dict):
            is_susp = ('suspicious' in r_dict['predicted_class'].lower()
                       and 'non' not in r_dict['predicted_class'].lower())
            return (0, 0, 255) if is_susp else (0, 255, 0)

        cap = cv2.VideoCapture(video_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            canvas = np.zeros((combined_h, combined_w, 3), dtype=np.uint8)

            # Top banner
            cv2.rectangle(canvas, (0, 0), (combined_w, 60), (30, 30, 30), -1)

            # Left panel info
            left_label = (f"S{s1['scenario_id']}: "
                          f"{s1['predicted_class']} "
                          f"({s1['confidence']*100:.1f}%)")
            left_color = get_color(s1)
            cv2.putText(canvas, left_label, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, left_color, 2)
            cv2.putText(canvas, s1['scenario_name'], (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (180, 180, 180), 1)

            # Right panel info
            right_label = (f"S{s5['scenario_id']}: "
                           f"{s5['predicted_class']} "
                           f"({s5['confidence']*100:.1f}%)")
            right_color = get_color(s5)
            cv2.putText(canvas, right_label, (panel_w + 10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, right_color, 2)
            cv2.putText(canvas, s5['scenario_name'], (panel_w + 10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (180, 180, 180), 1)

            # Place frames
            left_frame = cv2.resize(frame, (panel_w, panel_h))
            right_frame = cv2.resize(frame, (panel_w, panel_h))

            cv2.rectangle(left_frame, (2, 2),
                          (panel_w - 2, panel_h - 2), left_color, 2)
            cv2.rectangle(right_frame, (2, 2),
                          (panel_w - 2, panel_h - 2), right_color, 2)

            canvas[60:60 + panel_h, :panel_w] = left_frame
            canvas[60:60 + panel_h, panel_w:] = right_frame

            # Divider line
            cv2.line(canvas, (panel_w, 0), (panel_w, combined_h),
                     (255, 255, 255), 2)

            out.write(canvas)

        cap.release()
        out.release()
        print(f"  Saved comparison video: {out_path}")


# ==========================================
# 14. BATCH INFERENCE ON MULTIPLE VIDEOS
# ==========================================
def batch_inference(video_list, trained_data_path, save_dir,
                    device, ground_truths=None, scenarios=None):
    """
    Run all scenarios on multiple videos.
    Generates per-video and aggregate results.
    
    Args:
        video_list    : list of video file paths
        ground_truths : list of ground truth labels (same order), or None
        scenarios     : list of scenario IDs to test
    """
    os.makedirs(save_dir, exist_ok=True)
    all_video_results = []

    for vi, vp in enumerate(video_list):
        vname = os.path.splitext(os.path.basename(vp))[0]
        gt = ground_truths[vi] if ground_truths else None

        print(f"\n{'━'*70}")
        print(f"VIDEO {vi+1}/{len(video_list)}: {vname}")
        if gt:
            print(f"Ground Truth: {gt}")
        print(f"{'━'*70}")

        vid_dir = os.path.join(save_dir, vname)
        os.makedirs(vid_dir, exist_ok=True)

        results = infer_all_scenarios(
            vp, trained_data_path, device, scenarios=scenarios)

        # Generate all outputs for this video
        generate_results_table(results, vname, vid_dir, ground_truth=gt)
        plot_confidence_comparison(results, vname, vid_dir, ground_truth=gt)
        plot_probability_heatmap(results, vname, vid_dir)
        plot_inference_time_breakdown(results, vname, vid_dir)
        plot_preprocessing_pipeline(results, vname, vid_dir)
        plot_annotated_keyframes(results, vp, vname, vid_dir)
        plot_training_vs_test_summary(results, vname, vid_dir,
                                      ground_truth=gt)
        create_annotated_video(vp, results, vid_dir, vname)

        # Save JSON
        json_results = []
        for r in results:
            jr = {k: v for k, v in r.items()
                  if k not in ('features', 'viz')}
            json_results.append(jr)
        with open(os.path.join(vid_dir, f'{vname}_results.json'), 'w') as f:
            json.dump(json_results, f, indent=2, default=str)

        all_video_results.append({
            'video_name':  vname,
            'video_path':  vp,
            'ground_truth': gt,
            'results':     results,
        })

    # ======================================
    # AGGREGATE ANALYSIS ACROSS ALL VIDEOS
    # ======================================
    if len(all_video_results) > 1:
        generate_aggregate_analysis(
            all_video_results, save_dir, ground_truths is not None)

    return all_video_results


# ==========================================
# 15. AGGREGATE ANALYSIS (MULTIPLE VIDEOS)
# ==========================================
def generate_aggregate_analysis(all_video_results, save_dir,
                                has_ground_truth):
    """
    Cross-video aggregate: per-scenario accuracy, confusion, timing.
    """
    agg_dir = os.path.join(save_dir, '_aggregate')
    os.makedirs(agg_dir, exist_ok=True)

    # Collect scenario IDs from first video
    scenario_ids = [r['scenario_id']
                    for r in all_video_results[0]['results']]

    # ---- Per-scenario accuracy (if GT available) ----
    if has_ground_truth:
        scenario_correct = defaultdict(int)
        scenario_total   = defaultdict(int)
        scenario_preds   = defaultdict(list)
        scenario_gts     = defaultdict(list)

        for vr in all_video_results:
            gt = vr['ground_truth']
            for r in vr['results']:
                sid = r['scenario_id']
                scenario_total[sid] += 1
                if r['predicted_class'] == gt:
                    scenario_correct[sid] += 1
                scenario_preds[sid].append(r['predicted_class'])
                scenario_gts[sid].append(gt)

        # Accuracy bar chart
        fig, ax = plt.subplots(figsize=(16, 7))
        sids = sorted(scenario_total.keys())
        accs = [scenario_correct[s] / scenario_total[s] * 100
                for s in sids]
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sids)))
        bars = ax.bar(range(len(sids)), accs, color=colors,
                      edgecolor='black', alpha=0.85)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', fontsize=10,
                    fontweight='bold')
        ax.set_xticks(range(len(sids)))
        ax.set_xticklabels(
            [f"S{s}\n{SCENARIO_CONFIG[s]['name']}" for s in sids],
            fontsize=7)
        ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'Test Set Accuracy Across Scenarios '
                     f'({len(all_video_results)} videos)',
                     fontsize=14, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        path = os.path.join(agg_dir, 'aggregate_accuracy.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {path}")

        # Per-scenario confusion matrices
        class_names = all_video_results[0]['results'][0]['class_names']
        for sid in sids:
            from sklearn.metrics import confusion_matrix as cm_func
            gts   = scenario_gts[sid]
            preds = scenario_preds[sid]
            # Map to known class names
            all_labels = sorted(set(gts + preds))
            cmat = cm_func(gts, preds, labels=all_labels)

            fig2, ax2 = plt.subplots(figsize=(8, 6))
            sns.heatmap(cmat, annot=True, fmt='d', cmap='Blues',
                        xticklabels=all_labels, yticklabels=all_labels,
                        ax=ax2)
            ax2.set_title(
                f'S{sid} Test Confusion Matrix '
                f'({len(all_video_results)} videos)',
                fontsize=12, fontweight='bold')
            ax2.set_xlabel('Predicted')
            ax2.set_ylabel('True')
            plt.tight_layout()
            path2 = os.path.join(agg_dir, f'confusion_matrix_S{sid}.png')
            fig2.savefig(path2, dpi=300, bbox_inches='tight')
            plt.close(fig2)

        # Text summary table
        lines = [f"{'S#':<5} {'Model':<35} {'Correct':<10} "
                 f"{'Total':<8} {'Accuracy':<10}"]
        lines.append('-' * 68)
        for s in sids:
            acc = scenario_correct[s] / scenario_total[s] * 100
            lines.append(
                f"S{s:<4} {SCENARIO_CONFIG[s]['name']:<35} "
                f"{scenario_correct[s]:<10} {scenario_total[s]:<8} "
                f"{acc:<10.2f}%")
        summary = '\n'.join(lines)
        print(f"\n{summary}")
        with open(os.path.join(agg_dir, 'aggregate_accuracy.txt'), 'w') as f:
            f.write(summary)

    # ---- Aggregate timing ----
    scenario_times = defaultdict(list)
    for vr in all_video_results:
        for r in vr['results']:
            scenario_times[r['scenario_id']].append(r['total_ms'])

    fig3, ax3 = plt.subplots(figsize=(14, 6))
    sids = sorted(scenario_times.keys())
    means = [np.mean(scenario_times[s]) for s in sids]
    stds  = [np.std(scenario_times[s]) for s in sids]
    ax3.bar(range(len(sids)), means, yerr=stds,
            color='#e67e22', edgecolor='black', capsize=4, alpha=0.85)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax3.text(i, m + s + 2, f'{m:.1f}ms', ha='center',
                 fontsize=9, fontweight='bold')
    ax3.set_xticks(range(len(sids)))
    ax3.set_xticklabels([f"S{s}" for s in sids])
    ax3.set_ylabel('Total Time (ms)')
    ax3.set_title(f'Average Total Inference Time '
                  f'({len(all_video_results)} videos)',
                  fontsize=13, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path3 = os.path.join(agg_dir, 'aggregate_timing.png')
    fig3.savefig(path3, dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print(f"  Saved: {path3}")

    # ---- Agreement matrix: how often do scenarios agree? ----
    n_s = len(sids)
    agree_matrix = np.zeros((n_s, n_s))
    for vr in all_video_results:
        preds_by_sid = {}
        for r in vr['results']:
            preds_by_sid[r['scenario_id']] = r['predicted_class']
        for i, s1 in enumerate(sids):
            for j, s2 in enumerate(sids):
                if (s1 in preds_by_sid and s2 in preds_by_sid and
                        preds_by_sid[s1] == preds_by_sid[s2]):
                    agree_matrix[i, j] += 1

    agree_pct = agree_matrix / len(all_video_results) * 100

    fig4, ax4 = plt.subplots(figsize=(10, 8))
    sns.heatmap(agree_pct, annot=True, fmt='.0f', cmap='YlGn',
                xticklabels=[f'S{s}' for s in sids],
                yticklabels=[f'S{s}' for s in sids],
                vmin=0, vmax=100, ax=ax4)
    ax4.set_title('Scenario Agreement Matrix (%)', fontsize=13,
                  fontweight='bold')
    plt.tight_layout()
    path4 = os.path.join(agg_dir, 'scenario_agreement_matrix.png')
    fig4.savefig(path4, dpi=300, bbox_inches='tight')
    plt.close(fig4)
    print(f"  Saved: {path4}")


# ==========================================
# 16. DISCOVER TEST VIDEOS AUTOMATICALLY
# ==========================================
def discover_test_videos(test_dir, valid_ext=('.mp4', '.avi', '.mkv',
                                              '.mov', '.mpg')):
    """
    Discover videos from a test directory.
    Expects: test_dir/class_name/video.mp4
    
    Returns:
        video_paths   : list of paths
        ground_truths : list of class name strings
    """
    video_paths   = []
    ground_truths = []

    if not os.path.isdir(test_dir):
        print(f"Test directory not found: {test_dir}")
        return [], []

    # Check if test_dir has class subdirectories
    subdirs = [d for d in os.listdir(test_dir)
               if os.path.isdir(os.path.join(test_dir, d))]

    if len(subdirs) > 0:
        # Structured: test_dir/class_name/videos
        for class_name in sorted(subdirs):
            class_dir = os.path.join(test_dir, class_name)
            for root, dirs, files in os.walk(class_dir):
                for f in sorted(files):
                    if f.lower().endswith(valid_ext):
                        video_paths.append(os.path.join(root, f))
                        ground_truths.append(class_name)
    else:
        # Flat: just videos in test_dir (no ground truth)
        for f in sorted(os.listdir(test_dir)):
            if f.lower().endswith(valid_ext):
                video_paths.append(os.path.join(test_dir, f))
                ground_truths = None

    return video_paths, ground_truths


# ==========================================
# 17. MAIN INFERENCE ENTRY POINT
# ==========================================

def main():
    # ══════════════════════════════════════
    #           CONFIGURATION
    # ══════════════════════════════════════

    trained_data_path = r'C:\Image_subtraction_dataset\susp_nonsusp_trained'

    # ┌─────────────────────────────────────────────┐
    # │  CHOOSE YOUR MODE:                          │
    # │    'single' → One video (Option A)          │
    # │    'batch'  → Test folder (Option B)        │
    # │    'manual' → Manual list (Option C)        │
    # └─────────────────────────────────────────────┘
    MODE = 'batch'       # ◄◄◄ CHANGE THIS TO SWITCH MODES

    # ── Option A: Single video ──
    single_video = r'C:\Image_subtraction_dataset\susp_nonsusp\Suspicious\activity1\video1.mp4'
    single_gt    = 'Suspicious'   # or None if unknown

    # ── Option B: Test folder ──
    # Expects: test_dir/Normal/video.mp4, test_dir/Suspicious/video.mp4
    test_dir = r'C:\Image_subtraction_dataset\test'

    # ── Option C: Manual list ──
    manual_videos = [
        # (r'C:\path\to\video1.mp4', 'Suspicious'),
        # (r'C:\path\to\video2.mp4', 'Normal'),
    ]

    # Which scenarios to test (None = all found)
    SCENARIOS = None  # or [1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Max test videos for batch mode (None = all)
    MAX_TEST_VIDEOS = None  # or e.g. 20

    # Output directory
    inference_output = os.path.join(trained_data_path, 'inference_results')

    # ══════════════════════════════════════

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(inference_output, exist_ok=True)

    # ══════════════════════════════════════
    # MODE A: SINGLE VIDEO
    # ══════════════════════════════════════
    if MODE == 'single':
        if not os.path.isfile(single_video):
            print(f"ERROR: Video not found: {single_video}")
            return

        print(f"\n{'='*70}")
        print(f"MODE A: Single Video Inference")
        print(f"Video: {single_video}")
        if single_gt:
            print(f"Ground Truth: {single_gt}")
        print(f"{'='*70}")

        vname = os.path.splitext(os.path.basename(single_video))[0]
        vid_dir = os.path.join(inference_output, vname)
        os.makedirs(vid_dir, exist_ok=True)

        results = infer_all_scenarios(
            single_video, trained_data_path, device,
            scenarios=SCENARIOS)

        generate_results_table(results, vname, vid_dir,
                               ground_truth=single_gt)
        plot_confidence_comparison(results, vname, vid_dir,
                                   ground_truth=single_gt)
        plot_probability_heatmap(results, vname, vid_dir)
        plot_inference_time_breakdown(results, vname, vid_dir)
        plot_preprocessing_pipeline(results, vname, vid_dir)
        plot_annotated_keyframes(results, single_video, vname, vid_dir)
        plot_training_vs_test_summary(results, vname, vid_dir,
                                      ground_truth=single_gt)
        create_annotated_video(single_video, results, vid_dir, vname)

        json_results = []
        for r in results:
            jr = {k: v for k, v in r.items()
                  if k not in ('features', 'viz')}
            json_results.append(jr)
        with open(os.path.join(vid_dir, f'{vname}_results.json'), 'w') as f:
            json.dump(json_results, f, indent=2, default=str)

        print(f"\n✅ Single video outputs saved to: {vid_dir}")

    # ══════════════════════════════════════
    # MODE B: BATCH FROM TEST FOLDER
    # ══════════════════════════════════════
    elif MODE == 'batch':
        if not os.path.isdir(test_dir):
            print(f"ERROR: Test directory not found: {test_dir}")
            return

        video_paths, ground_truths = discover_test_videos(test_dir)

        if len(video_paths) == 0:
            print(f"ERROR: No videos found in: {test_dir}")
            return

        print(f"\n{'='*70}")
        print(f"MODE B: Batch Inference from Test Directory")
        print(f"Directory: {test_dir}")
        print(f"Found {len(video_paths)} videos")
        if ground_truths:
            unique_classes = sorted(set(ground_truths))
            print(f"Classes: {unique_classes}")
            for c in unique_classes:
                count = ground_truths.count(c)
                print(f"  '{c}': {count} videos")
        print(f"{'='*70}")

        if MAX_TEST_VIDEOS and len(video_paths) > MAX_TEST_VIDEOS:
            print(f"Limiting to first {MAX_TEST_VIDEOS} videos")
            video_paths = video_paths[:MAX_TEST_VIDEOS]
            if ground_truths:
                ground_truths = ground_truths[:MAX_TEST_VIDEOS]

        batch_inference(
            video_paths, trained_data_path, inference_output,
            device, ground_truths=ground_truths, scenarios=SCENARIOS)

    # ══════════════════════════════════════
    # MODE C: MANUAL VIDEO LIST
    # ══════════════════════════════════════
    elif MODE == 'manual':
        if len(manual_videos) == 0:
            print("ERROR: manual_videos list is empty!")
            return

        video_paths   = [v[0] for v in manual_videos]
        ground_truths = [v[1] for v in manual_videos]

        # Validate all paths exist
        missing = [vp for vp in video_paths if not os.path.isfile(vp)]
        if missing:
            print(f"ERROR: {len(missing)} videos not found:")
            for m in missing[:5]:
                print(f"  {m}")
            return

        print(f"\n{'='*70}")
        print(f"MODE C: Manual Video List")
        print(f"Videos: {len(video_paths)}")
        print(f"{'='*70}")

        # Replace None ground truths with None list
        if all(gt is None for gt in ground_truths):
            ground_truths = None

        batch_inference(
            video_paths, trained_data_path, inference_output,
            device, ground_truths=ground_truths, scenarios=SCENARIOS)

    else:
        print(f"ERROR: Unknown MODE '{MODE}'. Use 'single', 'batch', or 'manual'.")
        return

    print(f"\n{'='*70}")
    print(f"✅ INFERENCE COMPLETED!")
    print(f"   Results saved to: {inference_output}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()