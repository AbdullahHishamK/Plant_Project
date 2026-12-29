"""ملف مشترك بين النوتبوك و Streamlit: الموديلات + الـ preprocessing + Grad-CAM."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MODEL_LABELS = {'custom': 'Custom CNN', 'resnet50': 'ResNet-50'}

# Eval + Inference: Resize(256) ثم CenterCrop(224) عشان نحافظ على نسبة أبعاد الورقة
EVAL_CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(IMG_SIZE)])
EVAL_TF = transforms.Compose([EVAL_CROP, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def parse_class(name):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight', False)."""
    clean = lambda s: s.replace('_', ' ').strip()
    plant, _, cond = name.partition('___')
    if not cond:
        return clean(name), clean(name), False
    return clean(plant), clean(cond), 'healthy' in cond.lower()


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    """Baseline من الصفر: 5 blocks (Conv-BN-ReLU-MaxPool) 3->32->64->128->256->256 ثم GAP وClassifier."""
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        ch = [3, 32, 64, 128, 256, 256]
        self.features = nn.Sequential(*[_block(a, b) for a, b in zip(ch, ch[1:])])
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, num_classes, dropout=0.3, pretrained=True):
    if arch == 'custom':
        return CustomCNN(num_classes, dropout)
    if arch == 'resnet50':
        m = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
        # Head بسيط: Dropout -> Linear. ميزته إن الـ ImageNet features قوية أصلاً، فطبقة واحدة (~78K باراميتر)
        # بتقلل الـ Overfitting على ~1.9K صورة تدريب، عكس الـ MLP القديم (~2.6M باراميتر) اللي حفظ الداتا.
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(2048, num_classes))
        return m
    raise ValueError(f'unknown arch: {arch}')


def split_params(m):
    """(head, backbone): الـ head = آخر Linear (fc في ResNet / classifier في Custom)."""
    head = [p for k, p in m.named_parameters() if k.startswith(('fc.', 'classifier.'))]
    ids = {id(p) for p in head}
    return head, [p for p in m.parameters() if id(p) not in ids]


def cam_layer(m, arch):
    """آخر block فيه feature maps بنعمل عليه Grad-CAM."""
    return m.layer4 if arch == 'resnet50' else m.features


def gradcam(m, x, layer):
    """يرجّع (heatmap بين 0 و1 بحجم الصورة، رقم الكلاس المتوقع) لصورة واحدة x شكلها [1,3,H,W]."""
    acts, grads = [], []

    def fwd(_, i, o):
        acts.append(o)
        o.register_hook(lambda g: grads.append(g))
        return o.clone()          # clone عشان أي inplace ReLU بعد الطبقة ميبوّظش الـ hook

    h = layer.register_forward_hook(fwd)
    try:
        m.eval()
        out = m(x.clone().requires_grad_(True))
        c = out.argmax(1).item()
        m.zero_grad()
        out[0, c].backward()
    finally:
        h.remove()                # الـ hook ميفضلش لازق في الموديل لو حصل خطأ
    cam = F.relu((grads[0].mean((2, 3), keepdim=True) * acts[0]).sum(1))[0].detach()
    cam = F.interpolate((cam / (cam.max() + 1e-8))[None, None], size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
    return cam.cpu().numpy(), c
