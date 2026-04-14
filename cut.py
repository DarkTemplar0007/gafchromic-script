import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector
import os

# =========================
# NAJDI TIFF AUTOMATICKY
# =========================

def find_first_tiff(folder):
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(('.tif', '.tiff')):
                return os.path.join(root, file)
    return None

image_path = find_first_tiff("./")

if image_path is None:
    raise ValueError("Žádný TIFF soubor nebyl nalezen!")

print("Použitý soubor:", image_path)

# === Načtení obrázku ===
img = Image.open(image_path)
img_np = np.array(img).astype(np.float32)

# =========================
# INTERAKTIVNÍ VÝBĚR OBDÉLNÍKU
# =========================

selected_rect = None

def onselect(eclick, erelease):
    global selected_rect

    x1, y1 = int(eclick.xdata), int(eclick.ydata)
    x2, y2 = int(erelease.xdata), int(erelease.ydata)

    selected_rect = (min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2))
    print("Vybraný obdélník:", selected_rect)

    plt.close()

fig, ax = plt.subplots()
ax.imshow(img_np.astype(np.uint8))
ax.set_title("Táhni myší pro výběr obdélníku")

rs = RectangleSelector(
    ax,
    onselect,
    useblit=True,
    button=[1],
    minspanx=5,
    minspany=5,
    spancoords='pixels',
    interactive=True
)

plt.show()

# =========================
# FUNKCE
# =========================

def crop_rectangle(image_array, rect):
    x1, y1, x2, y2 = rect
    
    if image_array.ndim == 2:
        return image_array[y1:y2, x1:x2]
    else:
        return image_array[y1:y2, x1:x2, :]

def to_grayscale(img):
    if img.ndim == 2:
        return img
    
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    
    return 0.299 * r + 0.587 * g + 0.114 * b

def normalize_by_pixel(gray):
    ref = gray[1, 1]
    if ref == 0:
        ref = 1e-6
    return gray / ref

def scale_to_01(gray):
    p1 = np.percentile(gray, 1)
    p99 = np.percentile(gray, 99)

    if p99 - p1 < 1e-6:
        return np.zeros_like(gray)

    return (gray - p1) / (p99 - p1)

def process_crop(crop):
    gray = to_grayscale(crop)
    norm = normalize_by_pixel(gray)
    scaled = scale_to_01(norm)
    return gray, scaled

def center_slices(proc):
    h, w = proc.shape
    cy, cx = h // 2, w // 2

    horizontal = proc[cy, :]
    vertical = proc[:, cx]

    return horizontal, vertical

def norm(x):
    x = x - np.min(x)
    if np.max(x) > 0:
        x = x / np.max(x)
    return x

# =========================
# PIPELINE
# =========================

if selected_rect is None:
    raise ValueError("Nebyl vybrán žádný obdélník!")

crop1 = crop_rectangle(img_np, selected_rect)
gray1, proc1 = process_crop(crop1)

# === Obrázek s konturami ===
plt.figure(figsize=(5,5))
plt.imshow(gray1, cmap="gray")
plt.contour(proc1, levels=10, linewidths=1.5)
plt.axis("off")
#plt.savefig('obr1.pgf')

# =========================
# STŘEDOVÉ ŘEZY
# =========================

h1, v1 = center_slices(proc1)
h1, v1 = norm(h1), norm(v1)

# === Horizontální řez ===
plt.figure(figsize=(6,4))
plt.plot(h1)
plt.xlabel("x")
plt.ylabel("Intenzita")
plt.gca().invert_yaxis()
plt.tight_layout()
#plt.savefig('x1-cut.pgf')

# === Vertikální řez ===
plt.figure(figsize=(6,4))
plt.plot(v1)
plt.xlabel("y")
plt.ylabel("Intenzita")
plt.gca().invert_yaxis()
plt.tight_layout()
#plt.savefig('y1-cut.pgf')

plt.show()
