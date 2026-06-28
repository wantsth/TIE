import numpy as np
import matplotlib.pyplot as plt
data = np.load("tie_test.npz")
measurement = data["measurement"]
gt_stack = data["gt_stack"]

mask = data["mask"]

# -------------------------
# show mask (VERY IMPORTANT)
# -------------------------
plt.figure(figsize=(10,3))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(mask[i], cmap='gray')
    plt.title(f"mask {i}")
    plt.axis('off')
plt.suptitle("Wavelength Mask")
plt.show()

import matplotlib.pyplot as plt
def show_stock(stack):
    plt.figure(figsize=(12,6))
    for i in range(5):
        plt.subplot(1,5,i+1)
        plt.imshow(stack[i], cmap='gray')
        plt.title(f"ch {i}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
plt.imshow(measurement[4,0], cmap='gray')
plt.title("Measurement")
plt.axis("off") 
plt.show()

show_stock(gt_stack[4])