import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import cv2

# =========================================================
# propagation
# =========================================================
def prop(wave, wavelength, z, dx):

    k = 2*np.pi / wavelength
    H, W = wave.shape

    fx = np.fft.fftfreq(W, dx)
    fy = np.fft.fftfreq(H, dx)
    FX, FY = np.meshgrid(fx, fy)

    Ht = np.exp(
        1j * k * z *
        np.sqrt(
            np.maximum(
                0,
                1 - (wavelength*FX)**2 - (wavelength*FY)**2
            )
        )
    )

    U = fftshift(fft2(wave))
    Uz = ifft2(ifftshift(U * Ht))

    return Uz


# =========================================================
# FSR reconstruction (with debug)
# =========================================================
def fsr(stack, wavelengths, dz, niter=30, dx=5e-6):

    obj = np.sqrt(stack[0]).astype(np.complex64)
    obj = obj / (np.abs(obj) + 1e-8)

    loss_curve = []

    for it in range(niter):

        acc = 0
        err = 0

        for i in range(len(wavelengths)):

            psi = prop(obj, wavelengths[i], dz[i], dx)

            I = np.abs(psi)**2 + 1e-8

            psi_up = np.sqrt(stack[i]) * psi / np.sqrt(I)

            obj_update = prop(psi_up, wavelengths[i], -dz[i], dx)

            acc += obj_update

            err += np.mean((np.abs(psi)**2 - stack[i])**2)

        obj = acc / len(wavelengths)

        loss_curve.append(err)

        print(f"iter {it} | fsr loss {err:.6f}")

    plt.figure()
    plt.plot(loss_curve)
    plt.title("FSR convergence")
    plt.xlabel("iter")
    plt.ylabel("error")
    plt.show()

    return obj


# =========================================================
# Physics model
# =========================================================
class CASSIPhysics:

    def __init__(self, mask, shift_step=0):
        self.mask = torch.tensor(mask, dtype=torch.float32)
        self.shift_step = shift_step

    def shift(self, x, s):
        if s == 0:
            return x
        return torch.roll(x, shifts=int(s), dims=-1)

    def A(self, x):
        B, C, H, W = x.shape

        y = torch.zeros((B, 1, H, W), device=x.device)
        mask = self.mask.to(x.device)

        energy = []

        for i in range(C):

            tmp = x[:, i:i+1] * mask[i:i+1]
            tmp = self.shift(tmp, i * self.shift_step)

            energy.append(tmp.abs().mean().item())

            y += tmp

        y = y / (y.amax(dim=(-1, -2), keepdim=True) + 1e-8)

        # show channel energy distribution
        print("channel energy:", energy)

        return y

    def AT(self, y, C=5):

        B, _, H, W = y.shape

        x = torch.zeros((B, C, H, W), device=y.device)
        mask = self.mask.to(y.device)

        for i in range(C):

            tmp = self.shift(y, -i * self.shift_step)
            x[:, i:i+1] = tmp * mask[i:i+1]

        return x


# =========================================================
# Denoiser
# =========================================================
class Denoiser(nn.Module):

    def __init__(self, ch=5):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(ch, 32, 3, 1, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 32, 3, 1, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, ch, 3, 1, 1)
        )

    def forward(self, x):
        return x + 0.1 * self.net(x)


# =========================================================
# model
# =========================================================
class UnrolledCASSI(nn.Module):

    def __init__(self, physics, iters=8, lr=0.2):
        super().__init__()
        self.physics = physics
        self.iters = iters
        self.lr = lr

        self.priors = nn.ModuleList(
            [Denoiser() for _ in range(iters)]
        )

    def forward(self, y):

        x = self.physics.AT(y)

        for i in range(self.iters):

            Ax = self.physics.A(x)
            grad = self.physics.AT(Ax - y)

            x = x - self.lr * grad
            x = self.priors[i](x)

        return x


# =========================================================
# MAIN
# =========================================================
k = 2
device = "cuda" if torch.cuda.is_available() else "cpu"

data = np.load("tie_test4.npz")

measurement = data["measurement"][k]
gt_stack = data["gt_stack"][k]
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


measurement_t = torch.tensor(
    measurement,
    dtype=torch.float32
).unsqueeze(0).to(device)

physics = CASSIPhysics(mask)

model = UnrolledCASSI(physics).to(device)

model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)

model.eval()

# =========================================================
# inference
# =========================================================
with torch.no_grad():
    recon = model(measurement_t)

recon = recon.cpu().numpy()[0]

print("\n===== RECON STATS =====")
print("min:", recon.min())
print("max:", recon.max())
print("mean:", recon.mean())
print("shape:", recon.shape)


# =========================================================
# reconstruction visualization
# =========================================================
plt.figure(figsize=(12,6))

for i in range(5):

    plt.subplot(2,5,i+1)
    plt.imshow(gt_stack[i], cmap='gray')
    plt.title(f"GT {i}")
    plt.axis('off')

    plt.subplot(2,5,i+6)
    plt.imshow(recon[i], cmap='gray')
    plt.title(f"Pred {i}")
    plt.axis('off')

plt.suptitle("Reconstruction Comparison")
plt.show()


# =========================================================
# physics consistency check
# =========================================================
pred_meas = physics.A(
    torch.tensor(recon).unsqueeze(0).float().to(device)
).cpu().numpy()[0,0]

original_meas = data["measurement"][k,0]

error_map = np.abs(original_meas - pred_meas)

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(original_meas, cmap='gray')
plt.title("Original Meas")
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(pred_meas, cmap='gray')
plt.title("Reprojected Meas")
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(error_map, cmap='hot')
plt.title("Error Map")
plt.axis('off')

plt.show()


print("\nMEAS error:", np.mean(error_map))


# =========================================================
# FSR reconstruction
# =========================================================
stack = np.clip(recon, 0, None)

obj = fsr(
    stack,
    wavelengths=[
        580e-9,
        590e-9,
        600e-9,
        610e-9,
        620e-9
    ],
    dz=[
        -20e-6,
        -10e-6,
        0,
        10e-6,
        20e-6
    ]
)

ori = fsr(
    gt_stack,
    wavelengths=[
        580e-9,
        590e-9,
        600e-9,
        610e-9,
        620e-9
    ],
    dz=[
        -20e-6,
        -10e-6,
        0,
        10e-6,
        20e-6
    ]
)
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(np.abs(obj), cmap='gray')
plt.subplot(1,2,2)
plt.imshow(np.abs(ori),cmap ='gray')
plt.title("FSR Object Phase")
plt.axis('off')
plt.show()
