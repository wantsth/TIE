import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from matplotlib import pyplot as plt
def prop(wave, wavelength, z, dx):

    k = 2*np.pi / wavelength

    H, W = wave.shape

    fx = np.fft.fftfreq(W, dx)
    fy = np.fft.fftfreq(H, dx)

    FX, FY = np.meshgrid(fx, fy)

    Ht = np.exp(1j*k*z*np.sqrt(
        np.maximum(0, 1 - (wavelength*FX)**2 - (wavelength*FY)**2)
    ))

    U = fftshift(fft2(wave))
    Uz = ifft2(ifftshift(U * Ht))

    return Uz


def fsr(stack, wavelengths, dz, niter=20, dx=5e-6):

    obj = np.sqrt(stack[0]).astype(np.complex64)

    obj = obj / (np.abs(obj) + 1e-8)

    for it in range(niter):

        acc = 0

        for i in range(len(wavelengths)):

            psi = prop(obj, wavelengths[i], dz[i], dx)

            I = np.abs(psi)**2 + 1e-8

            psi_up = np.sqrt(stack[i]) * psi / np.sqrt(I)

            obj_update = prop(psi_up, wavelengths[i], -dz[i], dx)

            acc += obj_update

        obj = acc / len(wavelengths)

        print("iter", it)

    return obj

data = np.load('tie_train2.npz')

stack = data["gt_stack"][0]
for i in range(4):
    plt.subplot(1,4,i+1)
    plt.imshow(np.angle(stack[i+1]-stack[i]), cmap='Purples')
    plt.title(f"GT ch {i}")
    plt.axis('off')
plt.tight_layout()
plt.show()

# obj = fsr(
#     stack=data["gt_stack"][0],
#     wavelengths=[580e-9,590e-9,600e-9,610e-9,620e-9],
#     dz=[-20e-6,-10e-6,0,10e-6,20e-6],
#     niter=20
# )

# plt.imshow(np.angle(obj), cmap='gray')
# plt.title("Recovered Phase")
# plt.axis('off')
# plt.show()