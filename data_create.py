import numpy as np
import cv2
import os
from tqdm import tqdm
import random
from scipy.ndimage import shift as subpixel_shift


class DatasetGenerator:

    def __init__(self, H=256, W=256, dx=5e-6):

        self.H = H
        self.W = W
        self.dx = dx

        # spectral channels
        self.wavelengths = np.array([
            560e-9,
            580e-9,
            600e-9,
            620e-9,
            640e-9
        ])

        # equivalent propagation depths
        self.dz = np.array([
            -10e-6,
            -5e-6,
            0,
            5e-6,
            10e-6
        ])

        self.shift_step = 0

        # wavelength-selective mask
        self.mask = self.generate_mask()

    # =========================================================
    # wavelength-selective mask
    # =========================================================
    def generate_mask(self):

        L = len(self.wavelengths)
        H, W = self.H, self.W

        # 1. 完全随机初始化（不要结构）
        mask = np.random.randn(L, H, W).astype(np.float32)

        # 2. 只保留“局部相关性”，但不引入方向
        for k in range(L):
            mask[k] = cv2.GaussianBlur(mask[k], (3, 3), 0)

        # 3. 去低频偏置（关键！杀掉条纹源头）
        low_freq = cv2.GaussianBlur(mask.mean(axis=0), (0, 0), 9)
        mask = mask - low_freq[None, :, :]

        # 4. 非负化（避免相位抵消问题）
        mask = mask - mask.min()

        # 5. soft spectral mixing（核心）
        mask = mask / (np.sum(mask, axis=0, keepdims=True) + 1e-8)

        return mask

    # =========================================================
    # angular spectrum propagation
    # =========================================================
    def propagate(self, field, wavelength, z):

        fx = np.fft.fftfreq(
            self.W,
            self.dx
        )

        fy = np.fft.fftfreq(
            self.H,
            self.dx
        )

        FX, FY = np.meshgrid(
            fx,
            fy
        )

        k = 2 * np.pi / wavelength

        transfer = np.exp(
            1j * k * z *
            np.sqrt(
                np.maximum(
                    0,
                    1 -
                    (wavelength * FX) ** 2 -
                    (wavelength * FY) ** 2
                )
            )
        )

        U = np.fft.fftshift(
            np.fft.fft2(field)
        )

        Uz = np.fft.ifft2(
            np.fft.ifftshift(
                U * transfer
            )
        )

        return Uz

    # =========================================================
    # object field
    # =========================================================
    def generate_field(self, image):

        amplitude = image

        phase = np.pi * (
            image - 0.5
        )

        field = amplitude * np.exp(
            1j * phase
        )

        return field

    # =========================================================
    # generate TIE stack
    # =========================================================
    def generate_stack(self, image):

        field = self.generate_field(
            image
        )

        stack = []

        for wavelength, dz in zip(
            self.wavelengths,
            self.dz
        ):

            Uz = self.propagate(
                field,
                wavelength,
                dz
            )

            intensity = np.abs(
                Uz
            ) ** 2

            stack.append(
                intensity.astype(
                    np.float32
                )
            )

        stack = np.stack(
            stack,
            axis=0
        )

        stack /= (
            stack.max() + 1e-8
        )

        return stack

    # =========================================================
    # spectral shift
    # =========================================================
    def shift_image(
        self,
        image,
        shift_value
    ):

        shifted = subpixel_shift(
            image,
            shift=(0, shift_value),
            order=1,
            mode='nearest'
        )

        return shifted.astype(
            np.float32
        )

    # =========================================================
    # wavelength-coded measurement
    # =========================================================
    def cassi_forward(self, stack):

        measurement = np.zeros(
            (
                self.H,
                self.W
            ),
            dtype=np.float32
        )

        for i in range(
            stack.shape[0]
        ):

            coded = (
                stack[i]
                * self.mask[i]
            )

            shifted = self.shift_image(
                coded,
                i * self.shift_step
            )

            measurement += shifted

        measurement /= (
            measurement.max() + 1e-8
        )

        return measurement

    # =========================================================
    # process one image
    # =========================================================
    def process_image(
        self,
        image_path
    ):

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            return None

        image = cv2.resize(
            image,
            (
                self.W,
                self.H
            )
        )

        image = (
            image.astype(
                np.float32
            ) / 255.0
        )

        stack = self.generate_stack(
            image
        )

        measurement = self.cassi_forward(
            stack
        )

        return (
            measurement,
            stack
        )

    # =========================================================
    # build dataset
    # =========================================================
    def build_dataset(
        self,
        image_dir,
        train_path,
        test_path,
        test_ratio=0.1
    ):

        image_files = [
            os.path.join(
                image_dir,
                f
            )
            for f in os.listdir(
                image_dir
            )
            if f.endswith(
                (
                    '.png',
                    '.jpg',
                    '.jpeg',
                    '.bmp'
                )
            )
        ]

        print(
            "Found images:",
            len(image_files)
        )

        random.shuffle(
            image_files
        )

        split = int(
            len(image_files)
            * (1 - test_ratio)
        )

        train_files = image_files[:split]
        test_files = image_files[split:]

        def process_list(
            file_list
        ):

            measurements = []
            stacks = []

            for p in tqdm(
                file_list
            ):

                res = self.process_image(
                    p
                )

                if res is None:
                    continue

                m, s = res

                measurements.append(
                    m
                )

                stacks.append(
                    s
                )

            measurements = np.array(
                measurements,
                dtype=np.float32
            )

            stacks = np.array(
                stacks,
                dtype=np.float32
            )

            measurements = (
                measurements[
                    :,
                    None,
                    :,
                    :
                ]
            )

            return (
                measurements,
                stacks
            )

        train_m, train_s = process_list(
            train_files
        )

        test_m, test_s = process_list(
            test_files
        )

        np.savez_compressed(
            train_path,
            measurement=train_m,
            gt_stack=train_s,
            wavelengths=self.wavelengths,
            dz=self.dz,
            mask=self.mask
        )

        np.savez_compressed(
            test_path,
            measurement=test_m,
            gt_stack=test_s,
            wavelengths=self.wavelengths,
            dz=self.dz,
            mask=self.mask
        )

        print("\n✔ Dataset saved")
        print(
            "Train:",
            train_m.shape
        )
        print(
            "Test:",
            test_m.shape
        )


# =========================================================
# run
# =========================================================
if __name__ == "__main__":

    current_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    image_dir = os.path.join(
        current_dir,
        "data/DIV2K_train_HR"
    )

    train_path = os.path.join(
        current_dir,
        "tie_train4.npz"
    )

    test_path = os.path.join(
        current_dir,
        "tie_test4.npz"
    )

    gen = DatasetGenerator()

    gen.build_dataset(
        image_dir,
        train_path,
        test_path
    )