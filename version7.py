import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =========================================================
# 1. Dataset
# =========================================================
class CASSIDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)
        self.x = data["measurement"]   # (N,1,H,W)
        self.y = data["gt_stack"]       # (N,5,H,W)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = torch.tensor(self.x[i]).float()
        y = torch.tensor(self.y[i]).float()
        return x, y

# =========================================================
# 2. Physics model (CASSI)
# =========================================================
class CASSIPhysics:

    def __init__(self, mask, shift_step=0):
        self.mask = torch.tensor(mask,dtype=torch.float32)
        self.shift_step = shift_step

    def shift(self, x, s):
        if s == 0:
            return x
        return torch.roll(
            x,
            shifts=int(s),
            dims=-1
        )

    def A(self, x):
        B, C, H, W = x.shape
        y = torch.zeros(
            (B, 1, H, W),
            device=x.device
        )
        mask = self.mask.to(x.device)
        for i in range(C):
            tmp = (
                x[:, i:i+1]
                * mask[i:i+1]
            )
            tmp = self.shift(
                tmp,
                i * self.shift_step
            )
            y += tmp
        y = y / (y.amax(dim=(-1, -2),keepdim=True) + 1e-8)
        return y

    def AT(self, y, C=5):
        B, _, H, W = y.shape
        x = torch.zeros(
            (B, C, H, W),
            device=y.device
        )
        mask = self.mask.to(y.device)
        for i in range(C):
            tmp = self.shift(y,-i * self.shift_step)
            x[:, i:i+1] = (tmp * mask[i:i+1])
        return x

# =========================================================
# 3. Denoiser prior (CNN)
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
        return x + 0.1 * self.net(x)   # 🔥关键稳定点


# =========================================================
# 4. Unrolled CASSI model
# =========================================================
class UnrolledCASSI(nn.Module):
    def __init__(self, physics, iters=8, lr=0.2):
        super().__init__()
        self.physics = physics
        self.iters = iters
        self.lr = lr

        self.priors = nn.ModuleList([Denoiser() for _ in range(iters)])

    def forward(self, y):

        x = self.physics.AT(y)

        for i in range(self.iters):

            Ax = self.physics.A(x)
            grad = self.physics.AT(Ax - y)

            x = x - self.lr * grad
            x = self.priors[i](x)

        return x


# =========================================================
# 5. metrics
# =========================================================
def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / (mse + 1e-8))

import matplotlib.pyplot as plt
import torch
import numpy as np

def test_one_sample(model, dataset, device):
    model.eval()

    meas, gt = dataset[0]   # 只取第0个样本

    meas_t = meas.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(meas_t).cpu().numpy()[0]

    gt = gt.numpy()

    print("\n===== SINGLE SAMPLE RESULT =====")

    for c in range(5):
        print(f"ch {c} PSNR: {psnr(pred[c], gt[c]):.2f}")

    print("avg:", np.mean([psnr(pred[c], gt[c]) for c in range(5)]))

    # =========================
    # VISUALIZATION
    # =========================
    plt.figure(figsize=(15, 6))

    for i in range(5):
    
        # GT
        plt.subplot(2, 5, i + 1)
        plt.imshow(gt[i], cmap="gray")
        plt.title(f"GT {i}")
        plt.axis("off")
    
        # Pred
        plt.subplot(2, 5, i + 6)
        plt.imshow(pred[i], cmap="gray")
        plt.title(f"Pred {i}")
        plt.axis("off")
    
    plt.tight_layout()
    plt.show()

def evaluate(model, loader, device):

    model.eval()

    psnrs = []

    with torch.no_grad():

        for meas, gt in loader:

            meas = meas.to(device)

            pred = model(meas).cpu().numpy()[0]
            gt = gt.numpy()[0]

            vals = []

            for c in range(5):

                mse = np.mean((pred[c]-gt[c])**2)

                vals.append(
                    10*np.log10(1/(mse+1e-8))
                )

            psnrs.append(np.mean(vals))

    return np.mean(psnrs)
# =========================================================
# 6. TRAIN
# =========================================================
def train(model, train_loader, test_loader, device):

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(
        opt,
        step_size=20,
        gamma=0.5
    )
    best_psnr = 0

    for epoch in range(20):

        model.train()
        total = 0

        for meas, gt in train_loader:

            meas = meas.to(device)
            gt = gt.to(device)

            pred = model(meas)

            l1 = F.l1_loss(pred, gt)

            mse = F.mse_loss(pred, gt)

            loss = l1 + 0.2 * mse

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {epoch} | loss {total/len(train_loader):.6f}")

        # ------------------------
        # validation
        # ------------------------
        cur_psnr = evaluate(model, test_loader, device)

        print(f"Validation PSNR = {cur_psnr:.3f}")
        scheduler.step()
        if cur_psnr > best_psnr:
            best_psnr = cur_psnr

            torch.save(
                model.state_dict(),
                "best_cassi_model.pth"
            )

            # print("Saved Best Model")


# =========================================================
# 7. TEST (ALL SAMPLES)
# =========================================================
def test(model, loader, device):
    model.eval()

    psnrs = []

    with torch.no_grad():
        for meas, gt in loader:

            meas = meas.to(device)
            pred = model(meas).cpu().numpy()[0]
            gt = gt.numpy()[0]

            vals = []
            for c in range(5):
                vals.append(psnr(pred[c], gt[c]))

            psnrs.append(np.mean(vals))

    print("FINAL PSNR:", np.mean(psnrs))


# =========================================================
# 8. MAIN
# =========================================================
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load data
    train_set = CASSIDataset("/kaggle/input/datasets/wantsth/realfinal/tie_train4.npz")
    test_set  = CASSIDataset("/kaggle/input/datasets/wantsth/realfinal/tie_test4.npz")

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
    test_loader  = DataLoader(test_set, batch_size=1)

    # mask
    mask = np.load("/kaggle/input/datasets/wantsth/realfinal/tie_test4.npz")["mask"]

    physics = CASSIPhysics(
        mask,
        shift_step=0
    )

    model = UnrolledCASSI(
        physics,
        iters=8,
        lr=0.2
    ).to(device)

    # ===== train =====
    train(
        model,
        train_loader,
        test_loader,
        device
    )
    model.load_state_dict(
    torch.load(
            "best_cassi_model.pth",
            map_location=device
        )
    )

    print("Best model loaded.")

    # ===== test =====
    test(model, test_loader, device)

    test_one_sample(model, test_set, device)