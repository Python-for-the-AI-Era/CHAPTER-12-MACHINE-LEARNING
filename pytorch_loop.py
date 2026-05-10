import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ── Tensors ───────────────────────────────────────────────
t = torch.tensor([1.,2.,3.])
torch.zeros(3,4); torch.randn(3,4); torch.arange(10).float()
t.to("cuda"); t.cpu(); t.numpy()         # numpy shares memory (CPU only)
t.view(2,6); t.unsqueeze(0); t.squeeze()
t.permute(2,0,1)                         # reorder axes (HWC→CHW for images)

# ── Autograd ─────────────────────────────────────────────
x = torch.tensor([2.0], requires_grad=True)
y = x**3 + 2*x - 1; y.backward()
x.grad   # 3*4 + 2 = 14
with torch.no_grad():   # inference — no gradient tracking
    preds = model(data)
loss.detach().item()    # Python float from tensor

# ── Custom Dataset ────────────────────────────────────────
class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X); self.y = torch.LongTensor(y)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

loader = DataLoader(MyDataset(X_tr, y_tr),
    batch_size=64, shuffle=True, num_workers=4, pin_memory=True)

# ── Model ─────────────────────────────────────────────────
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20,128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128,64), nn.ReLU(),
            nn.Linear(64,3),
        )
    def forward(self, x): return self.net(x)

model = Net().to("cuda" if torch.cuda.is_available() else "cpu")

# ── Training loop ─────────────────────────────────────────
opt  = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched= optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
crit = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        opt.zero_grad()
        loss = crit(model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # prevent exploding grad
        opt.step()
    sched.step()

    model.eval()
    with torch.no_grad():
        val_loss = sum(crit(model(xb.to(device)), yb.to(device)).item()
                       for xb, yb in val_loader)

# ── Save / Load ────────────────────────────────────────────
torch.save(model.state_dict(), "model.pt")
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()   # MUST — disables Dropout/BatchNorm training mode