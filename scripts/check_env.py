"""Quick environment check: GPU, key libraries, and a tiny DP-BiLSTM step."""
import importlib, torch

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          f"| {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB")

for m in ["flwr", "opacus", "mapie", "shap", "captum", "sklearn", "pandas",
          "duckdb", "onnxruntime", "fastapi"]:
    mod = importlib.import_module(m)
    print(f"{m:12s}", getattr(mod, "__version__", "ok"))

# Tiny BiLSTM + Opacus step on the GPU (48 h x 40 vars, like CinC 2019)
from opacus import PrivacyEngine
from opacus.layers import DPLSTM

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = DPLSTM(40, 64, batch_first=True, bidirectional=True)
        self.head = torch.nn.Linear(128, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])

dev = "cuda" if torch.cuda.is_available() else "cpu"
x, y = torch.randn(512, 48, 40), torch.randint(0, 2, (512, 1)).float()
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=64)
model = Net().to(dev)
opt = torch.optim.Adam(model.parameters(), 1e-3)
model, opt, loader = PrivacyEngine().make_private(
    module=model, optimizer=opt, data_loader=loader, noise_multiplier=1.0, max_grad_norm=1.0)
for xb, yb in loader:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb.to(dev)), yb.to(dev))
    opt.zero_grad(); loss.backward(); opt.step()
print("DP-BiLSTM training step OK on", dev, "| loss", round(loss.item(), 4))
