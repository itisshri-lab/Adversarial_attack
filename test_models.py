
from utils.model_utils import load_model, DEVICE

print("Using device:", DEVICE)

original_model = load_model("models/original_model.pth")
print("Original model loaded successfully!")

robust_model = load_model("models/robust_model.pth")
print("Robust model loaded successfully!")
