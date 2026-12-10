import torch

models = {
    "Original Model": "models/original_model.pth",
    "Robust Model": "models/robust_model.pth"
}

for name, path in models.items():
    print(f"\nChecking {name}...")

    try:
        weights = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        print("Successfully loaded!")
        print("Number of parameter entries:", len(weights))

    except Exception as e:
        print("Loading failed:", e)