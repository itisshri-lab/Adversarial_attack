
from PIL import Image
from torchvision import transforms

from utils.model_utils import load_model, predict_image
from utils.pgd_utils import pgd_attack

# Load original model
model = load_model("models/original_model.pth")

# Load sample image
image = Image.open("sample_leaf.jpg").convert("RGB")

# Select epsilon
epsilon = 0.05

print("\nCLEAN IMAGE")
prediction, confidence = predict_image(model, image)

print("Prediction:", prediction)
print("Confidence:", round(confidence, 2), "%")

# Generate PGD adversarial image
print("\nGenerating PGD attack...")

adversarial_tensor = pgd_attack(
    model,
    image,
    epsilon=epsilon,
    alpha=0.002,
    iterations=10
)

# Save adversarial image
adversarial_image = transforms.ToPILImage()(
    adversarial_tensor
)

adversarial_image.save("assets/pgd_adversarial_image.png")

# Predict adversarial image
print("\nPGD ADVERSARIAL IMAGE")

prediction, confidence = predict_image(
    model,
    adversarial_image
)

print("Prediction:", prediction)
print("Confidence:", round(confidence, 2), "%")

print("\nPGD attack completed!")
print("Saved: assets/pgd_adversarial_image.png")