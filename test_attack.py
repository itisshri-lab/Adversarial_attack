
from PIL import Image
from torchvision.transforms import ToPILImage

from utils.model_utils import load_model, predict_image
from utils.attack_utils import fgsm_attack

# Load original model
model = load_model("models/original_model.pth")

# Load sample image
image = Image.open("sample_leaf.jpg").convert("RGB")

# Predict original image
clean_class, clean_confidence = predict_image(model, image)

print("CLEAN IMAGE")
print("Prediction:", clean_class)
print("Confidence:", round(clean_confidence, 2), "%")

# Generate FGSM adversarial image
epsilon = 0.01
adversarial_tensor = fgsm_attack(model, image, epsilon)

# Convert tensor into an image
adversarial_image = ToPILImage()(adversarial_tensor)

# Save adversarial image
adversarial_image.save("assets/adversarial_image.png")

# Predict adversarial image
adv_class, adv_confidence = predict_image(
    model, adversarial_image
)

print("\nADVERSARIAL IMAGE")
print("Prediction:", adv_class)
print("Confidence:", round(adv_confidence, 2), "%")

print("\nAdversarial image saved successfully!")
