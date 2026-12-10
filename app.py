import csv
import os
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image
from utils.attack_utils import fgsm_attack
from utils.model_utils import load_model, predict_image
from utils.pgd_utils import pgd_attack

# =====================================================
# MODEL PATHS
# =====================================================
ORIGINAL_MODEL_PATH = "models/original_model.pth"
POISONED_MODEL_PATH = "models/poisoned_model.pth"

ASSETS_FOLDER = "assets"
os.makedirs(ASSETS_FOLDER, exist_ok=True)


# =====================================================
# LOAD MODELS
# =====================================================
def load_all_models():
    print("\nLoading Original Model...")
    original_model = load_model(ORIGINAL_MODEL_PATH)
    print("Original Model loaded successfully!")

    print("\nLoading Poisoned Model...")
    poisoned_model = load_model(POISONED_MODEL_PATH)
    print("Poisoned Model loaded successfully!")

    return original_model, poisoned_model


# =====================================================
# PREDICTION
# =====================================================
def get_prediction(model, image):
    model.eval()
    prediction, confidence = predict_image(model, image)
    return prediction, round(confidence, 2)


# =====================================================
# SAVE ADVERSARIAL IMAGE
# =====================================================
def save_adversarial_image(tensor, filename):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Attack function must return a PyTorch tensor.")

    tensor = tensor.detach().cpu().clamp(0, 1)

    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError("Expected image tensor shape [3, height, width].")

    image = to_pil_image(tensor)
    save_path = os.path.join(ASSETS_FOLDER, filename)
    image.save(save_path)
    return image


# =====================================================
# ADD RESULT TO TABLE
# =====================================================
def add_result(
    results,
    attack_name,
    model_name,
    model,
    image,
    clean_prediction,
):
    prediction, confidence = get_prediction(model, image)
    changed = "Yes" if prediction != clean_prediction else "No"

    results.append({
        "Attack": attack_name,
        "Model": model_name,
        "Prediction": prediction,
        "Confidence (%)": confidence,
        "Prediction Changed": changed,
    })


# =====================================================
# DISPLAY COMPARISON TABLE
# =====================================================
def display_results(results):
    print("\n")
    print("=" * 105)
    print("FINAL ATTACK COMPARISON")
    print("=" * 105)
    print(
        f"{'Attack':<16}"
        f"{'Model':<20}"
        f"{'Prediction':<28}"
        f"{'Confidence (%)':<19}"
        f"{'Changed?':<15}"
    )
    print("-" * 105)

    for row in results:
        print(
            f"{str(row['Attack']):<16}"
            f"{str(row['Model']):<20}"
            f"{str(row['Prediction']):<28}"
            f"{str(row['Confidence (%)']):<19}"
            f"{str(row['Prediction Changed']):<15}"
        )

    print("=" * 105)


# =====================================================
# SAVE RESULTS AS CSV
# =====================================================
def save_results(results):
    csv_path = os.path.join(ASSETS_FOLDER, "attack_comparison.csv")
    headers = [
        "Attack",
        "Model",
        "Prediction",
        "Confidence (%)",
        "Prediction Changed",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(results)

    print("\nCSV file saved successfully!")
    print("Location:", csv_path)


# =====================================================
# MAIN APPLICATION
# =====================================================
def main():
    print("\n")
    print("=" * 75)
    print("TOMATO LEAF ADVERSARIAL ATTACK SYSTEM")
    print("=" * 75)

    # ---------------------------------------------
    # STEP 1: LOAD ALL MODELS
    # ---------------------------------------------
    original_model, poisoned_model = load_all_models()

    # ---------------------------------------------
    # STEP 2: ENTER IMAGE PATH
    # ---------------------------------------------
    print("\nSTEP 1: SELECT IMAGE")
    image_path = input("\nEnter tomato image path: ").strip().strip('"').strip("'")

    if not os.path.isfile(image_path):
        print("\nERROR: Image file does not exist.")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        print("\nERROR: Unable to open image.")
        print(error)
        return

    print("\nImage loaded successfully!")

    # ---------------------------------------------
    # STEP 3: ENTER EPSILON
    # ---------------------------------------------
    print("\nSTEP 2: SELECT EPSILON")
    print("1. 0.01")
    print("2. 0.03")
    print("3. 0.05")
    print("4. Custom value")

    choice = input("\nEnter choice (1/2/3/4): ").strip()
    epsilon_options = {
        "1": 0.01,
        "2": 0.03,
        "3": 0.05,
    }

    if choice in epsilon_options:
        epsilon = epsilon_options[choice]
    elif choice == "4":
        try:
            epsilon = float(input("Enter custom epsilon: "))
        except ValueError:
            print("\nInvalid epsilon value.")
            return
    else:
        print("\nInvalid choice.")
        return

    if not 0 <= epsilon <= 1:
        print("\nEpsilon must be between 0 and 1.")
        return

    print("\nSelected epsilon:", epsilon)

    results = []

    # ---------------------------------------------
    # STEP 4: CLEAN IMAGE PREDICTION
    # ---------------------------------------------
    print("\n")
    print("=" * 75)
    print("CLEAN IMAGE PREDICTION")
    print("=" * 75)

    original_clean, original_conf = get_prediction(original_model, image)

    print("\nOriginal Model")
    print("Prediction:", original_clean)
    print("Confidence:", original_conf, "%")

    results.append({
        "Attack": "Clean",
        "Model": "Original",
        "Prediction": original_clean,
        "Confidence (%)": original_conf,
        "Prediction Changed": "No",
    })

    # ---------------------------------------------
    # STEP 5: FGSM ATTACK
    # ---------------------------------------------
    print("\n")
    print("=" * 75)
    print("FGSM ATTACK")
    print("=" * 75)

    print("\nGenerating FGSM adversarial image...")
    fgsm_tensor = fgsm_attack(original_model, image, epsilon)
    fgsm_image = save_adversarial_image(fgsm_tensor, "fgsm_image.png")
    print("FGSM image generated successfully!")

    add_result(
        results,
        "FGSM",
        "Original",
        original_model,
        fgsm_image,
        original_clean,
    )

    # ---------------------------------------------
    # STEP 6: PGD ATTACK
    # ---------------------------------------------
    print("\n")
    print("=" * 75)
    print("PGD ATTACK")
    print("=" * 75)

    print("\nGenerating PGD adversarial image...")
    pgd_tensor = pgd_attack(
        original_model,
        image,
        epsilon,
        alpha=min(0.002, epsilon / 4),
        iterations=10,
    )
    pgd_image = save_adversarial_image(pgd_tensor, "pgd_image.png")
    print("PGD image generated successfully!")

    add_result(
        results,
        "PGD",
        "Original",
        original_model,
        pgd_image,
        original_clean,
    )

    # ---------------------------------------------
    # STEP 7: LABEL-FLIPPING POISONING
    # ---------------------------------------------
    print("\n")
    print("=" * 75)
    print("LABEL-FLIPPING POISONING COMPARISON")
    print("=" * 75)

    print("\nPoisoning percentage: 10%")
    print("Predicting with Poisoned Model...")
    poisoned_prediction, poisoned_conf = get_prediction(poisoned_model, image)

    print("\nPOISONED MODEL")
    print("Prediction:", poisoned_prediction)
    print("Confidence:", poisoned_conf, "%")

    add_result(
        results,
        "Poisoning",
        "Poisoned",
        poisoned_model,
        image,
        original_clean,
    )

    # ---------------------------------------------
    # STEP 8: FINAL COMPARISON TABLE
    # ---------------------------------------------
    display_results(results)

    # ---------------------------------------------
    # STEP 9: SAVE CSV
    # ---------------------------------------------
    save_results(results)

    print("\nGenerated images:")
    print("1. assets/fgsm_image.png")
    print("2. assets/pgd_image.png")
    print("\nApplication completed successfully!")


# =====================================================
# RUN APPLICATION
# =====================================================
if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        print("\nFILE ERROR:")
        print(error)
    except Exception as error:
        print("\nAPPLICATION ERROR:")
        print(error)
        raise

