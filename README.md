# Dish Recognition and Calorie Estimation using Indian Food Images

Image-based recognition of 16 Indian dishes plus a non-food ("other") rejection class,
using MobileNetV2 transfer learning, with a Streamlit app that shows nutrition per 100g.

**Classes:** butter naan, chai, chapati, chole bhature, dal makhani, dhokla, idli, jalebi,
kaathi rolls, kadai paneer, kulfi, masala dosa, paani puri, pakode, pav bhaji, samosa, other.

## Setup

```bash
pip install -r requirements.txt
```

## Run the app

Run from the project folder:

```bash
streamlit run app/app.py
```

Upload a photo or use the camera. Predictions below 75% confidence are reported as
unrecognized, and the `other` class shows "Non-Food Image Detected".
The voice ("Read Aloud") feature needs an internet connection.

**Unsupported-food check** (`app/non_dish_check.py`): because the dish model can only answer with one of its
17 classes, foods it was never trained on get mapped to a similar dish (juice → chai, pizza → butter naan).
The app asks CLIP (`openai/clip-vit-base-patch16`) whether the photo looks more like a supported dish or like
something else (juices, coffee, pizza, burgers, pasta, people, animals, ... — see `app/clip_prompts.py`), and
shows "Not a Supported Indian Dish" when something else clearly wins. It only rejects predictions; it never
changes them, so the reported model accuracy is unaffected. It needs `torch` and `transformers`, and downloads
the CLIP model (~600 MB) on first run; if they are unavailable the check is skipped.

## Evaluate the model

```bash
python evaluate.py
```

Prints the test accuracy, confusion matrix and per-class precision/recall/F1 on `dataset/test`,
and saves them to `evaluation/`.

## Train

```bash
python model/train.py
```

Two-stage training: the classification head with MobileNetV2 frozen (lr 1e-3, up to 25 epochs),
then fine-tuning of the last 20 base layers (lr 1e-5, up to 30 epochs). A validation subset is held
out from `dataset/train`; `dataset/test` is only used for the final evaluation.

> Re-training overwrites `model/food_model.keras` and will give slightly different results
> than the published model. Back up the existing model first.

## Project structure

| Path | Purpose |
|---|---|
| `app/app.py` | Streamlit web application |
| `model/train.py` | MobileNetV2 training script |
| `model/food_model.keras` | Trained MobileNetV2 model used by the app |
| `model/class_indices.json` | Class name ↔ index mapping |
| `evaluate.py` | Test-set evaluation |
| `nutrition.csv` | Nutrition per 100g and dish descriptions |
| `dataset/train`, `dataset/test` | Image data, one folder per class |
| `download_other.py`, `download_weak_classes.py` | Bing Image Crawler download scripts |

## Nutrition data

`nutrition.csv` gives one value per 100g for each dish, the same format used by apps such as
MyFitnessPal, HealthifyMe and FatSecret.

- **Calories** come from USDA FoodData Central where available, otherwise the FatSecret generic
  entry for the dish.
- **Protein, carbs and fat** are estimates scaled to match those calorie values.
- **Values are approximate.** Indian dishes have no single official value, because calories depend
  on the recipe, oil, ghee and sugar used. That is why Google, ChatGPT and other apps can show
  slightly different numbers for the same dish.

Future work: show a typical calorie range per dish and estimate portion size from the image.
