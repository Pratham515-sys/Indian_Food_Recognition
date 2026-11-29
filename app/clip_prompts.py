"""Text prompts for the CLIP second-opinion check (see non_dish_check.py)."""

# One description per supported dish (key = class name used by the dish model)
DISH_PROMPTS = {
    "butter_naan":   "butter naan, an Indian tandoori flatbread",
    "chai":          "a cup of Indian masala chai, hot milky tea",
    "chapati":       "chapati roti, a thin Indian whole wheat flatbread",
    "chole_bhature": "chole bhature, chickpea curry with fried puffy bread",
    "dal_makhani":   "dal makhani, a creamy black lentil curry",
    "dhokla":        "dhokla, a yellow steamed Gujarati snack",
    "idli":          "idli, white steamed South Indian rice cakes",
    "jalebi":        "jalebi, an orange spiral-shaped Indian sweet",
    "kaathi_rolls":  "a kathi roll, an Indian flatbread wrap",
    "kadai_paneer":  "kadai paneer, a paneer curry with peppers",
    "kulfi":         "kulfi, Indian frozen milk dessert",
    "masala_dosa":   "masala dosa, a crispy South Indian crepe",
    "paani_puri":    "pani puri, hollow crispy puris street food",
    "pakode":        "pakora, Indian deep fried fritters",
    "pav_bhaji":     "pav bhaji, mashed vegetable curry with bread rolls",
    "samosa":        "samosa, a fried triangular pastry",
}

# Things that are NOT one of the supported dishes
NEGATIVE_PROMPTS = {
    # drinks
    "orange juice": "a glass of orange juice",
    "fruit juice": "a glass of fruit juice",
    "lemonade": "a glass of lemonade",
    "smoothie": "a smoothie or milkshake",
    "coffee": "a cup of coffee",
    "cold coffee": "a glass of iced coffee",
    "soft drink": "a glass of soda or soft drink",
    "beer or wine": "a glass of beer or wine",
    "water": "a glass of water",
    # foods from other cuisines
    "pizza": "a pizza",
    "burger": "a burger",
    "french fries": "french fries",
    "pasta": "a plate of pasta",
    "noodles": "a bowl of noodles",
    "fried rice": "a plate of fried rice",
    "sushi": "sushi",
    "tacos": "tacos",
    "sandwich": "a sandwich",
    "salad": "a salad",
    "cake": "a slice of cake",
    "donut": "donuts",
    "bread": "a loaf of bread",
    "fruit": "fresh fruit",
    "steak or meat": "a steak or grilled meat",
    "biryani": "biryani rice",
    "gulab jamun": "gulab jamun sweets in syrup",
    # Indian dishes that are not among the 16 classes and look like one of them
    "parotta": "Kerala parotta, a flaky layered flatbread with spiral layers",
    "vada": "medu vada, fried savoury lentil doughnuts",
    "upma": "upma, savoury semolina porridge",
    "poha": "poha, flattened rice with turmeric and peanuts",
    "puri": "puri, small round puffed fried bread",
    "rasgulla": "rasgulla, white spongy balls in sugar syrup",
    "momos": "momos, steamed dumplings",
    "appam": "appam, a bowl-shaped lacy rice pancake",
    "pongal": "ven pongal, rice and lentil porridge",
    "uttapam": "uttapam, a thick rice pancake with vegetable toppings",
    "idiyappam": "idiyappam, steamed rice noodle string hoppers",
    "chicken curry": "chicken curry with gravy",
    "fish curry": "fish curry",
    "rajma": "rajma, red kidney bean curry",
    "sambar": "sambar, lentil and vegetable stew",
    "plain rice": "a plate of plain white rice",
    # non-food
    "person": "a photo of a person",
    "animal": "a photo of an animal",
    "vehicle": "a photo of a car or vehicle",
    "electronics": "a phone, laptop or electronic device",
    "building": "a building or landscape",
    "document": "a screenshot or document with text",
    "object": "a household object or furniture",
}

PROMPTS = [(k, f"a photo of {v}.") for k, v in DISH_PROMPTS.items()] + \
          [("neg:" + k, f"a photo of {v}.") for k, v in NEGATIVE_PROMPTS.items()]
