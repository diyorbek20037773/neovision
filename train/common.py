"""Neo Vision — o'qitish vositalari uchun umumiy sozlamalar.

Detektor sinflari (data.yaml bilan bir xil tartib):
  0 bag        — sumka, ryukzak, paket, qo'l sumkasi (odamda yoki qo'lida)
  1 held_item  — qo'ldagi kichik tovar (shokolad, banka, quti, shisha ...)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # poc/
DATA = ROOT / "data"
MODELS = ROOT / "models"
CLASSES = ["bag", "held_item"]

# YOLOE prompt-free lug'atidagi nomlar shu so'zlarni o'z ichiga olsa -> "bag"
BAG_WORDS = ("backpack", "handbag", "bag", "purse", "satchel", "rucksack", "briefcase", "tote",
             "knapsack", "schoolbag", "luggage", "suitcase", "pouch", "sack")
# Bu so'zlar "bag"ga tushmasin (tea bag, punching bag, airbag ...)
NOT_BAG_TOKENS = ("beanbag", "airbag", "feedbag", "punchbag", "sandbag", "teabag")
BAG_EXCLUDE = ("ice bag", "garbage", "punch bag", "tea bag", "punching", "airbag", "air bag", "sleeping bag", "bean bag", "bagel", "baggage claim")

# held_item bo'la olmaydigan narsalar (odam, kiyim, mebel, bino ...)
NOT_ITEM_WORDS = (
    "person", "man", "woman", "boy", "girl", "child", "people", "human", "face", "head", "hair", "hand",
    "finger", "arm", "leg", "foot", "body", "skin", "eye", "nose", "mouth", "ear", "beard",
    "shirt", "t-shirt", "jacket", "coat", "dress", "jeans", "trousers", "pants", "shorts", "skirt",
    "sweater", "hoodie", "suit", "uniform", "clothing", "clothes", "sleeve", "collar", "glove",
    "hat", "cap", "helmet", "scarf", "shoe", "sneaker", "boot", "sock", "belt", "watch", "bracelet",
    "glasses", "sunglasses", "mask", "hijab", "veil", "tie",
    "shelf", "shelves", "rack", "cabinet", "counter", "table", "desk", "chair", "floor", "wall",
    "ceiling", "door", "window", "room", "store", "shop", "supermarket", "building", "tile",
    "refrigerator", "fridge", "freezer", "display", "showcase", "pillar", "column", "stair",
    "light", "lamp", "camera", "sign", "poster", "board", "screen", "monitor", "computer",
    "cart", "trolley", "basket",  # savat — tovar emas, alohida signal
)


def is_bag(name: str) -> bool:
    """So'z bo'yicha (substring emas): 'cabbage', 'garbage', 'totem pole', 'bagpipe' sumka emas."""
    n = name.lower()
    if any(x in n for x in BAG_EXCLUDE):
        return False
    toks = n.replace("-", " ").split()
    return any(t in BAG_WORDS or (t.endswith("bag") and t not in NOT_BAG_TOKENS) for t in toks)


def is_item_candidate(name: str) -> bool:
    n = name.lower()
    if is_bag(n):
        return False
    toks = n.replace("-", " ").split()
    return not any(w in toks or n == w for w in NOT_ITEM_WORDS)

# Pipeline uchun: YOLOE lug'atidan faqat do'kon tovarlariga o'xshash nomlar (o'g'irlanadigan kichik tovarlar)
RETAIL_ITEM_WORDS = ("bottle", "can", "tin", "chocolate", "candy", "candy bar", "sweets", "snack", "chips",
                     "box", "carton", "package", "packet", "packaging", "jar", "butter", "cheese", "yogurt",
                     "drink", "beverage", "juice", "soda", "energy drink", "beer", "wine", "milk", "coffee",
                     "cigarette", "lipstick", "perfume", "shampoo", "cosmetics", "deodorant", "tube",
                     "wallet", "mobile phone", "cellphone", "smartphone", "phone", "container", "cup",
                     "biscuit", "cookie", "gum", "pack", "product")


ITEM_EXCLUDE = ("bridge", "turtle", "garden", "hall", "ship", "machine", "opener", "screw", "cake", "mousse",
                "brush", "mirror", "bean", "truck", "girder", "tea")


def is_retail_item(name: str) -> bool:
    n = name.lower()
    if is_bag(n) or not is_item_candidate(n):
        return False
    toks = n.replace("-", " ").split()
    if any(t in ITEM_EXCLUDE for t in toks):
        return False
    return any(w in toks or n == w for w in RETAIL_ITEM_WORDS)
