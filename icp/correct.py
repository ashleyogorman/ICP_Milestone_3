import re

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from icp.assertions import normalize
from icp.fields import reading_order

# Alex
EDIT_LIMIT = 0.34


def load_addresses(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def chinese_only(text: str) -> str:
    return re.sub(r"[^一-鿿]", "", text)


def correct_addresses(detections: list[dict], addresses: list[str], limit: float = EDIT_LIMIT) -> list[dict]:
    order = [dict(d) for d in reading_order(detections)]
    candidates = []
    for i in range(len(order)):
        spans = [(i,)] + ([(i, i + 1)] if i + 1 < len(order) else [])
        for span in spans:
            parts = [chinese_only(normalize(order[j]["word"])) for j in span]
            if not all(parts):
                continue
            match, distance, _ = process.extractOne("".join(parts), addresses, scorer=Levenshtein.distance)
            if distance <= limit * len(match):
                candidates.append((distance / len(match), -len(span), span, match))
    used = set()
    for _, _, span, match in sorted(candidates):
        if used & set(span):
            continue
        used |= set(span)
        if len(span) == 1:
            order[span[0]]["word"] = match
        else:
            a, b = (len(chinese_only(normalize(order[j]["word"]))) for j in span)
            cut = round(len(match) * a / (a + b))
            order[span[0]]["word"], order[span[1]]["word"] = match[:cut], match[cut:]
    return order


def address_corrected(ocr_fn, addresses: list[str]):
    def ocr(image):
        return correct_addresses(ocr_fn(image), addresses)
    return ocr
