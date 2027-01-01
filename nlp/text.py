"""Conservative normalization for matching. Keep display strings untouched."""

import re
import unicodedata


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFC", value).translate(
        str.maketrans("يك۰۱۲۳۴۵۶۷۸۹", "یک0123456789")
    )
    return " ".join(text.replace("\u200c", " ").casefold().split())


def tokens(value: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", normalize(value))
