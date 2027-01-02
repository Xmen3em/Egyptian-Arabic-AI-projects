"""Days and dates in the words that people use in Egypt, and text without invisible characters."""

from datetime import date
import re


# Every character that Unicode calls "default ignorable": a screen shows nothing for it, but a program reads it.
# Among them are zero-width and direction marks, the soft hyphen, variation selectors and tag characters.
INVISIBLE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f"
    "\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]")
MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


def without_invisible(text: str) -> str:
    return INVISIBLE.sub("", text)


def days_in_words(days: int) -> str:
    # Arabic has its own word for two, and counts 3 to 10 with the plural and larger numbers with the singular.
    return {1: "يوم واحد", 2: "يومين"}.get(days) or f"{days} {'أيام' if days <= 10 else 'يوم'}"


def days_ago(days: int) -> str:
    return {0: "النهارده", 1: "امبارح"}.get(days) or f"من {days_in_words(days)}"


def day_and_month(day: date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}"


def day_month_and_year(day: date) -> str:
    return f"{day_and_month(day)} {day.year}"


def day_in_words(day: date, today: date) -> str:
    """The year is said only when the day is so far away that people would ask for it."""
    return day_and_month(day) if abs((day - today).days) < 180 else day_month_and_year(day)
