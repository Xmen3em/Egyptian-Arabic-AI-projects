"""Days and dates in the words that people use in Egypt."""

from datetime import date


MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")
SPECIAL_DAYS = {0: "النهارده", 1: "امبارح", 2: "من يومين"}


def days_ago(days: int) -> str:
    # Arabic counts 3 to 10 with the plural and larger numbers with the singular.
    return SPECIAL_DAYS.get(days) or f"من {days} {'أيام' if days <= 10 else 'يوم'}"


def day_and_month(day: date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}"
