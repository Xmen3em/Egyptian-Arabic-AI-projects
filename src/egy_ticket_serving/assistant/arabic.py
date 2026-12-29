"""Days and dates in the words that people use in Egypt."""

from datetime import date


MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


def days_in_words(days: int) -> str:
    # Arabic has its own word for two, and counts 3 to 10 with the plural and larger numbers with the singular.
    return {1: "يوم واحد", 2: "يومين"}.get(days) or f"{days} {'أيام' if days <= 10 else 'يوم'}"


def days_ago(days: int) -> str:
    return {0: "النهارده", 1: "امبارح"}.get(days) or f"من {days_in_words(days)}"


def day_and_month(day: date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}"


def day_month_and_year(day: date) -> str:
    return f"{day_and_month(day)} {day.year}"
