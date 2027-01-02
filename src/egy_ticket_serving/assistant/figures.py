"""Find the numbers, amounts, periods and days in an Egyptian Arabic text, in digits or in words.

arabic.py writes days in words, and this module reads them back. It only says what a text holds. If a figure may be
there is decided in draft_checks.py. When a word is unclear, it is counted as a figure: a good draft that is refused
costs little, because the support agent then gets the template reply.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from datetime import date, timedelta
from fractions import Fraction
import re
from typing import Literal
import unicodedata

from egy_ticket_serving.assistant.arabic import MONTHS
from egy_ticket_serving.datasets.manifest import arabic_fold


@dataclass(frozen=True)
class Day:
    """A day as far as the text says it: 12 January, the 12th, or Tuesday. What the text leaves out is None."""

    day: int | None = None
    month: int | None = None
    year: int | None = None
    weekday: int | None = None  # Monday is 0

    def fits(self, other: date, today: date) -> bool:
        said = ((self.day, other.day), (self.month, other.month), (self.year, other.year), (self.weekday, other.weekday()))
        if any(mine is not None and mine != theirs for mine, theirs in said):
            return False
        # Without a month, people mean a day near today: a weekday of this week, or the 12th of this month or the next.
        return self.month is not None or abs((other - today).days) <= (7 if self.day is None else 31)


@dataclass(frozen=True)
class Figure:
    """One number, amount, period or day, with the words that say it.

    value is the number or the pounds as a Fraction, a period as its shortest and longest count of days, a Day, or the
    unit for everything that the store never promises: hours, percent, clock times, other money and unclear times.
    """

    written: str
    kind: Literal["number", "code", "amount", "period", "day", "other"]
    value: object
    count: Fraction | None = None  # the number in front of the unit, if the text says one
    ago: bool = False  # counted back from today, as in "two days ago"
    passed: bool = False  # "14 days have passed" can be about a time limit or about the order
    coming: bool = False  # a day that may still come: today, tomorrow, Tuesday or the 12th, unless the sentence is about the past


def _plain(text: str) -> str:
    """One spelling for a word: no difference between أ and ا or ة and ه, and no stretched letters."""
    return re.sub(r"([^\W\d_])\1{2,}", r"\1", arabic_fold(text))


def _words(*lists: str) -> frozenset[str]:
    return frozenset(_plain(word) for words in lists for word in words.split())


def _table(values: Mapping[object, str]) -> dict[str, object]:
    return {word: value for value, words in values.items() for word in _words(words)}


# Numbers

_ONES = {3: "تلات تلت ثلاث", 4: "أربع ربع", 5: "خمس", 6: "ست", 7: "سبع", 8: "تمن ثمان ثماني تمان", 9: "تسع"}
NUMBERS: dict[str, int] = _table({
    1: "واحد واحدة one", 2: "اتنين إتنين اثنين اثنان اثنتين اثنتان two", 3: "تلاتة ثلاثة تلات ثلاث تلت three", 4: "أربعة أربع four",
    5: "خمسة خمس five", 6: "ستة ست six", 7: "سبعة سبع seven", 8: "تمانية ثمانية تمنية تمن ثمان ثماني تماني eight",
    9: "تسعة تسع nine", 10: "عشرة عشر ten", 11: "حداشر احداشر", 12: "اتناشر اثناشر إطناشر", 13: "تلتاشر تلاتاشر تلتطاشر تلطاشر",
    14: "أربعتاشر أربعطاشر", 15: "خمستاشر خمسطاشر", 16: "ستاشر سطاشر", 17: "سبعتاشر سبعطاشر", 18: "تمنتاشر تمنطاشر",
    19: "تسعتاشر تسعطاشر", 20: "عشرين عشرون", 30: "تلاتين ثلاثين ثلاثون", 40: "أربعين أربعون", 50: "خمسين خمسون",
    60: "ستين ستون", 70: "سبعين سبعون", 80: "تمانين ثمانين ثمانون", 90: "تسعين تسعون",
    100: "مية ميه ماية مائة مئة ميت hundred", 200: "ميتين متين مئتين مائتين مئتان مائتان مئتي مائتي",
    1000: "ألف thousand", 2000: "ألفين ألفان ألفي", 1_000_000: "مليون million", 2_000_000: "مليونين",
}) | {  # تلتمية, خمسمائة and خمستلاف are written as one word
    _plain(one + ending): value * scale
    for value, ones in _ONES.items() for one in ones.split()
    for scale, endings in ((100, "مية ميه ماية مائة مئة ميت وميت"), (1000, "تلاف تالاف")) for ending in endings.split()}
HUNDREDS = _words("مية ميه ماية مائة مئة ميت hundred")
THOUSANDS = _words("ألف آلاف الاف تلاف تالاف thousand")
MILLIONS = _words("مليون ملايين million")
ORDINALS = _table({
    3: "تالت تالتة ثالث ثالثة", 4: "رابع رابعة", 5: "خامس خامسة", 6: "سادس سادسة", 7: "سابع سابعة", 8: "تامن تامنة ثامن ثامنة",
    9: "تاسع تاسعة", 10: "عاشر عاشرة"})
# These also mean a pronoun, a lady, a price, water or something strong, so they are a number only with a unit or a second number.
NEED_A_UNIT = _words("واحد واحدة one ست سبع تمن تسع تلت مية ميه ميت متين")
TWO = _words("اتنين إتنين اثنين اثنان")
THANKS = _words("شكر مبروك سلامة تحية حمد هنا")  # as in "a thousand thanks"

# Units

DAY, WEEK, MONTH, YEAR, POUND = "day", "week", "month", "year", "pound"
UNITS: dict[str, str] = _table({
    DAY: "يوم يوما أيام تيام day days", WEEK: "أسبوع أسبوعا أسابيع week weeks", MONTH: "شهر شهرا شهور أشهر month months",
    YEAR: "سنة سنين سنوات عام عاما أعوام year years", "hour": "ساعة ساعات hour hours", "minute": "دقيقة دقايق دقائق minute minutes",
    "second": "ثانية ثواني", POUND: "جنيه جنيها جنيهات ج egp le pound pounds",
    "other money": "دولار دولارات ريال ريالات درهم دراهم يورو دينار قرش قروش usd sar eur $ € £",
    "percent": "% ٪ بالمية بالماية بالمئة بالمائة percent"})
TWO_OF: dict[str, str] = _table({
    DAY: "يومين يومان", WEEK: "أسبوعين أسبوعان", MONTH: "شهرين شهران", YEAR: "سنتين سنتان عامين عامان", "hour": "ساعتين ساعتان",
    "minute": "دقيقتين دقيقتان", POUND: "جنيهين"})
SEVERAL = _words("أيام تيام أسابيع شهور أشهر سنين سنوات ساعات دقايق دقائق days weeks months hours minutes")
# How many days a unit has. A month and a year are not always equally long.
LENGTHS = {DAY: (1, 1), WEEK: (7, 7), MONTH: (28, 31), YEAR: (365, 366)}
WORKING = _words("عمل شغل")
AND_A_HALF = _words("ونص ونصف وربع وتلت")
PARTS = _words("نص نصف ربع تلت ثلث")
MONEY = _words("مبلغ سعر تمن ثمن قيمة فلوس مدفوع إجمالي حساب مصاريف")

# Days

MONTH_NAMES: dict[str, int] = _table(dict(enumerate(MONTHS, start=1))) | _table({
    1: "january jan", 2: "february feb", 3: "march", 4: "إبريل april", 5: "may", 6: "يونيه june", 7: "يوليه يوليا july", 8: "august",
    9: "september", 10: "october", 11: "november", 12: "دسمبر december"})
LONE_MONTHS = MONTH_NAMES.keys() - {"may", "march"}
WEEKDAYS: dict[str, int] = _table({
    0: "اتنين اثنين monday", 1: "تلات ثلاثاء ثلاثا tuesday", 2: "أربع أربعاء أربعا wednesday", 3: "خميس thursday", 4: "جمعة friday",
    5: "سبت saturday", 6: "حد أحد sunday"})
# With "the", these also mean both, the three, the four and the limit, so they are a day only next to a word about time.
UNCLEAR_WEEKDAYS = _words("اتنين اثنين تلات أربع حد")
DAYS_FROM_TODAY: dict[str, int] = _table({
    0: "النهارده النهاردة انهارده انهاردة نهارده اليوم الليلة today tonight", 1: "بكرة بكره بكرا باكر غدا غد الغد tomorrow",
    -1: "امبارح إمبارح انبارح مبارح أمس الأمس البارحة yesterday"})
TOMORROW, YESTERDAY = (frozenset(word for word, days in DAYS_FROM_TODAY.items() if days == of) for of in (1, -1))
COMING = _words("جاي جاية قادم قادمة مقبل مقبلة")
LAST = _words("فات فاتت ماضي ماضية سابق سابقة")
THIS = _words("ده دي الحالي الحالية اللي") | COMING | LAST
BEFORE_A_DAY = _words("يوم حتى لحد لغاية قبل بعد ميعاد ميعاده ميعادنا معاد موعد صباح مساء ليلة")
TIMES_OF_DAY = _words("الصبح صباحا ص مساء م العصر الضهر ظهرا المغرب العشا بالليل am pm")
PAST_VERBS = _words(
    "وصل وصلت وصلك وصلني وصلنا اتشحن اتبعت خرج اتطلب طلب طلبت رجع رجعت اترد اتسلم استلم استلمت استلام الاستلام كان كانت")
FUTURE_VERB = re.compile(r"[وف]?[هح][ينت]\w{2,}")
HOW_LONG = _words("خلال غضون ظرف بعد كمان لمدة مدة ضمان within in after")
MORE_OR_LESS = _words("أكتر أكثر أقل أزيد")
SOME = _words("كام كذا بضع بضعة عدة")
ABOUT = SOME | _words("حوالي تقريبا نحو a")
EVERY = _words("كل أي أنهي نفس")
EDGES = _words("آخر نهاية أول بداية منتصف نص خلال قبل بعد لحد هذا هذه")
AGO = _words("من منذ بقاله بقالها بقالي بقالنا")
PASSED = _words("فات فاتت عدى عدت مر مرت مضى")
BETWEEN = _words("و أو ل إلى لحد لغاية to or - – — ~")

# And, so, with, for, like and the: Arabic writes them together with the word that follows.
THE = ("ال", "وال", "فال", "بال", "كال", "لل", "ولل", "وبال")
PREFIXES = ("", "و", "ف", "ب", "ل", "ك", "وب", "ول", *THE)

_UNITS_IN_LATIN = "egp|le|days?|weeks?|months?|years?|hours?"
TOKEN = re.compile(rf"""
    (?P<date>\d{{4}}[/.-]\d{{1,2}}[/.-]\d{{1,2}}(?!\d) | \d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}(?!\d) | \d{{1,2}}/\d{{1,2}}(?!\d))
  | (?P<clock>\d{{1,2}}:\d{{2}})
  | (?P<code>(?!\d+(?:{_UNITS_IN_LATIN})\b)(?=[^\W_]*\d)(?=[^\W_]*[a-z])[^\W_]+)
  | (?P<number>\d{{1,3}}(?:[,٬،.]\d{{3}})+(?!\d)(?:[.٫]\d+)? | \d+(?:[.٫]\d+)?)
  | (?P<word>[^\W\d_]+)
  | (?P<mark>[^\w\s])""", re.VERBOSE | re.IGNORECASE)
BRACKETS_AND_QUOTES = frozenset("()[]{}<>«»\"'*`“”‘’|")


@dataclass(frozen=True)
class _Token:
    kind: str
    plain: str
    start: int
    end: int


_END = _Token("end", "", 0, 0)


def _prefix_of(word: str, table: Set[str]) -> str | None:
    """The letters in front of a word of the table, or None if it is not there."""
    return next((prefix for prefix in PREFIXES if word.startswith(prefix) and word[len(prefix):] in table), None)


def _look_up[Value](word: str, table: Mapping[str, Value]) -> Value | None:
    prefix = _prefix_of(word, table.keys())
    return None if prefix is None else table[word[len(prefix):]]


def find_figures(text: str, today: date) -> list[Figure]:
    """Every figure in the text, in the same order. today is needed for words such as tomorrow."""
    return _Reader(text, today).read()


class _Reader:
    """Reads the words one after another. Every _method takes a position and returns a figure and where it ends, or None."""

    def __init__(self, text: str, today: date):
        # NFKC turns ⑤, ５ and the joined Arabic letter shapes into ordinary ones. Vowel marks and stretching lines go.
        self._text = "".join(
            letter for letter in unicodedata.normalize("NFKC", text) if letter != "ـ" and unicodedata.category(letter) != "Mn")
        self._today = today
        self._tokens = [
            _Token(match.lastgroup, _plain(match.group()), match.start(), match.end())
            for match in TOKEN.finditer(self._text) if match.group() not in BRACKETS_AND_QUOTES]

    def read(self) -> list[Figure]:
        figures, at = [], 0
        while at < len(self._tokens):
            for find in (self._written_out, self._day_from_today, self._weekday, self._counted, self._part, self._one_unit, self._month):
                if found := find(at):
                    figure, at = found
                    figures.append(figure)
                    break
            else:
                at += 1
        return figures

    # Small helpers

    def _token(self, at: int) -> _Token:
        return self._tokens[at] if 0 <= at < len(self._tokens) else _END

    def _word(self, at: int) -> str:
        return self._token(at).plain

    def _written(self, start: int, end: int) -> str:
        return self._text[self._token(start).start:self._token(end - 1).end]

    def _said_in_the_past(self, start: int, end: int) -> bool:
        """If the closest verb before a day says that something has happened. Without one, a day can be a promise."""
        after = self._word(end + 1 if self._word(end) == "اللي" else end)
        if _prefix_of(after, LAST | COMING) is not None:
            return _prefix_of(after, LAST) is not None
        for at in range(start - 1, max(start - 5, -1), -1):
            if self._token(at).kind == "mark" or FUTURE_VERB.fullmatch(self._word(at)):
                return False
            if _prefix_of(self._word(at), PAST_VERBS) is not None:
                return True
        return False

    def _day(self, start: int, end: int, day: Day) -> tuple[Figure, int]:
        """A day with its month is clear. Any other one is measured from today."""
        return Figure(self._written(start, end), "day", day, coming=not day.month and not self._said_in_the_past(start, end)), end

    def _other(self, start: int, end: int, unit: str, count: Fraction | None = None) -> tuple[Figure, int]:
        return Figure(self._written(start, end), "other", unit, count), end

    # What can be found

    def _written_out(self, at: int) -> tuple[Figure, int] | None:
        """12/1, 2027-01-12, 5:30 or A54."""
        token = self._token(at)
        if token.kind == "code":
            return Figure(self._written(at, at + 1), "code", token.plain), at + 1
        if token.kind == "clock":
            return self._other(at, at + 1, "clock")
        if token.kind != "date":
            return None
        parts = [int(part) for part in re.split(r"[/.-]", token.plain)]
        if len(parts) == 3 and parts[0] > 31:
            parts.reverse()
        day, month, year = (*parts, None)[:3]
        return self._day(at, at + 1, Day(day, month, 2000 + year if year is not None and year < 100 else year))

    def _day_from_today(self, at: int) -> tuple[Figure, int] | None:
        """Today, tomorrow, yesterday, the day after or before, and "the same day", which no source can prove."""
        word, next_word = self._word(at), self._word(at + 1)
        days, end = _look_up(word, DAYS_FROM_TODAY), at + 1
        if word == "بعد" and next_word in TOMORROW:
            days, end = 2, at + 2
        elif word == "اول" and next_word in YESTERDAY:
            days, end = -2, at + 2
        elif word == "اخر" and next_word == "النهار":
            days, end = 0, at + 2
        elif word in {"نفس", "تاني", "ثاني"} and next_word in {"يوم", "اليوم"}:
            return self._other(at, at + 2, "another day")
        elif _prefix_of(word, {"اليوم"}) is not None and (next_word.startswith("ال") or self._token(at + 1).kind == "number"):
            # The next day, or "the seventh day", which is read as a number.
            return self._other(at, at + 2, "another day") if next_word in {"التالي", "التاني", "الثاني"} else None
        if days is None:
            return None
        then = self._today + timedelta(days=days)
        figure, end = self._day(at, end, Day(then.day, then.month, then.year))
        return replace(figure, coming=days >= 0 and not self._said_in_the_past(at, end)), end

    def _weekday(self, at: int) -> tuple[Figure, int] | None:
        word = self._word(at)
        prefix = _prefix_of(word, WEEKDAYS.keys())
        if prefix is None:
            return None
        name, after_yom = word[len(prefix):], _prefix_of(self._word(at - 1), {"يوم"}) is not None
        if not (prefix in THE or (prefix == "" and after_yom) or name.isascii()):
            return None  # for example لحد, which means "until"
        if name in UNCLEAR_WEEKDAYS and not after_yom and not self._is_about_time(at):
            return None
        weekday, end = WEEKDAYS[name], at + 1
        # Tuesday 12 January is one day, and both halves must be true.
        then = end + 1 if self._word(end) in {"الموافق", "يوم", "،", ","} else end
        dated = self._written_out(then) or self._counted(then)
        if dated and isinstance(dated[0].value, Day) and dated[0].value.month:
            return self._day(at, dated[1], replace(dated[0].value, weekday=weekday))
        return self._day(at, end, Day(weekday=weekday))

    def _is_about_time(self, at: int) -> bool:
        before, after = self._word(at - 1), self._word(at + 1)
        return (
            _prefix_of(before, BEFORE_A_DAY) is not None or _prefix_of(after, COMING | TIMES_OF_DAY) is not None
            or after == "الموافق" or self._token(at + 1).kind in {"number", "date"}
            # "It will arrive on Monday", and not "both of them will arrive"
            or (FUTURE_VERB.fullmatch(before) is not None and not before.endswith("وا")))

    def _count(self, at: int) -> tuple[Fraction, int, bool] | None:
        """Read a number, where it ends, and if it is surely a number. 1,250 and ألف ومتين وخمسين are the same."""
        token = self._token(at)
        if token.kind == "number":
            digits = re.sub(r"[,٬،.](?=\d{3}(?!\d))", "", token.plain).replace("٫", ".")
            total, group, last, sure = Fraction(0), Fraction(digits), None, True
        else:
            prefix = _prefix_of(token.plain, NUMBERS.keys())
            if prefix is None:
                return None
            bare = token.plain[len(prefix):]
            if bare in TWO and prefix in THE:
                return None  # "both"
            total, group, last, sure = Fraction(0), Fraction(NUMBERS[bare]), NUMBERS[bare], bare not in NEED_A_UNIT
        end = at + 1
        while True:
            word, and_word = self._word(end), self._word(end).removeprefix("و")
            if word in HUNDREDS and 3 <= group <= 9:
                group, last = group * 100, 100
            elif word in THOUSANDS or word in MILLIONS:
                scale = 1000 if word in THOUSANDS else 1_000_000
                total, group, last = total + group * scale, Fraction(0), scale
            elif word in {"عشر", "عشره"} and last is not None and 1 <= last <= 9:
                group, last = group + 10, 10
            elif word == "و" and last and self._goes_on(last, self._word(end + 1)):
                group, last, end = group + NUMBERS[self._word(end + 1)], NUMBERS[self._word(end + 1)], end + 1
            elif and_word != word and last and self._goes_on(last, and_word):
                group, last = group + NUMBERS[and_word], NUMBERS[and_word]
            else:
                break
            sure, end = True, end + 1
        if self._word(end) in THANKS:
            return None
        return total + group, end, sure

    @staticmethod
    def _goes_on(last: int, word: str) -> bool:
        """If a number word can follow "and": خمسة وعشرين or مية وخمسين, and not 14 and 30."""
        value = NUMBERS.get(word)
        return value is not None and ((last <= 9 and 20 <= value <= 90) or (last >= 100 and value < min(last, 1000)))

    def _counted(self, at: int) -> tuple[Figure, int] | None:
        """A number with what it counts: 14 days, 1,250 pounds, 12 January, or the 12th."""
        if self._is_list_number(at):
            return None
        read = self._count(at)
        if read is None:
            ordinal = _look_up(self._word(at), ORDINALS)
            if ordinal is None:
                return None
            read = Fraction(ordinal), at + 1, True
        count, end, sure = read
        before = self._word(at - 1)
        month_at = end
        while self._word(month_at) in {"من", "شهر"}:
            month_at += 1
        month = _look_up(self._word(month_at), MONTH_NAMES)
        if month and count.denominator == 1:
            year, after = self._year(month_at + 1)
            return self._day(at, after, Day(int(count), month, year))
        if _prefix_of(before, {"ساعه"}) in THE or self._word(end) in TIMES_OF_DAY:
            return self._other(at - 1 if _prefix_of(before, {"ساعه"}) else at, end, "clock", count)
        if self._word(end) == "في" and self._word(end + 1) in {"الميه", "المايه", "المئه", "المائه"}:
            return self._other(at, end + 2, "percent", count)
        unit, unit_end = self._unit_after(end)
        if unit is not None:
            return self._with_unit(at, unit_end, unit, count, shared=unit_end == end)
        if before in {"egp", "le"}:
            return Figure(self._written(at - 1, end), "amount", count, count), end
        if before in {"$", "€", "£", "usd"}:
            return self._other(at - 1, end, "other money", count)
        if not sure:
            return None
        if _prefix_of(before, {"يوم"}) is not None and count.denominator == 1 and count <= 31:
            return self._day(at - 1, end, Day(day=int(count)))
        return Figure(self._written(at, end), "number", count, count), end

    def _is_list_number(self, at: int) -> bool:
        """The 2 of a line that starts with "2. "."""
        token = self._token(at)
        line = self._text.rfind("\n", 0, token.start) + 1
        following = self._word(at + 2 if self._token(at + 1).kind == "mark" else at + 1)
        return (
            token.kind == "number" and len(token.plain) <= 2 and not self._text[line:token.start].strip()
            and self._text[token.end:token.end + 2] in {". ", "- ", ") "}
            and following not in UNITS.keys() | THOUSANDS | MILLIONS | MONTH_NAMES.keys())

    def _year(self, at: int) -> tuple[int | None, int]:
        number_at = at + 1 if self._word(at) in {"سنه", "عام", "،", ","} else at
        token = self._token(number_at)
        if token.kind == "number" and re.fullmatch(r"[1١][9٩]\d\d|[2٢][0٠]\d\d", token.plain):
            return int(token.plain), number_at + 1
        return None, at

    def _unit_after(self, at: int) -> tuple[str | None, int]:
        """The unit of a number. In "3 to 5 days" both numbers are days, and then the first one ends before the "to"."""
        here = at
        while True:
            word, following = self._word(here), self._token(here + 1)
            if word in UNITS:
                # In "order 9001 on the day of ..." the word يوم starts a date.
                starts_a_date = word == "يوم" and (
                    following.kind in {"number", "date"} or _prefix_of(following.plain, WEEKDAYS.keys()) in THE)
                if starts_a_date:
                    return None, at
                return UNITS[word], at + 1 if here == at else at
            if word not in BETWEEN and not word.startswith(("ل", "و")):
                return None, at
            other = self._count(here + 1 if word in BETWEEN else here)
            if other is None:
                return None, at
            here = other[1]

    def _with_unit(self, at: int, end: int, unit: str, count: Fraction, *, shared: bool = False) -> tuple[Figure, int]:
        if unit == POUND:
            return Figure(self._written(at, end), "amount", count, count), end
        if unit not in LENGTHS:
            return self._other(at, end, unit, count)
        if self._word(end) in WORKING and not shared:
            return self._other(at, end + 1, "working day", count)
        if self._word(end) in AND_A_HALF:
            count, end = count + Fraction(1, 2), end + 1
        before = at - 1
        while self._word(before) in ABOUT:
            before -= 1
        # "From two days" means two days ago, but not in "less than two days" or "from 7 to 14 days".
        ago = self._word(before) in AGO and self._word(before - 1) not in MORE_OR_LESS and not shared
        shortest, longest = LENGTHS[unit]
        return Figure(
            self._written(at, end), "period", (count * shortest, count * longest), count, ago=ago,
            passed=_prefix_of(self._word(before), PASSED) is not None), end

    def _part(self, at: int) -> tuple[Figure, int] | None:
        """Half an hour, or half the amount. نص alone also means a text."""
        if _prefix_of(self._word(at), PARTS) is None:
            return None
        following = self._word(at + 1)
        if _prefix_of(following, UNITS.keys()) is not None or _prefix_of(following, MONEY) is not None:
            return self._other(at, at + 2, "part")
        return self._other(at, at + 1, "part") if self._word(at - 1) == "خصم" else None

    def _one_unit(self, at: int) -> tuple[Figure, int] | None:
        """A unit without a number: two days as one word, a week, this month, or some hours."""
        word, next_word = self._word(at), self._word(at + 1)
        two_of = _look_up(word, TWO_OF)
        if _prefix_of(word, {"يومي"}) is not None and next_word in WORKING:
            return self._other(at, at + 2, "working day", Fraction(2))  # alone, يومي means daily
        if two_of is not None:
            return self._with_unit(at, at + 1, two_of, Fraction(2))
        prefix = _prefix_of(word, UNITS.keys())
        unit = None if prefix is None else UNITS[word[len(prefix):]]
        if unit not in {*LENGTHS, "hour", "minute"}:
            return None
        if next_word in {"واحد", "واحده"}:
            # يوم واحد is one day, but يوم واحد وعشرين is the 21st.
            twenty_one = self._goes_on(1, self._word(at + 2).removeprefix("و"))
            return None if twenty_one else self._with_unit(at, at + 2, unit, Fraction(1))
        lead = at - 1
        while self._word(lead) in ABOUT | MORE_OR_LESS or (self._word(lead) == "من" and self._word(lead - 1) in MORE_OR_LESS):
            lead -= 1
        measured = _prefix_of(self._word(lead), HOW_LONG) is not None or (lead < at - 1 and self._word(at - 1) == "من")
        if word[len(prefix):] in SEVERAL or self._word(at - 1) in SOME:
            return self._other(at, at + 1, "some time") if measured else None
        if prefix in THE:
            around = _prefix_of(next_word, THIS) is not None or _prefix_of(self._word(at - 1), EDGES) is not None
            end = at + 2 if _prefix_of(next_word, THIS) is not None else at + 1
            return self._other(at, end, "this " + unit) if around and unit in {WEEK, MONTH, YEAR} else None
        if unit == MONTH and (_look_up(next_word, MONTH_NAMES) or self._token(at + 1).kind == "number"):
            return None
        if unit == YEAR and self._token(at + 1).kind == "number":
            return None
        if word.endswith("عام") or unit in {DAY, "hour", "minute"}:
            # عام also means general, and يوم, ساعة and دقيقة also mean "on", a watch and accurate.
            starts_a_date = unit == DAY and (
                next_word.startswith(("ال", "لل")) or next_word == "ما" or self._token(at + 1).kind in {"number", "date"}
                or next_word in WEEKDAYS or _look_up(next_word, NUMBERS) is not None)
            return self._with_unit(at, at + 1, unit, Fraction(1)) if measured and not starts_a_date else None
        return None if self._word(at - 1) in EVERY else self._with_unit(at, at + 1, unit, Fraction(1))

    def _month(self, at: int) -> tuple[Figure, int] | None:
        """A month without its day says too little to compare it with a date."""
        if _prefix_of(self._word(at), LONE_MONTHS) is None:
            return None
        return self._other(at, self._year(at + 1)[1], "month")
