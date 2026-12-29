#!/usr/bin/env python3
"""
Rozmovlyalka Text Normalizer.
Translates numbers, currencies, dates, times, ordinals, percentages, math symbols,
and Latin / English text into Russian phonetic representations with stress marks
suitable for Rozmovlyalka diphone synthesis.

Zero heavy external dependencies (uses standard re, os, sys).
"""

import os
import re
import sys

# -----------------------------------------------------------------------------
# 1. Russian Number Expander (Stressed)
# -----------------------------------------------------------------------------
UNITS_MASC = ['', 'оди\\н', 'два\\', 'три\\', 'четы\\ре', 'пя\\ть', 'ше\\сть', 'се\\мь', 'во\\семь', 'де\\вять']
UNITS_FEM  = ['', 'одна\\', 'две\\', 'три\\', 'четы\\ре', 'пя\\ть', 'ше\\сть', 'се\\мь', 'во\\семь', 'де\\вять']
TEENS = [
    'де\\сять', 'оди\\ннадцать', 'двена\\дцать', 'трина\\дцать', 'четы\\рнадцать',
    'пятна\\дцать', 'шестна\\дцать', 'семна\\дцать', 'восемна\\дцать', 'девятна\\дцать'
]
TENS = [
    '', '', 'два\\дцать', 'три\\дцать', 'со\\рок', 'пятьдеся\\т',
    'шестьдеся\\т', 'семьдеся\\т', 'восемьдеся\\т', 'девяно\\сто'
]
HUNDREDS = [
    '', 'сто\\', 'две\\сти', 'три\\ста', 'четы\\реста', 'пятьсо\\т',
    'шестьсо\\т', 'семьсо\\т', 'восемьсо\\т', 'девятьсо\\т'
]

ORDINALS_LAST = {
    1: 'пе\\рвый', 2: 'второ\\й', 3: 'тре\\тий', 4: 'четвёртый', 5: 'пя\\тый',
    6: 'шесто\\й', 7: 'седьмо\\й', 8: 'восьмо\\й', 9: 'девя\\тый', 10: 'деся\\тый',
    11: 'оди\\ннадцатый', 12: 'двена\\дцатый', 13: 'трина\\дцатый', 14: 'четы\\рнадцатый',
    15: 'пятна\\дцатый', 16: 'шестна\\дцатый', 17: 'семна\\дцатый', 18: 'восемна\\дцатый',
    19: 'девятна\\дцатый', 20: 'двадца\\тый', 30: 'тридца\\тый', 40: 'сороково\\й',
    50: 'пятидеся\\тый', 60: 'шестидеся\\тый', 70: 'семидеся\\тый', 80: 'восьмидеся\\тый',
    90: 'девяно\\стый', 100: 'со\\тый', 200: 'двухсо\\тый', 300: 'трехсо\\тый',
    400: 'четырехсо\\тый', 500: 'пятисо\\тый', 1000: 'ты\\сячный', 1000000: 'миллио\\нный',
}

def plural_form(n: int, f1: str, f2: str, f5: str) -> str:
    """Selects Russian plural form for count n."""
    n = abs(n) % 100
    n1 = n % 10
    if 10 < n < 20:
        return f5
    if 1 < n1 < 5:
        return f2
    if n1 == 1:
        return f1
    return f5

def _convert_triplet(n: int, is_fem: bool = False) -> str:
    parts = []
    h = n // 100
    t = (n % 100) // 10
    u = n % 10

    if h > 0:
        parts.append(HUNDREDS[h])
    if t == 1:
        parts.append(TEENS[u])
    else:
        if t > 1:
            parts.append(TENS[t])
        if u > 0:
            units = UNITS_FEM if is_fem else UNITS_MASC
            parts.append(units[u])
    return " ".join(parts)

def int_to_words(n: int) -> str:
    """Converts integer into Russian words with stress marks."""
    if n == 0:
        return "но\\ль"
    is_neg = n < 0
    n = abs(n)

    orders = [
        (10**12, "триллио\\н", "триллио\\на", "триллио\\нов", False),
        (10**9,  "миллиа\\рд", "миллиа\\рда", "миллиа\\рдов", False),
        (10**6,  "миллио\\н",  "миллио\\на",  "миллио\\нов",  False),
        (10**3,  "ты\\сяча",   "ты\\сячи",   "ты\\сяч",     True),
        (1,      "",           "",           "",            False),
    ]

    parts = []
    if is_neg:
        parts.append("ми\\нус")

    rem = n
    for divisor, f1, f2, f5, is_fem in orders:
        triplet = rem // divisor
        rem %= divisor
        if triplet > 0:
            words = _convert_triplet(triplet, is_fem=is_fem)
            if words:
                parts.append(words)
            if f1:
                parts.append(plural_form(triplet, f1, f2, f5))

    return " ".join(parts)

def ordinal_to_words(n: int) -> str:
    """Converts integer to ordinal form (первый, двадцать шестой...)."""
    if n in ORDINALS_LAST:
        return ORDINALS_LAST[n]

    head = (n // 10) * 10
    tail = n % 10
    if tail == 0:
        head = (n // 100) * 100
        tail = n % 100
        if tail in ORDINALS_LAST:
            if head > 0:
                return f"{int_to_words(head)} {ORDINALS_LAST[tail]}"
            return ORDINALS_LAST[tail]
        return int_to_words(n)

    if tail in ORDINALS_LAST:
        return f"{int_to_words(head)} {ORDINALS_LAST[tail]}"

    return int_to_words(n)

# -----------------------------------------------------------------------------
# 2. Latin / English Pronunciation Dictionary + Phonetic Fallback
# -----------------------------------------------------------------------------
LATIN_LETTERS = {
    'a': 'э\\й', 'b': 'би\\', 'c': 'си\\', 'd': 'ди\\', 'e': 'и\\',
    'f': 'э\\ф', 'g': 'джи\\', 'h': 'э\\йч', 'i': 'а\\й', 'j': 'дже\\й',
    'k': 'ке\\й', 'l': 'э\\ль', 'm': 'э\\м', 'n': 'э\\н', 'o': 'о\\у',
    'p': 'пи\\', 'q': 'кью\\', 'r': 'а\\р', 's': 'э\\с', 't': 'ти\\',
    'u': 'ю\\', 'v': 'ви\\', 'w': 'да\\бл ю\\', 'x': 'и\\кс', 'y': 'ва\\й',
    'z': 'зе\\т'
}

COMMON_TECH_WORDS = {
    # Platforms & services
    'discord': 'диско\\рд',
    'youtube': 'юту\\б',
    'google': 'гу\\гл',
    'twitch': 'тви\\ч',
    'steam': 'сти\\м',
    'telegram': 'телегра\\м',
    'vk': 'вэ ка\\',
    'roblox': 'ро\\блокс',
    'minecraft': 'майнкра\\фт',
    'dota': 'до\\та',
    'cs': 'кээ\\с',
    'csgo': 'кс го\\',
    'samp': 'са\\мп',
    'gta': 'гэ тэ а\\',

    # Tech & hardware
    'bot': 'бо\\т',
    'userbot': 'ю\\зербот',
    'online': 'онла\\йн',
    'offline': 'офла\\йн',
    'chat': 'ча\\т',
    'admin': 'адми\\н',
    'vip': 'ви ай пи\\',
    'fps': 'эф пи э\\с',
    'ping': 'пи\\нг',
    'cpu': 'си пи ю\\',
    'gpu': 'джи пи ю\\',
    'ram': 'ра\\м',
    'pc': 'пи си\\',
    'id': 'ай ди\\',
    'ip': 'ай пи\\',
    'ai': 'эй а\\й',
    'usb': 'ю эс би\\',
    'link': 'ли\\нк',
    'stream': 'стри\\м',
    'server': 'се\\рвер',
    'voice': 'во\\йс',
    'user': 'ю\\зер',
    'game': 'ге\\йм',
    'music': 'мью\\зик',
    'video': 'ви\\део',
    'windows': 'ви\\ндовс',
    'linux': 'ли\\нукс',
    'python': 'па\\йтон',
    'java': 'джа\\ва',
    'wav': 'ва\\в',
    'mp3': 'эм пэ три\\',
    'dll': 'дэ эл э\\ль',
    'exe': 'экзе\\шник',
    'vpn': 'вэ пэ э\\н',
    'wifi': 'вай фа\\й',
    'wi-fi': 'вай фа\\й',
    'bluetooth': 'блюту\\с',
    'sdk': 'эс дэ ка\\',
    'api': 'а пи а\\й',
    'url': 'урл',
    'html': 'эйч ти эм э\\ль',
    'css': 'си эс э\\с',
    'tts': 'тэ тэ э\\с',

    # Gaming & Discord slang
    'lol': 'ло\\л',
    'gg': 'джи джи\\',
    'wp': 'вэ пэ\\',
    'gl': 'джи э\\ль',
    'hf': 'эйч э\\ф',
    'ez': 'и\\зи',
    'afk': 'а фэ ка\\',
    'brb': 'би эр би\\',
    'idk': 'ай ди ке\\й',
    'thx': 'сэ\\нкс',
    'pls': 'пли\\з',
    'plz': 'пли\\з',
    'dm': 'ди э\\м',
    'pm': 'пи э\\м',
    'bro': 'бро\\',
    'ok': 'оке\\й',
    'okay': 'оке\\й',
    'yes': 'йе\\с',
    'no': 'но\\у',
    'hi': 'ха\\й',
    'hey': 'хе\\й',
    'bye': 'ба\\й',
    'wtf': 'ва\\т зе фа\\к',
    'omg': 'о эм джи\\',
    'xd': 'икс дэ\\',
    'rip': 'ри\\п',
    'lvl': 'ле\\вел',
    'hp': 'хэ пэ\\',
    'mp': 'эм пэ\\',
    'xp': 'икс пи\\',
    'dps': 'дэ пэ э\\с',
    'rep': 'ре\\п',
    'fake': 'фе\\йк',
    'pro': 'про\\',
    'noob': 'ну\\б',
    'nub': 'ну\\б',
    'skill': 'ски\\л',
    'skill issue': 'ски\\л и\\шью',
    'drop': 'дро\\п',
    'loot': 'лу\\т',
    'craft': 'кра\\фт',
    'nice': 'на\\йс',
    'cool': 'ку\\л',
    'wow': 'ва\\у',
    'ms': 'миллисеку\\нд',
    'sec': 'секу\\нд',
    'min': 'мину\\т',
    'mb': 'мегаба\\йт',
    'gb': 'гигаба\\йт',
    'tb': 'тераба\\йт',
    'kb': 'килоба\\йт',
    'ghz': 'гигаге\\рц',
    'mhz': 'мегаге\\рц',
    'hz': 'ге\\рц',
    'win': 'ви\\н',
    'lose': 'лу\\з',
    'toxic': 'то\\ксик',
    'ban': 'ба\\н',
    'kick': 'ки\\к',
    'mute': 'мью\\т',
    'report': 'репо\\рт',
    'unban': 'разба\\н',
    'clutch': 'кла\\тч',
    'ace': 'э\\йс',
    'smurf': 'сме\\рф',

    # Hardware & product suffixes
    'iphone': 'айфо\\н',
    'max': 'ма\\кс',
    'mini': 'ми\\ни',
    'ultra': 'у\\льтра',
    'lite': 'ла\\йт',
    'plus': 'плю\\с',
    'super': 'су\\пер',
    'mega': 'ме\\га',
}

ALPHANUM_TECH_WORDS = {
    '24/7': 'два\\дцать четы\\ре на се\\мь',
    '1080p': 'ты\\сяча во\\семьдесят пи\\',
    '720p': 'семьсо\\т два\\дцать пи\\',
    'dota2': 'до\\та два\\',
    'mp3': 'эм пэ три\\',
    'mp4': 'эм пэ четы\\ре',
    'cs2': 'кээ\\с два\\',
    '3d': 'три дэ\\',
    '2d': 'два дэ\\',
    '4k': 'четы\\ре ка\\',
    '8k': 'во\\семь ка\\',
    '5g': 'пя\\ть джи\\',
    '4g': 'четы\\ре джи\\',
    '3g': 'три джи\\',
    'x64': 'икс шестьдеся\\т четы\\ре',
    'x86': 'икс во\\семьдесят ше\\сть',
}

_EUT_DICT = None

def load_eut_dict(path: str = None) -> dict:
    """Loads Rozmovlyalka 105,000 word English pronunciation dictionary."""
    global _EUT_DICT
    if _EUT_DICT is not None:
        return _EUT_DICT

    candidate_paths = [
        path,
        os.path.join(os.path.dirname(__file__), 'EUtDic.txt'),
        os.path.join(os.path.dirname(__file__), '..', 'original', 'EUtDic.txt'),
        os.path.join(os.path.dirname(__file__), 'voices', 'EUtDic.txt'),
        r"d:\странные проекты\rozmovlyalka\original\EUtDic.txt",
        r"D:\backup\Розмовлялька\EUtDic.txt",
    ]
    _EUT_DICT = {}
    for p in candidate_paths:
        if p and os.path.exists(p):
            try:
                with open(p, 'r', encoding='cp1251', errors='replace') as f:
                    for line in f:
                        parts = line.strip().split(maxsplit=1)
                        if len(parts) == 2:
                            w, pr = parts
                            wl = w.lower()
                            if wl not in _EUT_DICT:
                                _EUT_DICT[wl] = pr
                break
            except Exception:
                pass
    return _EUT_DICT

def transliterate_latin(word: str) -> str:
    """Rule-based English phonetic transliterator fallback."""
    w = word.lower()
    rules = [
        ('tion', 'шен'), ('sion', 'жен'), ('ough', 'о'),
        ('ight', 'айт'), ('tch', 'ч'), ('sch', 'ш'),
        ('th', 'т'), ('sh', 'ш'), ('ch', 'ч'), ('ph', 'ф'),
        ('ck', 'к'), ('ee', 'и'), ('oo', 'у'), ('ea', 'и'),
        ('ai', 'эй'), ('ay', 'эй'), ('ey', 'ей'), ('oi', 'ой'),
        ('oy', 'ой'), ('qu', 'кв'), ('wh', 'в'), ('wr', 'р'),
        ('kn', 'н'), ('gu', 'г'),
    ]
    for pattern, rep in rules:
        w = w.replace(pattern, rep)

    w = re.sub(r'c([eiy])', r'с\1', w)
    w = re.sub(r'g([eiy])', r'дж\1', w)

    # Silent trailing 'e' in words like code, node, vibe, meme, make (len >= 4)
    if len(w) >= 4 and w.endswith('e') and w[-2] in 'bcdfghjkmnpqrstvwxzбвгджзклмнпрстфхцчш':
        w = w[:-1]

    single_map = {
        'a': 'а', 'b': 'б', 'c': 'к', 'd': 'д', 'e': 'е',
        'f': 'ф', 'g': 'г', 'h': 'х', 'i': 'и', 'j': 'дж',
        'k': 'к', 'l': 'л', 'm': 'м', 'n': 'н', 'o': 'о',
        'p': 'п', 'q': 'к', 'r': 'р', 's': 'с', 't': 'т',
        'u': 'у', 'v': 'в', 'w': 'в', 'x': 'кс', 'y': 'и',
        'z': 'з'
    }
    res = [single_map.get(ch, ch) for ch in w]
    return "".join(res)

def latin_word_to_speech(word: str) -> str:
    """Translates single English/Latin token into Russian speech."""
    wl = word.lower()
    eut = load_eut_dict()

    if wl in COMMON_TECH_WORDS:
        return COMMON_TECH_WORDS[wl]

    # All-caps acronyms like VIP, PC, FPS, USB
    if word.isupper() and 1 < len(word) <= 5:
        return " ".join([LATIN_LETTERS.get(c.lower(), c) for c in word])

    # Single letter
    if len(word) == 1 and wl in LATIN_LETTERS:
        return LATIN_LETTERS[wl]

    # Rozmovlyalka 105k EUtDic lookup
    if wl in eut:
        return eut[wl]

    # Fallback rule-based transliterator
    return transliterate_latin(word)

# -----------------------------------------------------------------------------
# 3. Comprehensive Text Normalizer
# -----------------------------------------------------------------------------
def normalize_text_for_speech(text: str) -> str:
    """
    Expands numbers, currencies, times, dates, percentages, math symbols,
    and Latin words into phonetic Russian text with stress marks.
    """
    if not text:
        return ""

    # 0. Explicit alphanumeric & special tech tokens (24/7, MP3, 3D, 5G, 1080p, C++)
    text = re.sub(r'(?<!\w)c\+\+(?!\w)', 'си плю\\с плю\\с', text, flags=re.IGNORECASE)
    alphanum_pattern = r'\b(' + '|'.join(re.escape(k) for k in ALPHANUM_TECH_WORDS.keys()) + r')\b'
    text = re.sub(alphanum_pattern, lambda m: ALPHANUM_TECH_WORDS[m.group(0).lower()], text, flags=re.IGNORECASE)

    def get_currency_name(val_int: int, sym: str, is_decimal: bool = False) -> str:
        sym = sym.rstrip('.').lower()
        if sym in ('$', 'долл', 'долларов'):
            return "до\\ллара" if is_decimal else plural_form(val_int, "до\\ллар", "до\\ллара", "до\\лларов")
        elif sym in ('€', 'евро'):
            return "е\\вро"
        elif sym in ('₽', 'руб', 'рублей'):
            return "рубля\\" if is_decimal else plural_form(val_int, "ру\\бль", "рубля\\", "рубле\\й")
        elif sym in ('₴', 'грн', 'гривен'):
            return "гри\\вны" if is_decimal else plural_form(val_int, "гри\\вна", "гри\\вны", "гри\\вен")
        return ""

    # 1. Decimal currencies: $19.99, 3.14 руб, 10,50 грн, 5.00€
    def replace_decimal_currency_after(m):
        i_val = int(m.group(1))
        f_val = int(m.group(2))
        sym = m.group(3).strip()
        cur = get_currency_name(i_val, sym, is_decimal=True)
        return f"{int_to_words(i_val)} то\\чка {int_to_words(f_val)} {cur}".strip()

    def replace_decimal_currency_before(m):
        sym = m.group(1).strip()
        i_val = int(m.group(2))
        f_val = int(m.group(3))
        cur = get_currency_name(i_val, sym, is_decimal=True)
        return f"{int_to_words(i_val)} то\\чка {int_to_words(f_val)} {cur}".strip()

    text = re.sub(r'(\d+)[.,](\d+)\s*([$€₽₴]|руб\.?|рублей|долл\.?|долларов|грн\.?|гривен)\b', replace_decimal_currency_after, text, flags=re.IGNORECASE)
    text = re.sub(r'([$€₽₴])\s*(\d+)[.,](\d+)', replace_decimal_currency_before, text)

    # 2. General Decimals: 3.14 or 3,14
    def replace_decimals(m):
        int_part = int(m.group(1))
        frac_part = int(m.group(2))
        return f"{int_to_words(int_part)} то\\чка {int_to_words(frac_part)}"

    text = re.sub(r'\b(\d+)[.,](\d+)\b', replace_decimals, text)

    # 3. Simple Currency (integers): $100 / 100$, 100 руб, 50€
    def replace_currency_before(m):
        sym = m.group(1).strip()
        val = int(m.group(2))
        cur = get_currency_name(val, sym)
        return f"{int_to_words(val)} {cur}".strip()

    def replace_currency_after(m):
        val = int(m.group(1))
        sym = m.group(2).strip()
        cur = get_currency_name(val, sym)
        return f"{int_to_words(val)} {cur}".strip()

    text = re.sub(r'([$€₽₴])\s*(\d+)', replace_currency_before, text)
    text = re.sub(r'(\d+)\s*([$€₽₴]|руб\.?|рублей|долл\.?|долларов|грн\.?|гривен)\b', replace_currency_after, text, flags=re.IGNORECASE)

    # 4. Percentage: 50%
    def replace_percent(m):
        val = int(m.group(1))
        p_word = plural_form(val, "проце\\нт", "проце\\нта", "проце\\нтов")
        return f"{int_to_words(val)} {p_word}"

    text = re.sub(r'(\d+)\s*%', replace_percent, text)

    # 5. Time format: 14:30, 12:05, 14:00
    def replace_time(m):
        h = int(m.group(1))
        mi = int(m.group(2))
        h_str = int_to_words(h)
        if mi == 0:
            mi_str = "но\\ль но\\ль"
        elif 0 < mi < 10:
            mi_str = f"но\\ль {int_to_words(mi)}"
        else:
            mi_str = int_to_words(mi)
        return f"{h_str} {mi_str}"

    text = re.sub(r'\b([01]?\d|2[0-3]):([0-5]\d)\b', replace_time, text)

    # 5.1 Game score or ratio: 2:1, 16:9, 3:0
    def replace_ratio(m):
        v1 = int(m.group(1))
        v2 = int(m.group(2))
        return f"{int_to_words(v1)} {int_to_words(v2)}"

    text = re.sub(r'\b(\d+):(\d+)\b', replace_ratio, text)

    # 6. Ordinal numbers with suffix: 1-й, 2-го, 2026-й
    def replace_ordinal_suffix(m):
        val = int(m.group(1))
        return ordinal_to_words(val)

    text = re.sub(r'\b(\d+)-(?:й|я|е|го|му|м|ом|ем|х)\b', replace_ordinal_suffix, text)

    # 7. Year pattern: 2026 год / 2026 года
    def replace_year(m):
        val = int(m.group(1))
        suffix = m.group(2)
        ord_val = ordinal_to_words(val)
        return f"{ord_val} {suffix}"

    text = re.sub(r'\b(\d{4})\s*(год[ауе]?)\b', replace_year, text)

    # 8. Negative integers: -50, -5
    def replace_negative(m):
        val = int(m.group(1))
        return f"ми\\нус {int_to_words(val)}"

    text = re.sub(r'(?<!\w)-(\d+)\b', replace_negative, text)

    # 9. Simple math symbols between numbers or words
    text = re.sub(r'(?<=\S)\s*\+\s*(?=\S)', ' плю\\с ', text)
    text = re.sub(r'(?<=\S)\s*=\s*(?=\S)', ' равно\\ ', text)
    text = re.sub(r'(?<=\d)\s*\*\s*(?=\d)', ' умно\\жить на ', text)
    text = re.sub(r'(?<=\d)\s*/\s*(?=\d)', ' раздели\\ть на ', text)

    # 9.5 Split glued alphanumeric tokens like Windows11, 100px, iPhone15
    text = re.sub(r'(?<=\d)(?=[a-zA-Zа-яА-ЯёЁ])|(?<=[a-zA-Zа-яА-ЯёЁ])(?=\d)', ' ', text)

    # 10. Remaining standalone integers: 42, 1000
    def replace_integers(m):
        val = int(m.group(1))
        return int_to_words(val)

    text = re.sub(r'\b(\d+)\b', replace_integers, text)

    # 11. Latin words and acronyms: Discord, YouTube, VIP, PC, hello, world
    def replace_latin(m):
        raw_word = m.group(0)
        return latin_word_to_speech(raw_word)

    text = re.sub(r'[a-zA-Z]+', replace_latin, text)

    return text

if __name__ == '__main__':
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    test_cases = [
        "У меня 25 яблок и $100 в кармане.",
        "Встретимся в 14:30 на сервере Discord!",
        "На моем PC игра идет в 60 FPS при пинге 15.",
        "2026 год, пирог стоит 3.14 руб, скидка 50%.",
        "Hello world, I love Python and YouTube!",
        "Он занял 1-й уровень и получил статус VIP.",
        "аааааааааа, это было круто на все 100%!",
        "2 + 2 = 4, температура за бортом -15 градусов в 12:05.",
        "gg bro, ez win, go next в voice!",
    ]
    print("Normalizer test output:\n")
    for tc in test_cases:
        res = normalize_text_for_speech(tc)
        print(f"IN:  {tc}")
        print(f"OUT: {res}\n")
