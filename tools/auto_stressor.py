#!/usr/bin/env python3
"""
Bilingual Auto-Stressor for Rozmovlyalka TTS (Russian + Ukrainian).
Zero-dependency fast morphological & dictionary-backed stress placement.

Pipeline per word:
  1. Preserve existing manual stress marks ('\\', '\\u0301', vowel+'\'') or prolonged vowels ('ааа').
  2. Respect explicit 'ё', 'ї', 'є' vowels.
  3. Keep unstressed function words (prepositions, conjunctions, particles) unstressed.
  4. Look up curated high-frequency Russian/Ukrainian conversational vocabulary.
  5. Look up compiled 94,422-word Russian database & 2,786-word Ukrainian `skfs` database (`stress_db.zlib`).
  6. Morphological stemming into the 94k dictionary (inflections preserve stem stress).
  7. Monosyllabic content words -> stress single vowel; suffix heuristics -> fallback penultimate vowel.
"""

import os
import re
import zlib
import struct
from typing import Dict, List, Optional, Tuple

VOWELS_ALL = set("аеёиоуыэюяіїєАЕЁИОУЫЭЮЯІЇЄ")
VOWELS_LOWER = set("аеёиоуыэюяіїє")

# Unstressed function words (prepositions, conjunctions, particles)
UNSTRESSED_WORDS = {
    "в", "во", "к", "ко", "с", "со", "у", "о", "об", "обо", "от", "ото",
    "до", "по", "за", "на", "не", "ни", "бы", "б", "же", "ж", "ли", "ль",
    "и", "а", "но", "да", "или", "иль", "аль", "при", "без", "под", "подо",
    "над", "надо", "про", "для", "из", "изо", "как", "уж", "ну", "то",
    "і", "із", "зі", "від", "та", "чи", "бо", "що", "як", "аж", "хай", "нехай",
}

# Hyphenated particles that do not take primary stress
HYPHEN_UNSTRESSED_PREFIX = {"по", "кое", "из", "от", "во"}
HYPHEN_UNSTRESSED_SUFFIX = {"то", "либо", "нибудь", "ка", "таки", "де", "с"}

# Unambiguous 'е' -> 'ё' restoration for common Russian conversational words
YO_RESTORE: Dict[str, str] = {
    "еще": "ещё",
    "ежик": "ёжик",
    "зеленый": "зелёный", "зеленая": "зелёная", "зеленое": "зелёное", "зеленые": "зелёные",
    "зеленом": "зелёном", "зеленого": "зелёного", "зеленому": "зелёному", "зеленым": "зелёным", "зеленую": "зелёную", "зеленой": "зелёной",
    "желтый": "жёлтый", "желтая": "жёлтая", "желтое": "жёлтое", "желтые": "жёлтые", "желтом": "жёлтом",
    "черный": "чёрный", "черная": "чёрная", "черное": "чёрное", "черные": "чёрные", "черном": "чёрном", "черного": "чёрного",
    "темный": "тёмный", "темная": "тёмная", "темное": "тёмное", "темные": "тёмные", "темном": "тёмном",
    "теплый": "тёплый", "теплая": "тёплая", "теплое": "тёплое", "теплые": "тёплые", "теплом": "тёплом",
    "веселый": "весёлый", "веселая": "весёлая", "веселое": "весёлое", "веселые": "весёлые", "весело": "ве\село",
    "тяжелый": "тяжёлый", "тяжелая": "тяжёлая", "тяжелое": "тяжёлое", "тяжелые": "тяжёлые", "тяжело": "тяжело\\",
    "дешевый": "дешёвый", "дешевая": "дешёвая", "дешевое": "дешёвое",
    "надежный": "надёжный", "надежная": "надёжная", "надежное": "надёжное",
    "самолет": "самолёт", "самолета": "самолёта", "самолете": "самолёте", "самолеты": "самолёты",
    "вертолет": "вертолёт", "вертолета": "вертолёта", "вертолете": "вертолёте",
    "причем": "причём", "ничем": "ничём", "очем": "о чём",
    "ребенок": "ребёнок", "котенок": "котёнок", "теленок": "телёнок",
    "звезды": "звёзды", "слезы": "слёзы", "береза": "берёза", "тетя": "тётя",
    "клево": "клёво", "клевый": "клёвый", "четкий": "чёткий", "четко": "чётко",
    "идет": "идёт", "пойдет": "пойдёт", "придет": "придёт", "найдет": "найдёт",
    "дает": "даёт", "живет": "живёт", "поет": "поёт", "пьет": "пьёт",
    "льет": "льёт", "бьет": "бьёт", "ждет": "ждёт", "зовет": "зовёт",
    "берет": "берёт", "несет": "несёт", "везет": "везёт", "растет": "растёт",
    "упадет": "упадёт", "поймет": "поймёт", "возьмет": "возьмёт", "начнет": "начнёт",
    "принесет": "принесёт", "пройдет": "пройдёт", "выйдет": "вы\йдет",
    "идешь": "идёшь", "пойдешь": "пойдёшь", "придешь": "придёшь", "даешь": "даёшь",
    "живешь": "живёшь", "ждешь": "ждёшь", "берешь": "берёшь", "поймешь": "поймёшь",
    "днем": "днём", "вдвоем": "вдвоём", "втроем": "втроём",
}

# High-frequency Russian words & common forms missing from exc_rus.txt (0-based vowel index)
COMMON_RU_STRESS: Dict[str, int] = {
    # Conversational, modal, adverbs
    "привет": 1, "пока": 1, "спасибо": 1, "пожалуйста": 1, "здрасте": 0,
    "здарова": 1, "давай": 1, "давайте": 1, "конечно": 1,
    "наверное": 1, "возможно": 1, "отлично": 1, "круто": 0, "супер": 0,
    "класс": 0, "классно": 0, "нормально": 1, "плохо": 0, "хорошо": 2,
    "ладно": 0, "понятно": 1, "прости": 1, "простите": 1, "извини": 2,
    "извините": 2, "можно": 0, "нужно": 0, "надо": 0, "нельзя": 1,
    "почему": 2, "зачем": 1, "откуда": 1, "куда": 1, "сюда": 1, "туда": 1,
    "всегда": 1, "никогда": 2, "иногда": 2, "сейчас": 1, "потом": 1,
    "теперь": 1, "тогда": 1, "сначала": 1, "опять": 1, "снова": 0,
    "тоже": 0, "также": 0, "очень": 0, "почти": 1, "совсем": 1,
    "вообще": 2, "просто": 0, "прямо": 0, "только": 0, "даже": 0,
    "может": 0, "будто": 0, "чтобы": 0, "потому": 2, "поэтому": 1,
    "если": 0, "хотя": 1, "неужели": 2, "разве": 0, "слушай": 0,
    "слушайте": 0, "смотри": 1, "смотрите": 1, "погоди": 2, "подожди": 2,
    "быстро": 0, "медленно": 0, "громко": 0, "тихо": 0, "вчера": 1,
    "сегодня": 1, "завтра": 0, "утром": 0, "вечером": 0, "ночью": 0,
    "оттуда": 1, "где": 0, "здесь": 0, "тут": 0, "там": 0,
    "сколько": 0, "много": 0, "мало": 0, "больше": 0, "меньше": 0,

    # Pronouns & determiners
    "меня": 1, "тебя": 1, "себя": 1, "его": 1, "ему": 1, "тебе": 1, "себе": 1,
    "мной": 0, "мною": 0, "тобой": 1, "тобою": 1, "собой": 1, "собою": 1,
    "нами": 0, "вами": 0, "ними": 0, "него": 1, "нему": 1,
    "моя": 1, "мои": 1, "моего": 2, "моему": 2, "моим": 1, "моими": 1,
    "твоя": 1, "твои": 1, "твоего": 2, "своя": 1, "свои": 1, "своего": 2,
    "наша": 0, "наше": 0, "наши": 0, "ваша": 0, "ваше": 0, "ваши": 0,
    "этот": 0, "эта": 0, "это": 0, "эти": 0, "этого": 0, "этому": 0, "этим": 0, "этих": 0,
    "такой": 1, "такая": 1, "такое": 1, "такие": 1, "такого": 1, "такому": 1, "таким": 1, "таких": 1,
    "который": 1, "которая": 1, "которое": 1, "которые": 1, "которого": 1, "которому": 1, "которым": 1, "которых": 1,
    "какой": 1, "какая": 1, "какое": 1, "какие": 1, "какого": 1, "какому": 1, "каким": 1, "каких": 1,
    "кого": 1, "кому": 1, "чего": 1, "чему": 1, "каждый": 0, "каждая": 0, "каждое": 0, "каждые": 0,
    "другой": 1, "другая": 1, "другое": 1, "другие": 1, "другого": 1, "другому": 1, "другим": 1, "других": 1,
    "сама": 1, "само": 1, "сами": 0, "всего": 1, "всему": 1, "всеми": 0,
    "никто": 1, "ничто": 1, "никого": 2, "ничего": 2, "никому": 2, "ничем": 1,
    "один": 1, "одна": 1, "одно": 1, "одни": 1, "два": 0, "две": 0,

    # Common verbs
    "была": 1, "было": 0, "были": 0, "буду": 0, "будешь": 0, "будет": 0,
    "будем": 0, "будете": 0, "будут": 0, "бывает": 1,
    "хочу": 1, "хочешь": 0, "хочет": 0, "хотим": 1, "хотите": 1, "хотят": 1,
    "хотел": 1, "хотела": 1, "хотели": 1,
    "могу": 1, "можешь": 0, "можем": 0, "можете": 0, "могут": 0,
    "могла": 1, "могли": 1,
    "знать": 0, "знаю": 0, "знаешь": 0, "знает": 0, "знаем": 0, "знаете": 0, "знают": 0,
    "знал": 0, "знала": 0, "знали": 0,
    "понимать": 2, "понимаю": 2, "понимаешь": 2, "понимает": 2, "понимаем": 2, "понимают": 2,
    "понял": 0, "поняла": 2, "поняли": 0,
    "делать": 0, "делаю": 0, "делаешь": 0, "делает": 0, "делаем": 0, "делаете": 0, "делают": 0,
    "делал": 0, "делала": 0, "делали": 0,
    "сделать": 0, "сделаю": 0, "сделаешь": 0, "сделает": 0, "сделал": 0, "сделала": 0, "сделали": 0,
    "говорить": 2, "говорю": 2, "говоришь": 2, "говорит": 2, "говорим": 2, "говорите": 2, "говорят": 2,
    "говорил": 2, "говорила": 2, "говорили": 2,
    "сказать": 1, "скажу": 1, "скажешь": 0, "скажет": 0, "скажем": 0, "скажете": 0, "скажут": 0,
    "скажи": 1, "скажите": 1, "сказал": 1, "сказала": 1, "сказали": 1,
    "думать": 0, "думаю": 0, "думаешь": 0, "думает": 0, "думаем": 0, "думают": 0, "думал": 0, "думала": 0,
    "видеть": 0, "вижу": 0, "видишь": 0, "видит": 0, "видим": 0, "видят": 0, "видел": 0, "видела": 0,
    "смотреть": 1, "смотрю": 1, "смотришь": 0, "смотрит": 0, "смотрим": 0, "смотрят": 0, "смотрел": 1,
    "слышать": 0, "слышу": 0, "слышишь": 0, "слышит": 0, "слышал": 0, "слышала": 0,
    "идти": 1, "иду": 1, "идут": 1, "шла": 0, "шли": 0,
    "пойти": 1, "пойду": 1, "пойдут": 1, "пошла": 1, "пошли": 1,
    "работать": 1, "работаю": 1, "работаешь": 1, "работает": 1, "работаем": 1, "работают": 1, "работал": 1,
    "играть": 1, "играю": 1, "играешь": 1, "играет": 1, "играем": 1, "играют": 1, "играл": 1, "играла": 1,
    "читать": 1, "читаю": 1, "читает": 1, "читают": 1, "читал": 1,
    "писать": 1, "пишу": 1, "пишешь": 0, "пишет": 0, "пишем": 0, "пишут": 0, "писал": 1,
    "любить": 1, "люблю": 1, "любишь": 0, "любит": 0, "любим": 0, "любят": 0, "любил": 1,
    "нравится": 0, "нравятся": 0, "понравилось": 1,
    "дать": 0, "дам": 0, "дашь": 0, "даст": 0, "дадим": 1, "дадут": 1, "дала": 1, "дали": 0,
    "взять": 0, "возьму": 1, "взяла": 1, "взяли": 0,
    "сидеть": 1, "сижу": 1, "сидит": 1, "сидят": 1, "сидел": 1,
    "стоять": 1, "стою": 1, "стоит": 1, "стоят": 1, "стоял": 1,
    "лежать": 1, "лежу": 1, "лежит": 1, "лежат": 1, "лежал": 1,
    "спать": 0, "сплю": 0, "спит": 1, "спят": 0, "спала": 1,
    "пить": 0, "пью": 0, "петь": 0, "пою": 1,
    "ответить": 1, "ответил": 1, "отвечать": 2, "отвечает": 2,
    "спросить": 1, "спросил": 1, "спрашивать": 0, "просить": 1, "прошу": 1, "просит": 0,
    "помочь": 1, "помог": 1, "помогла": 2, "помогать": 2, "поможет": 1, "помоги": 2,
    "включить": 1, "включи": 1, "включай": 1, "включает": 1,
    "выключить": 0, "выключи": 0, "выключай": 2,
    "скачать": 1, "скачай": 1, "скачал": 1,
    "установить": 3, "установи": 3, "установлен": 2,
    "запустить": 2, "запусти": 2, "запускай": 2, "запускает": 2,
    "перезагрузить": 4, "перезагрузи": 4,

    # Common nouns & adjectives
    "дела": 1, "дело": 0, "друзья": 1, "друзей": 1, "друзьям": 1, "друзьями": 1,
    "подруга": 1, "семья": 1, "семьи": 1, "семью": 1, "брата": 0, "братья": 0,
    "сестра": 1, "сестры": 0, "мама": 0, "мамы": 0, "маму": 0, "папа": 0, "папы": 0, "папу": 0,
    "дорога": 1, "дороги": 1, "дорогу": 1, "дома": 1, "доме": 0,
    "люди": 0, "людей": 1, "людям": 0, "людьми": 1, "человек": 2, "человека": 2, "человеку": 2,
    "дети": 0, "детей": 1, "детям": 0, "жизни": 0, "жизнью": 0,
    "звука": 0, "звуки": 0, "звуков": 0, "текста": 0, "тексты": 0,
    "бота": 0, "боты": 0, "ботов": 0, "юзербот": 2, "юзербота": 2,
    "движок": 1, "движка": 1, "движке": 1, "движку": 1,
    "голос": 0, "голоса": 2, "голосов": 2, "слово": 0, "слова": 1, "буква": 0, "буквы": 0,
    "музыка": 0, "музыку": 0, "музыки": 0, "песня": 0, "песни": 0, "песню": 0,
    "игрушка": 1, "игра": 1, "игры": 0, "играх": 0,
    "сервер": 0, "сервера": 0, "сервере": 0, "серверы": 0,
    "канал": 1, "канала": 1, "канале": 1, "каналы": 1,
    "сообщение": 2, "сообщения": 2, "картинка": 1, "картинку": 1, "картинки": 1, "картинок": 1,
    "видео": 0, "аудио": 0, "ссылка": 0, "ссылку": 0, "ссылки": 0,
    "программа": 1, "программы": 1, "компьютер": 1, "компьютера": 1, "компьютере": 1, "компьютеры": 1,
    "телефон": 2, "телефона": 2, "телефоне": 2, "интернет": 2, "интернете": 2,
    "клавиатура": 3, "мышка": 0, "экран": 1, "экрана": 1, "экране": 1,
    "окно": 1, "окна": 0, "стол": 0, "стола": 1, "стул": 0, "стула": 0,
    "утро": 0, "вечер": 0, "дня": 0, "часа": 1, "часов": 1,
    "минута": 1, "минуту": 1, "минуты": 1, "минут": 1,
    "секунда": 1, "секунду": 1, "секунды": 1, "секунд": 1,
    "неделя": 1, "неделю": 1, "недели": 1, "месяц": 0, "месяца": 0, "года": 0,
    "погода": 1, "погоды": 1, "природа": 1, "природы": 1,
    "небо": 0, "земля": 1, "земли": 1, "вода": 1, "воды": 0, "воду": 0,
    "огонь": 1, "огня": 1, "ветер": 0, "ветра": 0, "снега": 0, "дождя": 1,
    "солнце": 0, "луна": 1, "звезда": 1,
    "город": 0, "города": 2, "городе": 0, "страна": 1, "страны": 0, "улица": 0, "улице": 0,
    "магазин": 2, "школа": 0, "школе": 0, "работа": 1, "работы": 1, "работе": 1,
    "деньги": 0, "денег": 0, "деньгам": 1, "цена": 1, "цены": 0, "скидка": 0, "скидки": 0,
    "вопрос": 1, "вопросы": 1, "ответ": 1, "ответы": 1, "проблема": 1, "проблемы": 1,
    "ошибка": 1, "ошибки": 1, "успех": 1, "победа": 1, "победы": 1,
    "новый": 0, "новая": 0, "новое": 0, "новые": 0,
    "старый": 0, "старая": 0, "старое": 0, "старые": 0,
    "добрый": 0, "добрая": 0, "доброе": 0, "добрые": 0,
    "плохой": 1, "плохая": 1, "плохое": 1, "плохие": 1,
    "хороший": 1, "хорошая": 1, "хорошее": 1, "хорошие": 1,
    "большой": 1, "большая": 1, "большое": 1, "большие": 1,
    "маленький": 0, "маленькая": 0, "маленькое": 0, "маленькие": 0, "маленькой": 0,
    "длинный": 0, "короткий": 1, "быстрый": 0, "быстрая": 0, "медленный": 0,
    "громкий": 0, "громкая": 0, "тихий": 0, "тихая": 0,
    "высокий": 1, "низкий": 0, "красный": 0, "синий": 0, "белый": 0,
    "красивый": 1, "красивая": 1, "лучший": 0, "худший": 0,
    "главный": 0, "главная": 0, "важный": 0, "важная": 0, "нужный": 0, "нужная": 0,
    "простой": 1, "простая": 1, "простое": 1, "сложный": 0, "сложная": 0,
    "грустный": 0, "странный": 0, "странная": 0, "огромный": 1,
    "настоящий": 2, "следующий": 0, "последний": 1, "последняя": 1,
    "причина": 1, "ударение": 2, "ударения": 2,
}

# Common Ukrainian words (0-based vowel index)
COMMON_UA_STRESS: Dict[str, int] = {
    "привіт": 1, "будь": 0, "ласка": 0, "дякую": 0,
    "доброго": 0, "ранку": 0, "вечора": 0, "ночі": 0,
    "справи": 0, "робиш": 0, "козаче": 1, "україна": 2, "український": 2,
    "гарно": 0, "чудово": 1, "добре": 0, "погано": 1, "мова": 0, "пісня": 0,
    "світ": 0, "світе": 0, "життя": 1, "любов": 1, "воля": 0, "слава": 0,
    "героям": 1, "дніпро": 1, "реве": 1, "стогне": 0, "широкий": 1,
    "сердитий": 1, "вітер": 0, "завива": 2, "хвиля": 0, "посилання": 2,
    "користувач": 3, "повідомлення": 2, "картинка": 1, "гіфка": 0,
    "стікер": 0, "скинув": 0, "встановлена": 2, "швидкість": 0, "голос": 0,
    "працює": 1, "розмовлялька": 3, "мій": 0, "твій": 0, "свій": 0,
    "вона": 1, "воно": 1, "вони": 1, "мене": 1, "тебе": 1, "себе": 1,
    "його": 1, "її": 1, "їх": 0, "цей": 0, "ця": 0, "це": 0, "ці": 0,
    "один": 1, "одна": 1, "одне": 1, "два": 0, "три": 0, "чотири": 1,
    "багато": 1, "мало": 0, "завжди": 1, "ніколи": 1, "зараз": 0, "потім": 0,
}

# Common inflectional suffixes for Russian dictionary stem matching
INFLECTION_SUFFIXES = [
    "ироваться", "ировалась", "ировались", "ировался", "ироваться",
    "ами", "ями", "ому", "ему", "ого", "его", "ыми", "ими",
    "ться", "тся", "ешь", "ете", "ите", "ать", "ять", "ить", "еть",
    "ова", "ева", "или", "ила", "ило", "ала", "али", "ало",
    "ов", "ев", "ей", "ах", "ях", "ам", "ям", "ую", "юю",
    "ой", "ом", "ем", "ым", "им", "ая", "яя", "ое", "ее", "ые", "ие",
    "ий", "ый", "ли", "ла", "ло", "ет", "ут", "ют", "ит", "ат", "ят",
    "а", "я", "у", "ю", "е", "и", "ы", "о",
]

CANDIDATE_STEM_ENDINGS = (
    "", "а", "я", "о", "е", "и", "ы", "ь", "й",
    "ый", "ий", "ой", "ая", "яя", "ое", "ее",
    "ть", "ет", "ит", "ать", "ять", "ить",
)

# Lazily loaded compiled stress tables
_DB_LOADED = False
_RUS_STRESS: Dict[str, int] = {}
_YO_MAP: Dict[str, List[int]] = {}
_SKFS_STRESS: Dict[str, int] = {}


def _find_stress_db() -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "stress_db.zlib"),
        os.path.join(here, "..", "tools", "stress_db.zlib"),
        os.path.join(here, "voices", "stress_db.zlib"),
        r"d:\странные проекты\rozmovlyalka\tools\stress_db.zlib",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _load_stress_db():
    global _DB_LOADED, _RUS_STRESS, _YO_MAP, _SKFS_STRESS
    if _DB_LOADED:
        return
    _DB_LOADED = True

    db_path = _find_stress_db()
    if db_path:
        try:
            with open(db_path, "rb") as f:
                raw = zlib.decompress(f.read()).decode("utf-8")
            for line in raw.splitlines():
                parts = line.split("\t")
                if len(parts) != 3:
                    continue
                tag, word, val = parts
                if tag == "R":
                    _RUS_STRESS[word] = int(val)
                elif tag == "Y":
                    _YO_MAP[word] = [int(x) for x in val.split(",") if x.isdigit()]
                elif tag == "U":
                    _SKFS_STRESS[word] = int(val)
            return
        except Exception:
            pass

    # Fallback: read skfs directly if original folder exists nearby
    here = os.path.dirname(os.path.abspath(__file__))
    skfs_dir = os.path.join(here, "..", "original", "skfs")
    if os.path.exists(os.path.join(skfs_dir, "skf")):
        try:
            with open(os.path.join(skfs_dir, "skf"), "rb") as f:
                skf = f.read()
            with open(os.path.join(skfs_dir, "wif"), "rb") as f:
                rw = f.read()
                wif = struct.unpack(f"<{len(rw)//4}i", rw)
            with open(os.path.join(skfs_dir, "wlf"), "rb") as f:
                wlf = list(f.read())
            for i in range(len(wif)):
                txt = skf[wif[i] : wif[i] + wlf[i]].decode("cp1251", errors="replace")
                if txt and txt[-1].isdigit():
                    _SKFS_STRESS[txt[:-1].lower()] = int(txt[-1])
        except Exception:
            pass


def _count_vowels(word: str) -> int:
    return sum(1 for c in word if c in VOWELS_ALL)


def _has_manual_stress(word: str) -> bool:
    """Checks if user already placed stress ('\\', '\\u0301', or vowel+'\'') or prolonged a vowel."""
    if "\\" in word or "\u0301" in word:
        return True
    for i, ch in enumerate(word):
        if ch == "'" and i > 0 and word[i - 1] in VOWELS_ALL:
            return True
    # Check 3+ identical consecutive vowels ('привееет', 'ааааа')
    run = 1
    for i in range(1, len(word)):
        if word[i].lower() == word[i - 1].lower() and word[i] in VOWELS_ALL:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    return False


def _insert_stress_at_vowel(word: str, vowel_idx: int) -> str:
    """Inserts '\\' immediately after the vowel at 0-based index vowel_idx."""
    if vowel_idx is None or vowel_idx < 0:
        return word
    v_count = 0
    for idx, ch in enumerate(word):
        if ch in VOWELS_ALL:
            if v_count == vowel_idx:
                return word[: idx + 1] + "\\" + word[idx + 1 :]
            v_count += 1
    return word


def _restore_yo(word: str) -> str:
    """Restores 'ё' where unambiguous while preserving original capitalization."""
    wl = word.lower()
    target = YO_RESTORE.get(wl)
    if target:
        if "\\" in target:
            # Special pre-stressed override (e.g. 'выйдет' -> 'вы\йдет')
            return target
        out = []
        for orig_c, rep_c in zip(word, target):
            out.append(rep_c.upper() if orig_c.isupper() else rep_c)
        return "".join(out)

    _load_stress_db()
    if wl in _YO_MAP:
        chars = list(word)
        for idx in _YO_MAP[wl]:
            if 0 <= idx < len(chars) and chars[idx].lower() == "е":
                chars[idx] = "Ё" if chars[idx].isupper() else "ё"
        return "".join(chars)

    return word


def _heuristic_russian_stress(wl: str, vowel_count: int) -> int:
    """Morphological suffix rules + penultimate fallback for unknown Russian words."""
    # Strong fixed-stress suffix patterns
    m = re.search(r"ирова(ть|ться|л|ла|ло|ли|н|на|но|ны|ть|ет|ют|ю|ешь|ем|ете|я)$", wl)
    if m:
        pos_i = wl.rfind("ирова")
        return _count_vowels(wl[:pos_i])

    # -ение / -ание / -яние (with >= 3 vowels, e.g. решение, описание)
    if vowel_count >= 3:
        m_nie = re.search(r"([еая])ни[еяюй]$", wl)
        if m_nie:
            return _count_vowels(wl[: m_nie.start()])

    # Fixed scientific/loan suffixes
    for pat in (r"и(зм|ст)[ауеоы]?[вмх]?$", r"ическ[иаоуе][йяеюхм]?$", r"атор[ауеыовмх]*$", r"олог[ауеиовмх]*$"):
        m_suf = re.search(pat, wl)
        if m_suf:
            return _count_vowels(wl[: m_suf.start()])

    # -ота in >= 3 syllables (красота, доброта)
    if vowel_count >= 3 and re.search(r"от[аыеу]$", wl):
        return vowel_count - 1

    # Reflexive verbs ending -аться / -яться / -иться (without вы- or -ивать)
    if vowel_count >= 3 and not wl.startswith("вы") and not re.search(r"[иы]ва(ть|ться)$", wl):
        if re.search(r"[ая]ться$", wl):
            return vowel_count - 2 if wl.endswith("ться") else vowel_count - 1

    # Penultimate vowel is statistically the strongest Russian default for >=2 syllable words
    if vowel_count >= 2:
        return vowel_count - 2
    return 0


def _resolve_single_word(word: str, phrase_is_ukrainian: bool = False) -> str:
    """Applies stress placement to a single Cyrillic token."""
    if not word or not any(c in VOWELS_ALL for c in word):
        return word

    if _has_manual_stress(word):
        return word

    # Restore unambiguous 'ё' first
    word = _restore_yo(word)
    wl = word.lower()

    if wl in UNSTRESSED_WORDS:
        return word

    # Explicit 'ё', 'ї', 'є' already uniquely define syllable stress
    for ch in ("ё", "ї", "є"):
        if ch in wl:
            pos = wl.rfind(ch)
            v_idx = _count_vowels(wl[: pos + 1]) - 1
            return _insert_stress_at_vowel(word, v_idx)

    _load_stress_db()

    v_total = _count_vowels(wl)
    is_ukrainian = phrase_is_ukrainian or any(c in wl for c in "іїєґ")

    # 1. Ukrainian path (when word or sentence contains Ukrainian letters)
    if is_ukrainian:
        if wl in COMMON_UA_STRESS:
            return _insert_stress_at_vowel(word, COMMON_UA_STRESS[wl])
        if wl in _SKFS_STRESS:
            syl = _SKFS_STRESS[wl]
            return word if syl == 0 else _insert_stress_at_vowel(word, syl - 1)
        if any(c in wl for c in "іїєґ"):
            if v_total == 1:
                return _insert_stress_at_vowel(word, 0)
            return _insert_stress_at_vowel(word, max(0, v_total - 2))

    # 2. High-frequency Russian conversational lookup
    if wl in COMMON_RU_STRESS:
        return _insert_stress_at_vowel(word, COMMON_RU_STRESS[wl])

    # 3. 94,422-word Russian dictionary exact lookup
    if wl in _RUS_STRESS:
        return _insert_stress_at_vowel(word, _RUS_STRESS[wl])

    # 4. Monosyllabic content words (not in UNSTRESSED_WORDS)
    if v_total == 1:
        return _insert_stress_at_vowel(word, 0)

    # 5. Morphological stemming into 94k Russian dictionary
    for suf in INFLECTION_SUFFIXES:
        if wl.endswith(suf) and len(wl) - len(suf) >= 3:
            stem = wl[: len(wl) - len(suf)]
            stem_vowels = _count_vowels(stem)
            if stem_vowels < 1:
                continue
            for end in CANDIDATE_STEM_ENDINGS:
                cand = stem + end
                donor_idx = None
                if cand in COMMON_RU_STRESS:
                    donor_idx = COMMON_RU_STRESS[cand]
                elif cand in _RUS_STRESS:
                    donor_idx = _RUS_STRESS[cand]
                if donor_idx is not None:
                    if donor_idx < stem_vowels:
                        return _insert_stress_at_vowel(word, donor_idx)
                    # Stress fell on donor ending -> map cleanly within bounds
                    return _insert_stress_at_vowel(word, min(donor_idx, v_total - 1))

    # 6. Ukrainian skfs fallback if shared word exists there
    if wl in _SKFS_STRESS:
        syl = _SKFS_STRESS[wl]
        return word if syl == 0 else _insert_stress_at_vowel(word, syl - 1)

    # 7. Morphological heuristics + penultimate fallback
    heur_idx = _heuristic_russian_stress(wl, v_total)
    return _insert_stress_at_vowel(word, heur_idx)


def apply_auto_stress(text: str) -> str:
    """
    Automatically places Rozmovlyalka stress marks ('\\') on Russian and Ukrainian words
    that do not already contain manual stress or prolonged vowels.
    """
    if not text:
        return ""

    # Tokenize words (including internal apostrophes, hyphens, and manual stress markers)
    token_pattern = re.compile(r"[а-яА-ЯёЁіІїЇєЄґҐa-zA-Z'\\́]+(?:-[а-яА-ЯёЁіІїЇєЄґҐa-zA-Z'\\́]+)*")
    phrase_is_ukrainian = bool(re.search(r"[іїєґІЇЄҐ]", text))

    def _replace_token(m: re.Match) -> str:
        tok = m.group(0)
        # Skip Latin words
        if re.search(r"[a-zA-Z]", tok):
            return tok

        if "-" in tok:
            parts = tok.split("-")
            res_parts = []
            for idx, part in enumerate(parts):
                pl = part.lower()
                if idx == 0 and len(parts) > 1 and pl in HYPHEN_UNSTRESSED_PREFIX:
                    res_parts.append(part)
                elif idx > 0 and pl in HYPHEN_UNSTRESSED_SUFFIX:
                    res_parts.append(part)
                else:
                    res_parts.append(_resolve_single_word(part, phrase_is_ukrainian=phrase_is_ukrainian))
            return "-".join(res_parts)

        return _resolve_single_word(tok, phrase_is_ukrainian=phrase_is_ukrainian)

    return token_pattern.sub(_replace_token, text)


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    samples = [
        "Привет! Как твои дела? Спасибо большое, все хорошо!",
        "Маленькой программе нужны новые компьютеры и серверы.",
        "Семья и друзья поехали на зеленом самолете в город.",
        "Двигатель продолжает программировать решение задачи.",
        "Я люблю этот голос, он работает просто супер по-русски!",
        "Привіт, козаче! Як твої справи? Дякую за допомогу!",
        "Это ручное ударе\\ние, а это крик ураааааа!",
    ]
    for s in samples:
        print("IN: ", s)
        print("OUT:", apply_auto_stress(s))
        print()
