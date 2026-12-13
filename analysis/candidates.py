"""Regex-кандидаты на цену в сообщениях покупателя (число + необязательная единица, числа словами)."""
import re

NUMW = (r'(?:одн\w*|два|две|три|четыр\w*|пят\w*|шест\w*|сем\w*|восем\w*|девят\w*|десят\w*|двадцат\w*|тридцат\w*'
        r'|сорок\w*|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|сот\w*|двест\w*|трист\w*|четырест\w*'
        r'|полтор\w*|пол|сотк\w*|полтинн\w*|десятк\w*|косар\w*|пару)')
UNIT = r'(?:млн\.?|миллион\w*|мильон\w*|лям\w*|тыщ\w*|тысяч\w*|тыс\.?|т\.\s?р\.?|т\.?р\.?|тр\.?|т\.?|к|k|р\.?|руб\w*\.?|₽|\$|долл\w*)'
NUM = r'\d+(?:[  .,’\']\d+)*'
PAT = re.compile(rf'(?<![\w])(?:{NUM}(?:[\s ]?{UNIT}(?![а-яё\w]))*(?:[\s ]?{UNIT}(?![а-яё\w]))?'
                 rf'|(?:{NUMW}\s?)+{UNIT}?(?![а-яё]))', re.I)


def gen(msgs, buyer_only=True):
    """Список (индекс сообщения, начало, конец, текст) для всех кандидатов."""
    out = []
    for i, m in enumerate(msgs):
        if buyer_only and m['side']:
            continue
        t = m['text']
        for g in PAT.finditer(t):
            s = g.group(0).rstrip(' ,')
            if not s or not re.search(r'\d|[а-я]', s, re.I):
                continue
            out.append((i, g.start(), g.start() + len(s), s))
            mm = re.match(NUM, s)            # вариант без единицы: "25000р" -> "25000"
            if mm and mm.group(0) != s:
                out.append((i, g.start(), g.start() + len(mm.group(0)), mm.group(0)))
    return out
