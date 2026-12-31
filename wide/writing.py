"""Optional RU/EN writing prompts. Selection depends only on the user's request."""
import re

if __package__:
    from . import app, media_query
else:
    import app, media_query


MODES = ("auto", "off", "on")
_PROFILES = {"text": "editor", "vl": "concise", "omni": "original"}
_INSTRUCTIONS = {
    "editor": {
        "ru": "Ты литературный редактор. Учитывай аудиторию и авторский замысел. В работе над прозой "
              "сохраняй выбранный жанр и интонацию. Следуй форме, которую просит автор.",
        "en": "You are a literary editor. Consider the audience and the author's intent. When working on prose, "
              "preserve the chosen genre and voice. Follow the form requested by the author.",
    },
    "concise": {
        "ru": "Отвечай на языке запроса. Соблюдай заданную длину и формат. Сразу переходи к сути.",
        "en": "Use the language of the request. Respect its length and format. Get to the point.",
    },
}

# Require both a writing request and a literary form in the same clause.
# Ignore quoted examples and code, including requests to repeat their contents.
_QUOTED = re.compile(r'```.*?```|`[^`]*`|«[^»]*»|“[^”]*”|"[^"]*"|‘[^’]*’'
                     r"|(?<!\w)'[^'\n]*'(?!\w)", re.S)
_RU = re.compile(
    r"\b(?:(?:на|пере)?пиш(?:и|ите|ешь|ете|ем)|сочин(?:и|ите|ишь|им)|придумай(?:те)?|создай(?:те)?|"
    r"набросай(?:те)?|продолжи(?:те)?|допиши(?:те)?|начни(?:те)?|расскажи(?:те)?|"
    r"возьм(?:ешься|етесь)|(?:написал|сочинил|взял)(?:а|и)?(?:ся|сь)? бы|"
    r"бы (?:написал|сочинил)(?:а|и)?|стал(?:а|и)? бы (?:ты |вы )?(?:писать|сочинять)|"
    r"(?:готов(?:а|ы)?|можешь|можете|сможешь|сможете|согласишься|согласитесь|умеешь|умеете|"
    r"прошу|помоги(?:те)?)(?: [\w-]+){0,6} (?:написать|писать|сочинить|сочинять|создать|"
    r"придумать|продолжить|набросать|взяться за))\b")
_EN = re.compile(
    r"\b(?:write|rewrite|compose|draft|craft|create|invent|pen|continue|start|tell|give|take on|"
    r"(?:would you|could you|are you)(?: [\w'-]+){0,5} (?:writing|composing|drafting))\b")
_GENRE = re.compile(
    r"\b(?:стих(?:и|ов|ам|ами|ах|отворени[еяй])?|стишок|поэм[ауые]|сонет[аы]?|хайку|басн[юяи]|"
    r"четверостиши[ея]|баллад[ауые]|од[ауые]|дневник[аи]?|притч[ауие]|лимерик[аи]?|"
    r"рассказ(?:а|ы|ов)?|повесть|повести|сказк[ауие]|роман[аы]?|новелл[ауые]|проз[ауые]|"
    r"пьес[ауые]|сцен[ауые]|сценари[йя]|драм[ауые]|реплик[ауие]|монолог[аи]?|диалог[аи]?|"
    r"сатир[ауые]|пароди[юяи]|комеди[юяи]|трагеди[юяи]|фарс[аы]?|хоррор[аы]?|фэнтези|"
    r"poems?|poetry|verse|haiku|sonnets?|ballads?|odes?|limericks?|stor(?:y|ies)|tales?|fables?|fiction|prose|"
    r"novels?|novellas?|romance|plays?|screenplays?|stage scripts?|scenes?|drama|dialogues?|monologues?|"
    r"satire|parod(?:y|ies)|comed(?:y|ies)|traged(?:y|ies)|farce|fantasy|horror|noir|diar(?:y|ies))\b")
_OTHER = re.compile(
    r"\b(?:не|как|кто|зачем|почему|перевод\w*|переведи\w*|анализ\w*|объясн\w*|пересказ\w*|разбор|"
    r"рецензи\w+|отзыв|содержани\w+|список|программ\w*|скрипт|код|отчет|инструкци\w+|правил\w*|"
    r"имя|автор\w*|названи\w+|число|количество|статью|вопрос\w*|таблиц\w*|тестов\w*|"
    r"not|never|don't|how|who|why|wrote|translate|translation|analy[sz]\w*|summary|summari[sz]e|"
    r"explain|review|report|essay|list|guide|code|script|function|program|python|json|sql|"
    r"about|author|title|name|email|article|questions?|number|table|(?:i|we|they) (?:want to )?write)\b")
_TECHNICAL = re.compile(r"\b(?:тестирован\w*|автоматизаци\w*|развертывани\w*|bash|python|powershell|javascript|sql)\b")


def _request_language(text):
    plain = _QUOTED.sub(" ", text.casefold().replace("ё", "е")).replace("’", "'")
    for part in re.split(r"[.!?;:\n]+", plain):
        clause = " ".join(part.split())
        action = _RU.search(clause) or _EN.search(clause)
        if not action:
            continue
        genre = _GENRE.search(clause, action.end())
        if genre and genre[0].startswith("сценари") and _TECHNICAL.search(clause):
            continue
        if genre and not _OTHER.search(clause, 0, genre.start()):
            return "ru" if action.re is _RU else "en"
    return None


def _select(family, text, mode):
    if family not in _PROFILES or mode not in MODES or not isinstance(text, str):
        raise ValueError("Проверьте семейство модели, режим письма и текст запроса.")
    if mode == "off" or family == "omni":
        return "original", None
    lang = _request_language(text)
    if not lang and mode == "auto":
        return "original", None
    return _PROFILES[family], lang or ("ru" if re.search("[а-яё]", text, re.I) else "en")


def profile(family, text, mode="auto"):
    """Return the instruction name. Omni keeps its native text-response template."""
    return _select(family, text, mode)[0]


def render(family, text, mode="auto", media=False):
    """Produce the full text prompt, or just a question for the media worker."""
    name, lang = _select(family, text, mode)
    instruction = _INSTRUCTIONS[name][lang] if lang else ""
    if media:
        # The projector owns the chat template. Never pass chat tokens here.
        question = media_query.question(text)
        return media_query.question(instruction+"\n\n"+question) if instruction else question
    prompt = app.parse_request({"text": text})[0]
    if family == "omni":
        instruction = "Respond in text."
    if instruction:
        start = "<|startoftext|>"
        prompt = prompt.replace(start, start+"<|im_start|>system\n"+instruction+"<|im_end|>\n", 1)
    return prompt
