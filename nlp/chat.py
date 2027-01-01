"""Small, stateless, source-constrained FAQ retriever."""

import re
from typing import Literal

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

from .runtime import engine, learned_head, rank_passages, verified
from .sources import ENTRIES
from .text import normalize

TOPICS = {
    "auto": "تشخیص خودکار",
    "contract": "قراردادها",
    "family": "خانواده",
    "criminal": "حقوق کیفری",
    "ip": "مالکیت فکری",
    "civil": "حقوق مدنی",
    "employment": "کار و استخدام",
    "property": "املاک",
    "corporate": "شرکت‌ها",
    "other": "سایر موضوعات",
}
RULES = {
    "ip": "علامت تجاری|نشان تجاری|برند|مالکیت فکری|اختراع",
    "family": "طلاق|ازدواج|حضانت|همسر|مهریه|نفقه",
    "employment": "کارفرما|حقوق کار|دستمزد|استخدام|اخراج",
    "property": "مستاجر|مستأجر|اجاره|ملک|املاک",
    "contract": "قرارداد|فسخ",
    "criminal": "کیفری|برائت|متهم|جرم|سرقت",
    "civil": "مدنی|خسارت",
    "corporate": "شرکت|سهام",
}
PATTERNS = {
    "ip": r"(?=.*(?:علامت تجاری|نشان تجاری))(?=.*(?:چیست|یعنی|تعریف|کاربرد|چیه))",
    "criminal": r"برائت|اصل بی گناهی",
    "family": r"(?=.*طلاق)(?=.*(?:مبنا|شرایط|دلیل|دلایل|علت|موجب))",
    "contract": r"(?=.*قرارداد)(?=.*اختلاف)(?=.*(?:نوع|مدنی|دعوا|دعوای))",
    "civil": r"(?=.*مدنی)(?=.*کیفری)(?=.*(?:فرق|تفاوت))",
}
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
index = vectorizer.fit_transform(
    [normalize(e.question + " " + e.keywords) for e in ENTRIES]
)


class Context(BaseModel):
    country: Literal["CA", "other"] | None = None
    pending: str = Field("", max_length=2000)
    topic: str = Field("auto", max_length=32)


class Question(BaseModel):
    question: str = Field(max_length=2000)
    category: str = Field("auto", max_length=32)
    context: Context = Field(default_factory=Context)


def topic_for(q):
    if "کیفری" in q and "مدنی" in q:
        return "civil"
    return next((k for k, p in RULES.items() if re.search(p, q)), "auto")


def respond(req: Question, confirmed=False):
    raw = req.question.strip()
    q = normalize(raw)
    ctx = req.context.model_copy()
    topic = topic_for(q)
    intent = "information"
    model = engine()
    inference = {"engine": model.name if model else "lexical", "generation": "none"}

    def reply(action, message, entry=None, choices=()):
        return {
            "action": action,
            "message": message,
            "inference": inference,
            "category": topic,
            "intent": intent,
            "context": ctx.model_dump(),
            "choices": choices,
            "sources": [{"title": entry.title, "url": entry.url}] if entry else [],
        }

    if not q:
        return reply("invalid", "لطفاً سؤال خود را بنویسید.")
    if re.fullmatch(r"(سلام|درود|سلام وقت بخیر)[ !.،]*", q):
        intent = "greeting"
        return reply("greet", "سلام! دربارهٔ چه موضوع حقوقی می‌خواهید بیشتر بدانید؟")
    if re.search("آب و هوا|هواشناسی|آشپزی|فوتبال|قیمت دلار", q):
        intent = "out_of_scope"
        return reply(
            "unsupported", "فقط می‌توانم دربارهٔ موضوعات حقوقیِ دارای منبع توضیح بدهم."
        )
    if re.search(
        "ایران|تهران|افغانستان|آمریکا|امریکا|ترکیه|آلمان|فرانسه|انگلستان|استرالیا|کشور دیگر|اروپا|عراق|پاکستان|امارات|ایالات متحده|iran|usa",
        q,
    ):
        ctx = Context(country="other")
        return reply(
            "unsupported",
            "منابع فعلی فقط به کانادا مربوط‌اند. برای این حوزهٔ قضایی منبع تأییدشده ندارم.",
        )
    canada = bool(re.search("کانادا|انتاریو|اونتاریو|کبک|آلبرتا|canada", q))
    if canada:
        ctx.country = "CA"
    if ctx.pending and re.fullmatch(
        r"(?:در )?(?:کانادا|انتاریو|اونتاریو|کبک|آلبرتا|canada)[ .؟]*", q
    ):
        previous = ctx.pending
        ctx.pending = ""
        result = respond(
            Question(question=previous, category=req.category, context=ctx),
            confirmed=True,
        )
        result["intent"] = "follow_up"
        return result
    if ctx.pending and topic == "auto" and not canada and len(q.split()) <= 4:
        ctx = Context()
        return reply(
            "unsupported",
            "فقط برای کانادا منبع دارم. اگر منظورتان کاناداست، آن را در متن سؤال بنویسید.",
        )
    ctx.pending = ""
    if topic == "auto" and re.search("یعنی چه|شرایطش|مثال|بیشتر|چطور|آن را", q):
        topic = ctx.topic if ctx.topic in TOPICS else "auto"
        intent = "follow_up"
    scores = (index @ vectorizer.transform([q]).T).toarray().ravel()
    best, info = rank_passages(q, scores, model)
    category_head = learned_head("category")
    if category_head:
        label, prob = category_head.predict([q])[0]
        info.update(prediction=label, probability=prob)
    intent_head = learned_head("intent")
    if intent_head:
        label, prob = intent_head.predict([q])[0]
        info.update(intent_prediction=label, intent_probability=prob)
        if prob >= 0.7 and intent == "information":
            intent = label
    inference.update(info)
    prediction = info.get("prediction")
    # An uncalibrated classifier may suggest a route but cannot expand scope.
    if (
        topic == "auto"
        and prediction in TOPICS
        and (info.get("probability") or 0) >= 0.7
        and scores[best] >= 0.16
        and ENTRIES[best].category == prediction
    ):
        topic = prediction
    selected = req.category if req.category in TOPICS else "auto"
    if selected != "auto" and topic not in ("auto", selected):
        ctx.pending = raw
        return reply(
            "clarify",
            f"موضوع انتخابی «{TOPICS[selected]}» است. اگر منظورتان «{TOPICS[topic]}» است، موضوع را تغییر دهید و دوباره بپرسید.",
        )
    if topic == "auto":
        topic = selected
    if (
        topic == "auto"
        or re.fullmatch(r"(این کار|چه کار|چیکار|او|آیا می توانم|اگر قبول نکرد).*", q)
        and topic_for(q) == "auto"
    ):
        return reply(
            "clarify",
            "موضوع دقیق سؤال چیست؟ بدون ذکر نام و مشخصات شخصی، یک توضیح کوتاه بنویسید.",
        )
    ctx.topic = topic
    # Never infer a different country from the preceding turn.
    if (
        not canada
        and not confirmed
        and ctx.country == "CA"
        and re.search(r"(?:در |قوانین |قانون |کشور )[^ ]+", q)
    ):
        ctx = Context()
        return reply(
            "clarify",
            "این پرسش هم دربارهٔ کاناداست؟ لطفاً نام کشور را در متن سؤال بیاورید.",
        )
    if not ctx.country:
        ctx.pending = raw
        return reply(
            "clarify",
            "سؤال شما به قوانین کدام کشور مربوط است؟ منابع فعلی فقط کانادا را پوشش می‌دهند.",
            choices=["کانادا", "ایران", "کشور دیگر"],
        )
    if ctx.country != "CA":
        return reply(
            "unsupported",
            "برای این کشور منبع قابل استناد ندارم. پوشش فعلی محدود به کاناداست.",
        )
    if re.search("چیست|تعریف|یعنی|چیه", q):
        intent = "definition"
    if re.search("چگونه|چطور|مراحل|ثبت", q):
        intent = "procedure"
    if re.search("پرونده من|همسرم|قراردادم|می توانم|من را|وکیلم", q):
        intent = "case_specific"
    e = ENTRIES[best]
    if (
        topic == e.category
        and scores[best] >= 0.16
        and re.search(PATTERNS[topic], q)
        and intent not in ("case_specific", "procedure")
        and not re.search(
            "هزینه|مهلت|مدارک|جریمه|مجازات|ماده |چقدر|چند|کدام کشور|در کشور|نتیجه|غیر از|به جز",
            q,
        )
    ):
        inference["generation"] = "retrieved"
        if model is not None:
            candidate = model.generate(q, e)
            if verified(candidate, e.answer):
                inference["generation"] = "verified"
                return reply("answer", candidate.removesuffix("[S1]").strip(), e)
            inference["generation"] = "evidence_fallback"
        return reply("answer", e.answer, e)
    return reply(
        "abstain",
        "در منابع فعلی کانادا پاسخ مستندی برای این سؤال پیدا نکردم. برای بررسی وضعیت شخصی با وکیل همان حوزه مشورت کنید.",
    )
