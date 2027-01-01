"""Generate a Persian Markdown report from approved aggregates only."""

from nlp.bonyad import REPO
from nlp.sources import ENTRIES

NAMES = {
    "accuracy": "دقت موضوع",
    "bleu": "BLEU",
    "relevance": "ارتباط پاسخ از دید دانشجویان",
    "correctness": "درستی پاسخ از دید متخصص",
    "precision": "دقت مثبت کلان",
    "recall": "بازخوانی کلان",
    "f1-score": "امتیاز F1 کلان",
    "clarification": "تشخیص ابهام",
    "clarification_recall": "بازخوانی ابهام",
    "unnecessary_clarification": "رفع ابهام غیرضروری",
    "rouge1": "ROUGE-1",
    "rouge2": "ROUGE-2",
    "rougeL": "ROUGE-L",
    "source_recall": "بازیابی منبع مورد انتظار",
    "action_accuracy": "دقت انتخاب اقدام",
    "ece": "خطای کالیبراسیون",
    "intent_accuracy": "دقت هدف پرسش",
}
ENGINES = {
    "lexical": "بازیابی واژگانی TF-IDF",
    "compact": "ترنسفورمر کوچک محلی همراه با بازیابی ترکیبی",
    "pretrained": "بازیابی E5 و تولید Qwen",
}


def render(data):
    ds = data["dataset"]
    ev = data["evaluation"]
    engine = data["engine"]
    training = data.get("training")
    lines = [
        "# دادبان | گزارش بررسی دستیار حقوقی",
        "",
        "## ۱. داده‌ها و دامنهٔ کاربرد",
        f"دانش‌نامهٔ مستقل شامل {len(ENTRIES)} پاسخ آموزشی فارسی بر اساس منابع عمومی کاناداست. این منابع قوانین ایران را پوشش نمی‌دهند.",
        "## ۲. آماده‌سازی داده‌ها",
    ]
    bonyad = ds and ds["source"] == REPO
    if bonyad:
        lines.extend(
            [
                f"[بنیاد وکلا](https://huggingface.co/datasets/{REPO}/tree/{ds['revision']})، به کوشش Marykka، با مجوز اعلام‌شدهٔ Apache 2.0، یک مجموعهٔ فارسی از ایران است. این مجموعه به‌عنوان جایگزین پژوهشی انتخاب شد. انطباق با مجموعهٔ تکلیف تأیید نشده است.",
                "برچسب‌های موضوعی از ناشر گرفته شده‌اند. اولین پاسخ غیرخالی وکیل برای مقایسه انتخاب شد. پاسخ‌های ماشینی و متن تالار در دانش‌نامهٔ گفت‌وگو استفاده نمی‌شوند.",
                f"پس از کنار گذاشتن موارد مشکوک به اطلاعات شخصی، موارد ناقص و تکراری، پرسش‌های مشابه در گروه‌های یکسان قرار گرفتند. جداسازی حدود ۸۰، ۱۰ و ۱۰ درصدی با بذر {ds['seed']} انجام شد. تعداد گروه‌های مشترک {ds['group_overlap']} بود. شباهت معنایی و ناشناس‌سازی کامل تضمین نمی‌شود.",
            ]
        )
    if ds:
        lines.extend(
            [
                f"مجموعهٔ پژوهشی {ds['source']}، نسخهٔ {ds['revision']}",
                f"از {ds['total']} ردیف، {ds['retained']} ردیف نگه داشته شد. تعداد گروه‌ها {ds['groups']} و تعداد ردیف‌های بازبینی‌شده {ds['reviewed']} است.",
                f"تقسیم داده‌ها {ds['splits']}، موارد کنار گذاشته‌شده {ds['quarantine']}، زبان‌ها {ds['languages']}",
                f"اثر انگشت دادهٔ آماده‌شده `{ds['processed_sha256']}`",
            ]
        )
    else:
        lines.append(
            "شناسهٔ دقیق مجموعهٔ تکلیف، مجوز استفاده و نقش بخش‌های آن تأیید نشده است. داده‌های LegalQA در این گزارش ارزیابی نشده‌اند."
        )
    lines.extend(
        [
            "برای تطبیق متن، نویسه‌های فارسی و اعداد یکسان می‌شوند. مجموعهٔ پژوهشی باید از نظر داده‌های مفقود، حریم خصوصی، موارد تکراری و هم‌پوشانی گروه‌ها بازبینی شود.",
            "## ۳. معماری و اجرای فعلی",
            ENGINES[engine],
            "قواعد موضوع و حوزهٔ قضایی پیش از نمایش پاسخ اعمال می‌شوند. امتیاز شباهت نشان‌دهندهٔ صحت حقوقی نیست.",
        ]
    )
    if data.get("adapter"):
        lines.append(
            f"تنظیم محدود Qwen با LoRA روی {data['adapter']['count']} خلاصهٔ کانادایی طی {data['adapter']['epochs']} دوره برای بازگویی متن انجام شد. بازتولید موارد آموزشی آزمون تعمیم نیست."
        )
    if training:
        loss = training["training_loss"]
        lines.extend(
            [
                f"مدل {training['version']} با بذر {training['seed']} و {training['steps_per_stage']} گام در هر مرحله روی {training['source_count']} مدخل دانش‌نامه آموزش یافت.",
                f"زیان آخرین گام رمزگذار {loss['encoder']:.6f}، پیش‌آموزش زبان {loss['pretrain']:.6f} و تنظیم نهایی {loss['fine_tune']:.6f} بود.",
                "این مقادیر صرفاً روند آموزش را توصیف می‌کنند. عملکرد روی پرسش‌های جدید مشخص نیست.",
            ]
        )
    lines.extend(
        [
            "## ۴. طراحی دستور و استناد",
            "در حالت مولد، پرسش و مدرک بازیابی‌شده به‌صورت جدا وارد مدل می‌شوند. متن تولیدی باید با خلاصهٔ کامل منبع تطابق داشته باشد. در غیر این صورت خود خلاصه نمایش داده می‌شود. نشانی منبع را برنامه تعیین می‌کند.",
            "## ۵. مدیریت ابهام",
            "در صورت ابهام، پرسشی کوتاه دربارهٔ موضوع یا کشور مطرح می‌شود. پرسش‌های خارج از پوشش و موارد فاقد مدرک پاسخ حقوقی دریافت نمی‌کنند.",
            "## ۶. روش ارزیابی",
            "موضوع به‌صورت خودکار تشخیص داده می‌شود. برای سنجه‌های متنی به مرجع فارسی مستقل نیاز است. امتیاز تخصصی ۲ نشانهٔ پاسخ کاملاً درست و امتیاز ۴ یا ۵ در پرسش اول نظرسنجی نشانهٔ ارتباط مثبت است.",
            "## ۷. نتایج آزمون مستقل",
            "اجرای ثبت‌شده " + ev["run"]
            if ev
            else "هیچ آزمون مستقل یا نظرسنجی ثبت نشده است.",
            "",
            "| سنجه | امتیاز از ۱۰۰ | تعداد | معیار پذیرش | وضعیت |",
            "|---|---:|---:|---|---|",
        ]
    )
    benchmark = bonyad and ev and ev["run"].startswith("بنیاد وکلا")
    if benchmark:
        lines.insert(
            lines.index("## ۷. نتایج آزمون مستقل"),
            "آزمون زیر مربوط به پژوهش بنیاد وکلاست و عملکرد چت کانادا را اندازه نمی‌گیرد. طبقه‌بند خطی SVM فقط از متن پرسش و ویژگی‌های TF-IDF واژه و نویسه استفاده کرد. تنظیم پارامتر و کالیبراسیون دما روی بخش اعتبارسنجی انجام شد. برای محاسبهٔ BLEU و ROUGE، اولین پاسخ وکیل به نزدیک‌ترین پرسش آموزشی از نظر شباهت کسینوسی واژگان با اولین پاسخ وکیل به پرسش آزمون مقایسه شد. این معیارها میزان هم‌پوشانی متنی را می‌سنجند.",
        )
    targets = {
        "accuracy": ("≥ ۸۰", 80),
        "bleu": ("> ۳۰", 30),
        "relevance": ("> ۷۰", 70),
    }
    values = ev["metrics"] if ev else {}
    for key in dict.fromkeys([*NAMES, *values]):
        value = values.get(key)
        target, limit = targets.get(key, ("—", None))
        count = ev["counts"].get(key, "—") if ev else "—"
        state = "ارزیابی نشده" if value is None else "گزارشی"
        if limit is not None and value is not None:
            ok = value >= limit if key == "accuracy" else value > limit
            state = "محقق شد" if ok else "محقق نشد"
        formatted = "—" if value is None else f"{value:.4f}"
        lines.append(
            f"| {NAMES.get(key, key)} | {formatted} | {count} | {target} | {state} |"
        )
    detail = ev["details"] if ev else {}
    lines += ["", "## ۸. تحلیل خطا و عدم قطعیت"]
    if benchmark:
        classes = detail.get("classes", {})
        covered = sum(bool(classes.get(k, {}).get("support")) for k in ds["categories"])
        lines.extend(
            [
                f"از {len(ds['categories'])} موضوع، {covered} موضوع در آزمون نمونه دارند. برای موضوع‌های غایب نمی‌توان عملکرد را برآورد کرد. اختلاف جزئیات پرسش‌ها می‌تواند هم‌پوشانی متنی پاسخ‌ها را کاهش دهد.",
                "",
                "| موضوع | دقت مثبت ٪ | بازخوانی ٪ | F1 ٪ | تعداد |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for category in ds["categories"]:
            entry = classes.get(category)
            if entry and entry["support"]:
                lines.append(
                    f"| {category} | {100 * entry['precision']:.2f} | {100 * entry['recall']:.2f} | {100 * entry['f1-score']:.2f} | {entry['support']:.0f} |"
                )
            else:
                lines.append(f"| {category} | — | — | — | ۰ |")
        lines.append("")
    if "errors" in detail:
        lines.append(
            f"تعداد خطاهای برچسب‌گذاری {sum(x['count'] for x in detail['errors'])}"
        )
        for e in detail["errors"]:
            lines.append(
                f"- مرجع {e['expected']}، پیش‌بینی {e['predicted']}، تعداد {e['count']}"
            )
    else:
        lines.append("خطای دسته‌بندی بدون نمونه‌های مرجع قابل محاسبه نیست.")
    if "accuracy_wilson_95" in detail:
        low, high = detail["accuracy_wilson_95"]
        lines.append(
            f"بازهٔ اطمینان ۹۵٪ ویلسون، با فرض استقلال موارد، از {low:.2f} تا {high:.2f} درصد است."
        )
    if "survey" in detail:
        s = detail["survey"]
        lines.append(
            f"تعداد افراد {s['participants']}، آرای مثبت {s['positive']}، پاسخ‌های خالی {s['missing']}."
        )
        if "participant_bootstrap_95" in s:
            lines.append(f"بازهٔ ۹۵٪ بازنمونه‌گیری فردی {s['participant_bootstrap_95']}")
    if "bleu_signature" in detail:
        lines.append(f"تنظیمات BLEU `{detail['bleu_signature']}`")
    lines += [
        "## ۹. محدودیت‌ها",
        "دامنهٔ کوچک، تشخیص قاعده‌محور کشور و نبود تضمین به‌روز بودن منابع، تعمیم نتایج را محدود می‌کنند. سنجه‌های شباهت متنی جایگزین نظر متخصص نیستند.",
        "## ۱۰. ادامهٔ پژوهش",
        "تأیید مجوز و برچسب‌ها، بازبینی تخصصی فارسی، آزمون مستقل، مقایسهٔ مدل‌ها و بررسی اختلاف ارزیابان پیشنهاد می‌شود.",
        "## منابع",
    ]
    lines.extend(
        f"- [{title}]({url})"
        for url, title in {e.url: e.title for e in ENTRIES}.items()
    )
    return "\n".join(lines) + "\n"
