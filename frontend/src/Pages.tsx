import { Analysis, Profile, ResearchClassifier } from "./Research";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import {
  Table,
  TableHeader,
  TableHead,
  TableBody,
  TableCell,
  TableRow,
} from "@/components/ui/table";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { ArrowUpLeft, Download, Trash2, ExternalLink } from "lucide-react";
import { icons, metrics, number, type Overview, type Source } from "./model";

export function Reference({ source }: { source: Source }) {
  return (
    <Button variant="link" asChild className="source">
      <a href={source.url} target="_blank" rel="noreferrer">
        <ExternalLink />
        {source.title}
      </a>
    </Button>
  );
}
type Props = {
  page: string;
  data: Overview;
  openTopic: (key: string, q?: string) => void;
  clear: () => void;
  remember: boolean;
  toggle: (value: boolean) => void;
};
export function Pages({
  page,
  data,
  openTopic,
  clear,
  remember,
  toggle,
}: Props) {
  const { dataset: ds, evaluation: ev, entries, topics } = data;
  const sources = [...new Map(entries.map((x) => [x.url, x])).values()];
  const statistics = (rows: [string, string | number][]) => (
    <div className="stats">
      {rows.map(([key, v]) => (
        <Card key={key}>
          <small>{key}</small>
          <strong>{typeof v === "number" ? number(v) : v}</strong>
        </Card>
      ))}
    </div>
  );
  if (page === "settings")
    return (
      <>
        <Card>
          <div className="row">
            <Label htmlFor="history">تاریخچهٔ موقت گفت‌وگوها</Label>
            <Switch id="history" checked={remember} onCheckedChange={toggle} />
          </div>
          <p>
            پیام‌ها فقط در حافظهٔ این صفحه نگهداری می‌شوند. با خاموش کردن
            تاریخچه، فقط گفت‌وگوی جاری باقی می‌ماند. با بازآوری صفحه، همهٔ
            پیام‌ها پاک می‌شوند.
          </p>
          <Dialog>
            <DialogTrigger asChild>
              <Button variant="outline" className="self-start">
                <Trash2 />
                پاک کردن همهٔ گفت‌وگوها
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogTitle>حذف تاریخچه</DialogTitle>
              <DialogDescription>
                همهٔ پیام‌های این نشست پاک می‌شوند. این کار برگشت‌پذیر نیست.
              </DialogDescription>
              <Button variant="destructive" onClick={clear}>
                حذف همه
              </Button>
            </DialogContent>
          </Dialog>
        </Card>
        <Card>
          <h3>زبان و محدوده</h3>
          <p>فارسی · راست به چپ · منابع عمومی کانادا</p>
        </Card>
      </>
    );
  if (page === "categories")
    return (
      <>
        <p>
          موضوع را برای شروع گفت‌وگو انتخاب کنید. موضوع‌های فاقد منبع فقط برای
          تشخیص سؤال در دسترس‌اند.
        </p>
        <div className="gridlist">
          {Object.entries(topics)
            .filter(([key]) => key !== "auto")
            .map(([key, name]) => {
              const Icon = icons[key];
              return (
                <Button
                  key={key}
                  data-topic={key}
                  variant="outline"
                  onClick={() => openTopic(key)}
                >
                  <Icon />
                  {name}
                  <small>
                    {entries.some((e) => e.category === key)
                      ? "دارای منبع"
                      : "بدون منبع"}
                  </small>
                  <ArrowUpLeft />
                </Button>
              );
            })}
        </div>
      </>
    );
  if (page === "datasets")
    return (
      <>
        <Card>
          <h3>مجموعهٔ پژوهشی پرسش و پاسخ حقوقی</h3>
          {ds?.source.startsWith("Marykka/") && (
            <p>
              بنیاد وکلا · فارسی · ایران · مجوز اعلام‌شده Apache 2.0. این مجموعهٔ
              جایگزین برای پژوهش است. پاسخ‌های تالار در گفت‌وگو نمایش داده
              نمی‌شوند.
            </p>
          )}
          {ds ? (
            <p dir="ltr" className="break-all text-right">
              {ds.source} · {ds.revision}
            </p>
          ) : (
            <p>
              هنوز داده‌ای پردازش نشده است. شناسهٔ مجموعهٔ تکلیف، مجوز استفاده و
              نقش بخش‌های آموزش و آزمون نیاز به تأیید دارند.
            </p>
          )}
        </Card>
        {ds && (
          <>
            {statistics([
              ["کل ردیف‌ها", ds.total],
              ["ردیف‌های معتبر", ds.retained],
              ["گروه‌ها", ds.groups],
              ["بازبینی شده", ds.reviewed],
            ])}
            {data.topic_model && <ResearchClassifier />}
            <Profile data={data} />
          </>
        )}
        <Card>
          <h3>منابع فعال گفت‌وگو</h3>
          <p>این پاسخ‌های آموزشی مستقل از مجموعهٔ پژوهشی هستند.</p>
          {sources.map((s) => (
            <Reference key={s.url} source={s} />
          ))}
        </Card>
      </>
    );
  if (page === "evaluation")
    return (
      <>
        <p>
          {ev
            ? "اجرای ثبت‌شده · " + ev.run
            : "هنوز ارزیابی انجام نشده است. مقادیر هدف، نتیجهٔ آزمون نیستند."}
        </p>
        {ev?.run.startsWith("بنیاد وکلا") && (
          <Card>
            <h3>دامنهٔ آزمون</h3>
            <p>
              دقت مربوط به موضوع پرسش‌های فارسی است.{" "}
              {ds?.categories && ev.details.classes && (
                <>
                  از {number(Object.keys(ds.categories).length)} موضوع،{" "}
                  {number(
                    Object.keys(ds.categories).filter((key) => {
                      const row = ev.details.classes?.[key];
                      return typeof row === "object" && row.support > 0;
                    }).length,
                  )}{" "}
                  موضوع در آزمون نمونه دارند.{" "}
                </>
              )}
              برای BLEU و ROUGE، پاسخ نزدیک‌ترین پرسش آموزشی با اولین پاسخ وکیل
              در آزمون مقایسه شده است. این سنجه‌ها عملکرد گفت‌وگوی کانادا یا
              درستی حقوقی را نشان نمی‌دهند.
            </p>
          </Card>
        )}
        <div className="stats">
          {metrics.slice(0, 3).map(([key, title, target, inclusive]) => {
            const value = ev?.metrics[key];
            const unit = key === "bleu" ? "" : "٪";
            return (
              <Card key={key}>
                <small>{title}</small>
                <strong>{value == null ? "—" : number(value) + unit}</strong>
                <div className="row">
                  <span>
                    هدف{" "}
                    <bdi dir="ltr">
                      {inclusive ? "≥" : ">"} {number(target!)}
                      {unit}
                    </bdi>
                  </span>
                  <Badge variant="secondary">
                    {value == null
                      ? "ارزیابی نشده"
                      : (inclusive ? value >= target! : value > target!)
                        ? "محقق شد"
                        : "محقق نشد"}
                  </Badge>
                </div>
              </Card>
            );
          })}
        </div>
        <Card>
          <Table>
            <TableHeader>
              <TableRow>
                {["سنجه", "امتیاز از ۱۰۰", "تعداد"].map((t) => (
                  <TableHead className="text-start" key={t}>
                    {t}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {metrics.map(([key, title]) => (
                <TableRow key={key}>
                  <TableCell>{title}</TableCell>
                  <TableCell>
                    {ev?.metrics[key] == null ? "—" : number(ev.metrics[key])}
                  </TableCell>
                  <TableCell>
                    {ev?.counts[key] ? number(ev.counts[key]) : "—"}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Card>
        {ev && <Analysis ev={ev} topics={topics} />}
      </>
    );
  if (page === "reports")
    return (
      <>
        <Card>
          <h3>گزارش پژوهشی</h3>
          <Button className="self-start" asChild>
            <a href="/api/v1/report" download>
              <Download />
              دریافت گزارش فارسی
            </a>
          </Button>
          <p>
            این گزارش فقط آمار پردازش، سنجه‌های ثبت‌شده و مشخصات منابع عمومی را
            شامل می‌شود. پیام‌های گفت‌وگو وارد گزارش نمی‌شوند.
          </p>
          <Button
            disabled={!ds && !ev}
            className="self-start"
            onClick={() => {
              const a = document.createElement("a");
              a.href = URL.createObjectURL(
                new Blob([JSON.stringify(data, null, 2)], {
                  type: "application/json",
                }),
              );
              a.download = "dadban-report.json";
              a.click();
              setTimeout(() => URL.revokeObjectURL(a.href), 1000);
            }}
          >
            <Download />
            دریافت گزارش JSON
          </Button>
          {!ds && !ev && (
            <p>
              نتایج آزمون مستقل هنوز در دسترس نیست. گزارش فارسی وضعیت فعلی را
              نشان می‌دهد.
            </p>
          )}
        </Card>
        <Card>
          <h3>ارزیابی دانشجویی</h3>
          <p>
            ارتباط پاسخ با سؤال از روی امتیازهای ۴ و ۵ به سؤال اول پرسش‌نامه
            محاسبه می‌شود. فقط پاسخ‌های واقعی و داوطلبانه را وارد کنید.
          </p>
          <Button className="self-start" asChild variant="outline">
            <a href="/api/v1/survey" download>
              <Download />
              دریافت پرسش‌نامهٔ فارسی
            </a>
          </Button>
        </Card>
      </>
    );
  return (
    <>
      {statistics([
        ["منابع رسمی", sources.length],
        ["پاسخ‌های آموزشی", entries.length],
        ["حوزهٔ قضایی", "کانادا"],
      ])}
      <Card>
        <h3>مدل فعال</h3>
        <p>
          {data.engine === "compact"
            ? "ترنسفورمر کوچک محلی · بازیابی ترکیبی و تولید پاسخ مستند"
            : data.engine === "pretrained"
              ? "بازیابی چندزبانه E5 · تولید محلی Qwen"
              : "بازیابی واژگانی TF-IDF"}
        </p>
        {data.adapter && (
          <p>
            تنظیم Qwen با LoRA · {number(data.adapter.epochs)} دوره روی{" "}
            {number(data.adapter.count)} خلاصهٔ آموزشی کانادا. در صورت هرگونه
            اختلاف، خلاصهٔ اصلی نمایش داده می‌شود.
          </p>
        )}
        {data.training && (
          <p>
            مدل آزمایشی روی {number(data.training.source_count)} مدخل همین
            دانش‌نامه آموزش دیده است. این آموزش عملکرد مدل روی سؤال‌های جدید را
            نشان نمی‌دهد.
          </p>
        )}
      </Card>
      <Card>
        <h3>دانش‌نامهٔ دادبان</h3>
        <p>
          پرسش‌ها با خلاصه‌های فارسی منابع رسمی کانادا تطبیق داده می‌شوند.
          پاسخ‌ها اطلاعات عمومی هستند.
        </p>
        {entries.map((e) => (
          <Button
            variant="ghost"
            className="justify-start whitespace-normal h-auto"
            key={e.category}
            onClick={() => openTopic(e.category, e.question)}
          >
            {e.question}
            <ArrowUpLeft />
          </Button>
        ))}
      </Card>
    </>
  );
}
