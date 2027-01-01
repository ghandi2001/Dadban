import { useState } from "react";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { api } from "./model";
import { Card } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { number, type Evaluation, type Overview } from "./model";

const words: Record<string, string> = {
  train: "آموزش",
  validation: "اعتبارسنجی",
  test: "آزمون",
  question: "پرسش",
  answer: "پاسخ",
  category: "موضوع",
  intent: "هدف پرسش",
  language: "زبان",
  unknown: "نامشخص",
  fa: "فارسی",
  en: "انگلیسی",
  title: "عنوان",
  conflict: "پاسخ یا برچسب متعارض",
  sub_category: "زیرموضوع",
  duplicate: "تکراری",
  privacy_review: "بازبینی حریم خصوصی",
  conflicting_answers: "پاسخ‌های متعارض",
  conflicting_labels: "برچسب‌های متعارض",
  missing_text: "متن ناقص",
  protected_overlap: "هم‌پوشانی با بخش محفوظ",
};

export function Profile({ data }: { data: Overview }) {
  const ds = data.dataset;
  if (!ds) return null;
  const groups: [string, Record<string, number> | undefined][] = [
    ["تقسیم داده‌ها", ds.splits],
    ["ردیف‌های کنار گذاشته‌شده", ds.quarantine],
    ["مقادیر مفقود در ورودی", ds.missing],
    ["زبان‌های ثبت‌شده", ds.languages],
    [
      ds.source.startsWith("Marykka/")
        ? "برچسب‌های اصلی ناشر"
        : "موضوع‌های بازبینی‌شده",
      ds.categories,
    ],
  ];
  return (
    <>
      {groups.map(([label, group]) =>
        group && Object.keys(group).length > 0 ? (
          <Card key={label}>
            <h3>{label}</h3>
            {Object.entries(group).map(([k, v]) => (
              <div key={k} className="row">
                <bdi>{words[k] ?? data.topics[k] ?? k}</bdi>
                {number(v)}
              </div>
            ))}
          </Card>
        ) : null,
      )}
      {ds.group_overlap != null && (
        <p>
          گروه‌های مشترک بین بخش‌ها بر اساس شناسه و تطبیق متنی‌ ·{" "}
          {number(ds.group_overlap)}
        </p>
      )}
    </>
  );
}

export function Analysis({
  ev,
  topics,
}: {
  ev: Evaluation;
  topics: Record<string, string>;
}) {
  const d = ev.details;
  const rows = Object.entries(d.classes ?? {}).filter(
    ([k, v]) =>
      typeof v === "object" &&
      !["macro avg", "weighted avg", "micro avg"].includes(k),
  );
  const interval = (values: number[]) =>
    values.map(number).join(" تا ") + " درصد";
  return (
    <>
      {d.accuracy_wilson_95 && (
        <Card>
          <h3>
            {d.target === "intent" ? "تشخیص هدف پرسش" : "تشخیص موضوع حقوقی"}
          </h3>
          <p>
            تعداد پیش‌بینی‌های درست‌ · {number(d.correct!)} از{" "}
            {number(
              ev.counts[d.target === "intent" ? "intent_accuracy" : "accuracy"],
            )}
          </p>
          <p>
            بازهٔ اطمینان ۹۵٪ ویلسون با فرض استقلال نمونه‌ها‌ ·{" "}
            {interval(d.accuracy_wilson_95)}
          </p>
        </Card>
      )}
      {!!rows.length && (
        <Card>
          <h3>نتیجهٔ هر کلاس</h3>
          <Table>
            <TableHeader>
              <TableRow>
                {["کلاس", "دقت مثبت", "بازخوانی", "F1", "تعداد"].map((t) => (
                  <TableHead className="text-start" key={t}>
                    {t}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map(
                ([k, v]) =>
                  typeof v === "object" && (
                    <TableRow key={k}>
                      <TableCell>
                        <bdi>{topics[k] ?? k}</bdi>
                      </TableCell>
                      <TableCell>{number(100 * v.precision)}٪</TableCell>
                      <TableCell>{number(100 * v.recall)}٪</TableCell>
                      <TableCell>{number(100 * v["f1-score"])}٪</TableCell>
                      <TableCell>{number(v.support)}</TableCell>
                    </TableRow>
                  ),
              )}
            </TableBody>
          </Table>
        </Card>
      )}
      {!!d.errors?.length && (
        <Card>
          <h3>خطاهای دسته‌بندی</h3>
          {d.errors.map(({ expected, predicted, count }) => (
            <div className="row" key={JSON.stringify([expected, predicted])}>
              <span>
                مرجع «{topics[expected] ?? expected}» · پیش‌بینی «
                {topics[predicted] ?? predicted}»
              </span>
              <strong>{number(count)}</strong>
            </div>
          ))}
        </Card>
      )}
      {!!d.calibration?.length && (
        <Card>
          <h3>کالیبراسیون مدل</h3>
          <p>
            اطمینان مدل به برچسب انتخابی را با نرخ تشخیص درست مقایسه کنید. این
            اطمینان صحت حقوقی پاسخ را نشان نمی‌دهد.
          </p>
          <Table>
            <TableHeader>
              <TableRow>
                {["میانگین اطمینان", "دقت مشاهده‌شده", "تعداد"].map((t) => (
                  <TableHead key={t} className="text-start">
                    {t}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {d.calibration.map((b) => (
                <TableRow key={b.bin}>
                  <TableCell>{number(100 * b.confidence)}٪</TableCell>
                  <TableCell>{number(100 * b.accuracy)}٪</TableCell>
                  <TableCell>{number(b.count)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Card>
      )}
      {d.survey && (
        <Card>
          <h3>نظر شرکت‌کنندگان</h3>
          <p>
            شرکت‌کنندگان‌ · {number(d.survey.participants)} — رأی مثبت‌ ·{" "}
            {number(d.survey.positive)} — بدون پاسخ‌ ·{" "}
            {number(d.survey.missing)}
          </p>
          {d.survey.participant_bootstrap_95 && (
            <p>
              بازهٔ ۹۵٪ بازنمونه‌گیری از افراد‌ ·{" "}
              {interval(d.survey.participant_bootstrap_95)}
            </p>
          )}
        </Card>
      )}
    </>
  );
}

export function ResearchClassifier() {
  const [text, setText] = useState("");
  const [result, setResult] = useState("");
  const [busy, setBusy] = useState(false);
  async function ask() {
    setBusy(true);
    setResult("");
    try {
      const res = await api<{
        category: string | null;
        confidence: number | null;
      }>("research/classify", { question: text });
      setResult(
        res.category && res.confidence != null
          ? res.category +
              " · اطمینان مدل " +
              number(100 * res.confidence) +
              "٪"
          : "موضوع روشن نیست. لطفاً پرسش فارسی را دقیق‌تر بنویسید.",
      );
    } catch {
      setResult("مدل پژوهشی در دسترس نیست.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <Card>
      <h3>آزمایش دسته‌بندی فارسی</h3>
      <p>
        این مدل برچسب‌های بنیاد وکلا را پیش‌بینی می‌کند. بیشتر نمونه‌ها ملکی
        هستند. اطمینان مدل به معنی درستی حقوقی نیست.
      </p>
      <Label htmlFor="research-input">پرسش پژوهشی بدون نام و مشخصات شخصی</Label>
      <Textarea
        id="research-input"
        maxLength={2000}
        value={text}
        disabled={busy}
        onChange={(e) => {
          setText(e.target.value);
          setResult("");
        }}
      />
      <Button
        className="self-start"
        disabled={busy || !text.trim()}
        onClick={ask}
      >
        {busy ? "در حال بررسی…" : "پیش‌بینی موضوع"}
      </Button>
      <div role="status">{result}</div>
    </Card>
  );
}
