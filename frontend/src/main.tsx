import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/vazirmatn";
import "./index.css";
import { DirectionProvider } from "@/components/ui/direction";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import {
  Sheet,
  SheetContent,
  SheetTitle,
  SheetDescription,
} from "@/components/ui/sheet";
import {
  Dialog,
  DialogClose,
  DialogTrigger,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { Separator } from "@/components/ui/separator";
import { Alert } from "@/components/ui/alert";
import { Card } from "@/components/ui/card";
import {
  ArrowUp,
  ArrowUpLeft,
  BarChart3,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  Database,
  FileChartColumn,
  Globe2,
  History,
  LayoutDashboard,
  LayoutGrid,
  LoaderCircle,
  Menu,
  MessageCircle,
  MessageSquare,
  PanelRight,
  Plus,
  Scale,
  Settings2,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  api,
  icons,
  number,
  type Overview,
  type Thread,
  type Reply,
} from "./model";
import { Pages, Reference } from "./Pages";

const nav: [string, string, typeof Scale][] = [
  ["overview", "نمای کلی", LayoutDashboard],
  ["chat", "گفت‌وگوی حقوقی", MessageSquare],
  ["categories", "دسته‌بندی‌های حقوقی", LayoutGrid],
  ["datasets", "مدیریت داده‌ها", Database],
  ["evaluation", "ارزیابی عملکرد مدل", BarChart3],
  ["reports", "گزارش‌ها", FileChartColumn],
  ["settings", "تنظیمات", Settings2],
];
const getRoute = () =>
  nav.find((x) => x[0] === location.hash.slice(2))?.[0] ?? "chat";
let seq = 0;
const blank = (category = "auto", draft = ""): Thread => ({
  id: ++seq,
  category,
  draft,
  messages: [],
});

function Emblem() {
  return (
    <svg className="emblem" viewBox="0 0 260 136" fill="none" aria-hidden>
      <defs>
        <radialGradient id="glow">
          <stop stopColor="#5edfc3" stopOpacity=".2" />
          <stop offset="1" stopColor="#509e91" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="metal" x1="0" x2="0.25" y2="1">
          <stop stopColor="#baffef" />
          <stop offset="1" stopColor="#59bfae" />
        </linearGradient>
      </defs>
      <ellipse cx="130" cy="69" rx="125" ry="67" fill="url(#glow)" />
      {[47, 57, 65].map((r, i) => (
        <circle
          key={r}
          cx="130"
          cy="68"
          r={r}
          stroke="currentColor"
          strokeOpacity={0.23 - i * 0.06}
          strokeDasharray={i === 2 ? "1 6" : undefined}
        />
      ))}
      <g
        stroke="url(#metal)"
        strokeWidth="2.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M130 43V93M110 99H150M118 93H142M100 59Q105 59 124 51M136 51Q154 59 160 59" />
        <circle cx="130" cy="49" r="5" fill="#1c3835" />
        <path d="M130 42V37" />
        {[102, 158].map((x) => (
          <g key={x} transform={"translate(" + x + " 58)"}>
            <path d="M-12 21L0 0L12 21" strokeWidth="1.8" />
            <path d="M-14 21H14C10 34-10 34-14 21Z" fill="#448e80" />
          </g>
        ))}
      </g>
      {[
        [65, 46, 3],
        [191, 88, 4],
        [174, 25, 5],
        [89, 104, 2],
        [44, 78, 1],
        [209, 53, 1.5],
      ].map(([x, y, r]) => (
        <path
          key={x}
          fill="currentColor"
          transform={"translate(" + x + " " + y + ") scale(" + r + ")"}
          d="M0 -1.4Q.07 -.12 1 0Q.07 .12 0 1.4Q-.07 .12 -1 0Q-.07 -.12 0 -1.4"
        />
      ))}
    </svg>
  );
}
function Answer({
  reply,
  choose,
}: {
  reply: Reply;
  choose?: (q: string) => void;
}) {
  const [copied, set] = useState(false);
  return (
    <section className="answer">
      <div className="flex gap-2 items-center">
        <Scale className="text-primary" size={21} />
        <strong>دادبان</strong>
        <small>
          {reply.action === "answer"
            ? "اطلاعات عمومی کانادا"
            : reply.action === "clarify"
              ? "نیاز به توضیح بیشتر"
              : reply.action === "unsupported" || reply.action === "abstain"
                ? "محدودیت منابع"
                : ""}
        </small>
      </div>
      <p>{reply.message}</p>
      {choose &&
        reply.choices.map((c) => (
          <Button
            variant="outline"
            className="me-2"
            key={c}
            onClick={() => choose(c)}
          >
            {c}
          </Button>
        ))}
      {reply.sources.length > 0 && (
        <Card className="references">
          <strong>
            <BookOpen size={17} />
            منابع مرتبط
          </strong>
          {reply.inference?.generation === "verified" && (
            <small>تطبیق کامل متن تولیدشده با خلاصهٔ منبع</small>
          )}
          {reply.inference?.generation === "evidence_fallback" && (
            <small>متن تولیدشده تأیید نشد. خلاصهٔ منبع را می‌خوانید.</small>
          )}
          {reply.sources.map((s) => (
            <Reference key={s.url} source={s} />
          ))}
        </Card>
      )}
      <Button
        className="copy"
        variant="ghost"
        size="icon"
        aria-label="کپی پاسخ"
        onClick={async () => {
          await navigator.clipboard.writeText(
            reply.message + reply.sources.map((s) => "\n" + s.url).join(""),
          );
          set(true);
          setTimeout(() => set(false), 1500);
        }}
      >
        {copied ? <Check /> : <Copy />}
      </Button>
    </section>
  );
}
function App() {
  const [data, setData] = useState<Overview>();
  const [error, setError] = useState(false);
  const [page, setPage] = useState(getRoute);
  const [collapsed, collapse] = useState(false);
  const [mobile, setMobile] = useState(false);
  const [remember, toggle] = useState(true);
  const [threads, setThreads] = useState<Thread[]>(() => [blank()]);
  const [active, activate] = useState(threads[0].id);
  const [sending, sendState] = useState<{ id: number; q: string }>();
  const [failed, fail] = useState<number>();
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const current = threads.find((t) => t.id === active)!;
  const { messages, draft, category } = current;
  const past = threads.filter((t) => t.messages.length);
  function load() {
    setError(false);
    api<Overview>("overview")
      .then(setData)
      .catch(() => setError(true));
  }
  useEffect(() => {
    load();
    const update = () => setPage(getRoute());
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [active, page, messages, sending]);
  function go(key: string) {
    location.hash = "/" + key;
    setPage(key);
    setMobile(false);
  }
  function update(fields: Partial<Thread>) {
    setThreads((old) =>
      old.map((t) => (t.id === active ? { ...t, ...fields } : t)),
    );
  }
  function start(topic = "auto", q = "", clear = false) {
    const fresh = blank(topic, q);
    setThreads((old) => [
      fresh,
      ...(clear || !remember
        ? []
        : old.filter((t) => t.messages.length || sending?.id === t.id)),
    ]);
    activate(fresh.id);
    go("chat");
    requestAnimationFrame(() => input.current?.focus());
  }
  function remove(id: number) {
    if (id === active) {
      const fresh = blank();
      setThreads([fresh, ...threads.filter((t) => t.id !== id)]);
      activate(fresh.id);
    } else setThreads(threads.filter((t) => t.id !== id));
  }
  async function submit(value: string) {
    const q = value.trim();
    if (sending || !q) return;
    sendState({ id: active, q });
    fail(undefined);
    update({ draft: "" });
    try {
      const reply = await api<Reply>("chat", {
        question: q,
        category,
        context: messages.at(-1)?.reply.context ?? {},
      });
      update({ messages: [...messages, { question: q, reply }] });
    } catch {
      fail(active);
      update({ draft: q });
    } finally {
      sendState(undefined);
      requestAnimationFrame(() => input.current?.focus());
    }
  }
  function navigation(key: string) {
    const [, title, Icon] = nav.find((n) => n[0] === key)!;
    return (
      <Button
        key={key}
        variant="ghost"
        aria-current={page === key ? "page" : undefined}
        onClick={() => go(key)}
      >
        <Icon />
        {title}
      </Button>
    );
  }
  const side = (
    <div className="rail">
      <div className="brand">
        <div>
          <Scale />
        </div>
        دادبان
      </div>
      <Button className="new" onClick={() => start()}>
        <Plus />
        گفت‌وگوی جدید
      </Button>
      <nav>{nav.slice(0, -1).map(([key]) => navigation(key))}</nav>
      <Separator />
      <div className="history">
        <History />
        تاریخچه گفت‌وگو
      </div>
      <div className="past">
        {!remember ? (
          <p>تاریخچه خاموش است</p>
        ) : past.length ? (
          past.map((t) => (
            <div key={t.id} className="thread">
              <Button
                variant="ghost"
                onClick={() => {
                  activate(t.id);
                  go("chat");
                }}
              >
                <MessageCircle />
                <span className="truncate">{t.messages[0].question}</span>
              </Button>
              <Button
                variant="ghost"
                size="icon"
                aria-label="حذف گفت‌وگو"
                onClick={() => remove(t.id)}
              >
                <Trash2 />
              </Button>
            </div>
          ))
        ) : (
          <p>هنوز گفت‌وگویی ندارید</p>
        )}
      </div>
      <Separator />
      {navigation("settings")}
    </div>
  );
  const busy = sending?.id === active;
  const title = nav.find((n) => n[0] === page)![1];
  return (
    <div className="app">
      {!collapsed && <aside>{side}</aside>}
      <Sheet open={mobile} onOpenChange={setMobile}>
        <SheetContent side="right" className="p-0 w-72">
          <SheetTitle className="sr-only">ناوبری</SheetTitle>
          <SheetDescription className="sr-only">
            صفحه‌ها و تاریخچه
          </SheetDescription>
          {side}
        </SheetContent>
      </Sheet>
      <main>
        <header>
          <Button
            className="desktop"
            aria-label="تغییر نمایش نوار کناری"
            size="icon"
            variant="ghost"
            onClick={() => collapse(!collapsed)}
          >
            <PanelRight />
          </Button>
          <Button
            className="mobile"
            aria-label="فهرست"
            size="icon"
            variant="ghost"
            onClick={() => setMobile(true)}
          >
            <Menu />
          </Button>
          <span className="rule" />
          <h1>{title}</h1>
          <Dialog>
            <DialogTrigger asChild>
              <Button variant="ghost" className="scope">
                <Globe2 />
                منابع کانادا
                <ChevronDown />
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogTitle>محدودهٔ منابع حقوقی</DialogTitle>
              <DialogDescription>
                پاسخ‌ها بر پایهٔ خلاصه‌های فارسی از منابع عمومی کانادا هستند.
                دادبان قوانین ایران را پوشش نمی‌دهد. برای تصمیم‌گیری شخصی با
                وکیل همان حوزه مشورت کنید.
              </DialogDescription>
              <DialogClose asChild>
                <Button onClick={() => go("datasets")}>مشاهدهٔ منابع</Button>
              </DialogClose>
            </DialogContent>
          </Dialog>
        </header>
        {!data ? (
          <div className="m-auto">
            {error ? (
              <Button onClick={load}>اتصال برقرار نشد. تلاش دوباره</Button>
            ) : (
              <LoaderCircle className="animate-spin" />
            )}
          </div>
        ) : page !== "chat" ? (
          <div className="scroll">
            <div className="page">
              <h2>{title}</h2>
              <Pages
                page={page}
                data={data}
                openTopic={start}
                clear={() => start("auto", "", true)}
                remember={remember}
                toggle={(v) => {
                  toggle(v);
                  if (!v) setThreads([current]);
                }}
              />
            </div>
          </div>
        ) : (
          <>
            <div className="scroll chat">
              {!messages.length && !busy ? (
                <div className="welcome">
                  <Emblem />
                  <h2>چطور می‌توانم کمکتان کنم؟</h2>
                  <p>
                    سؤال حقوقی خود را بپرسید یا از پیشنهادهای زیر شروع کنید.
                  </p>
                  <div className="suggestions">
                    {data.entries
                      .filter(
                        (e) => category === "auto" || category === e.category,
                      )
                      .slice(0, 4)
                      .map((e) => {
                        const Icon = icons[e.category];
                        return (
                          <Button
                            key={e.category}
                            data-topic={e.category}
                            variant="outline"
                            onClick={() => submit(e.question)}
                          >
                            <span>
                              <Icon />
                              {data.topics[e.category]}
                            </span>
                            <ArrowUpLeft />
                            <b>{e.question}</b>
                          </Button>
                        );
                      })}
                  </div>
                  {category !== "auto" &&
                    !data.entries.some((e) => category === e.category) && (
                      <Alert>برای این موضوع هنوز منبعی در دسترس نیست.</Alert>
                    )}
                </div>
              ) : (
                <div className="conversation" aria-live="polite">
                  {messages.map(({ question, reply }, i) => (
                    <React.Fragment key={i}>
                      <p className="mine" dir="auto">
                        {question}
                      </p>
                      <Answer
                        reply={reply}
                        choose={
                          i === messages.length - 1 && !busy
                            ? submit
                            : undefined
                        }
                      />
                    </React.Fragment>
                  ))}
                  {busy && (
                    <>
                      <p className="mine">{sending.q}</p>
                      <LoaderCircle className="animate-spin" />
                    </>
                  )}
                  <div ref={bottom} />
                </div>
              )}
            </div>
            <div className="composer">
              {failed === active && (
                <Alert>
                  ارسال انجام نشد. اتصال را بررسی کنید و دوباره بفرستید.
                </Alert>
              )}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submit(draft);
                }}
              >
                <Textarea
                  ref={input}
                  rows={1}
                  maxLength={2000}
                  placeholder="سؤال حقوقی خود را بنویسید…"
                  aria-label="سؤال حقوقی خود را بنویسید"
                  value={draft}
                  onChange={(e) => update({ draft: e.target.value })}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      submit(draft);
                    }
                  }}
                />
                <div className="row">
                  <Select
                    dir="rtl"
                    value={category}
                    onValueChange={(v) => update({ category: v })}
                  >
                    <SelectTrigger aria-label="انتخاب موضوع حقوقی">
                      <LayoutGrid />
                      <SelectValue>
                        {category === "auto"
                          ? "انتخاب موضوع حقوقی"
                          : data.topics[category]}
                      </SelectValue>
                    </SelectTrigger>
                    <SelectContent>
                      {Object.entries(data.topics).map(([k, v]) => (
                        <SelectItem value={k} key={k}>
                          {v}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  {draft.length > 1600 && (
                    <small>{number(draft.length)} / ۲۰۰۰</small>
                  )}
                  <Button
                    className="send"
                    aria-label="ارسال"
                    size="icon"
                    disabled={!draft.trim() || !!sending}
                  >
                    {busy ? (
                      <LoaderCircle className="animate-spin" />
                    ) : (
                      <ArrowUp />
                    )}
                  </Button>
                </div>
              </form>
              <div className="note">
                <ShieldCheck />
                پاسخ‌های دادبان جنبهٔ آموزشی دارند و جایگزین مشاورهٔ وکیل نیستند.
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <DirectionProvider dir="rtl">
    <App />
  </DirectionProvider>,
);
