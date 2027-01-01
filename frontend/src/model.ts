import {
  BookOpen,
  FileSignature,
  Fingerprint,
  UsersRound,
  ShieldCheck,
  Building2,
  Scale,
  BriefcaseBusiness,
  House,
  LayoutGrid,
} from "lucide-react";
export const icons: Record<string, typeof Scale> = {
  contract: FileSignature,
  family: UsersRound,
  criminal: ShieldCheck,
  ip: Fingerprint,
  civil: Scale,
  employment: BriefcaseBusiness,
  property: House,
  corporate: Building2,
  auto: LayoutGrid,
  other: BookOpen,
};
export type Source = { url: string; title: string };
export type Entry = Source & { question: string; category: string };
export type Evaluation = {
  metrics: Record<string, number>;
  counts: Record<string, number>;
  details: {
    target?: "intent" | "category";
    correct?: number;
    accuracy_wilson_95?: number[];
    classes?: Record<
      string,
      | number
      | {
          precision: number;
          recall: number;
          "f1-score": number;
          support: number;
        }
    >;
    errors?: { expected: string; predicted: string; count: number }[];
    calibration?: {
      bin: number;
      confidence: number;
      accuracy: number;
      count: number;
    }[];
    survey?: {
      participants: number;
      positive: number;
      missing: number;
      participant_bootstrap_95?: number[];
    };
  };
  run: string;
};
export type Overview = {
  topic_model?: boolean;
  adapter?: { count: number; epochs: number } | null;
  engine: "compact" | "pretrained" | "lexical";
  training: null | {
    version: string;
    seed: number;
    steps_per_stage: number;
    source_count: number;
    training_loss: Record<string, number>;
  };
  topics: Record<string, string>;
  entries: Entry[];
  dataset: null | {
    source: string;
    revision: string;
    total: number;
    retained: number;
    groups: number;
    splits: Record<string, number>;
    reviewed: number;
    missing?: Record<string, number>;
    languages?: Record<string, number>;
    categories?: Record<string, number>;
    group_overlap?: number;
    quarantine: Record<string, number>;
  };
  evaluation: Evaluation | null;
};
export type Reply = {
  inference?: { engine: string; generation: string };
  action: string;
  category: string;
  message: string;
  context: Record<string, unknown>;
  choices: string[];
  sources: Source[];
};
export type Thread = {
  id: number;
  category: string;
  draft: string;
  messages: { question: string; reply: Reply }[];
};
export const number = (v: number) =>
  v.toLocaleString("fa-IR", { maximumFractionDigits: 3 });
export const metrics: [string, string, number?, boolean?][] = [
  ["accuracy", "دقت دسته‌بندی", 80, true],
  ["bleu", "BLEU", 30],
  ["relevance", "ارتباط پاسخ‌ها", 70],
  ["precision", "دقت مثبت (Precision)"],
  ["recall", "بازخوانی (Recall)"],
  ["f1-score", "میانگین کلان F1"],
  ["source_recall", "بازخوانی منابع مرتبط"],
  ["correctness", "درستی کامل پاسخ"],
  ["clarification", "تشخیص نیاز به رفع ابهام"],
  ["clarification_recall", "بازخوانی ابهام"],
  ["unnecessary_clarification", "رفع ابهام غیرضروری"],
  ["action_accuracy", "دقت انتخاب اقدام"],
  ["intent_accuracy", "دقت تشخیص هدف پرسش"],
  ["intent_precision", "دقت مثبت هدف پرسش"],
  ["intent_recall", "بازخوانی هدف پرسش"],
  ["intent_f1-score", "امتیاز F1 هدف پرسش"],
  ["ece", "خطای کالیبراسیون (کمتر بهتر است)"],
  ["rouge1", "ROUGE-1"],
  ["rouge2", "ROUGE-2"],
  ["rougeL", "ROUGE-L"],
];
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    "/api/v1/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!response.ok) throw Error("request failed");
  return response.json();
}
