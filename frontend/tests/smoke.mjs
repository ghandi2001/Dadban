import assert from "node:assert/strict";
import { chromium } from "playwright-core";
const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  for (const [width, height] of [
    [1440, 900],
    [375, 812],
    [768, 1024],
    [1024, 768],
  ]) {
    const page = await browser.newPage({ viewport: { width, height } });
    page.setDefaultTimeout(45000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto("http://127.0.0.1:8010/");
    await page.waitForSelector(".suggestions button");
    await page.evaluate(() => document.fonts.ready);
    const check = async () =>
      assert.equal(
        await page.evaluate(
          () =>
            document.body.scrollWidth <= innerWidth &&
            document.querySelector(".scroll").scrollWidth <=
              document.querySelector(".scroll").clientWidth,
        ),
        true,
      );
    await check();
    await page.locator(".scope").click();
    await page.getByRole("button", { name: "مشاهدهٔ منابع" }).click();
    await page.locator(".page a.source").first().waitFor();
    const overview = await (
      await page.request.get("http://127.0.0.1:8010/api/v1/overview")
    ).json();
    if (overview.topic_model) {
      await page
        .locator("#research-input")
        .fill("مستاجر اجاره ملک را پرداخت نکرده است");
      await page.getByRole("button", { name: "پیش‌بینی موضوع" }).click();
      await page.getByText(/اطمینان مدل [۰-۹]|موضوع روشن نیست/).waitFor();
    }
    await check();
    for (const route of [
      "overview",
      "categories",
      "reports",
      "settings",
      "chat",
    ]) {
      await menuForRoute();
      const name = {
        overview: "نمای کلی",
        categories: "دسته‌بندی‌های حقوقی",
        reports: "گزارش‌ها",
        settings: "تنظیمات",
        chat: "گفت‌وگوی حقوقی",
      }[route];
      await page.getByRole("button", { name, exact: true }).click();
      await page.waitForURL("**/#/" + route);
      if (route === "reports") {
        await page.locator("a[href='/api/v1/survey']").waitFor();
        const report = page.waitForEvent("download");
        await page.locator("a[href='/api/v1/report']").click();
        assert.equal((await report).suggestedFilename(), "dadban-report-fa.md");
        const download = page.waitForEvent("download");
        await page.locator("a[href='/api/v1/survey']").click();
        assert.equal(
          (await download).suggestedFilename(),
          "dadban-survey-fa.md",
        );
      }
      await check();
    }
    async function menuForRoute() {
      if (width < 761) await page.locator("header .mobile").click();
    }
    await page.waitForSelector(".suggestions button");
    await page.screenshot({ path: "/tmp/dadban-" + width + ".png" });
    await page.locator(".suggestions button").first().click();
    await page.getByRole("button", { name: "کانادا", exact: true }).click();
    await page.locator(".references a").waitFor();
    await page.getByRole("combobox").click();
    await page.getByRole("option", { name: "خانواده" }).click();
    const menu = async () => {
      if (width < 761) await page.locator("header .mobile").click();
    };
    await menu();
    await page.getByRole("button", { name: "گفت‌وگوی جدید" }).click();
    await page.locator(".suggestions").waitFor();
    await page.locator("textarea").fill("مبنای طلاق در ایران چیست؟");
    await page.locator("textarea").press("Enter");
    await page.getByText("محدودیت منابع").waitFor();
    await menu();
    await page.getByRole("button", { name: "ارزیابی عملکرد مدل" }).click();
    await page
      .getByText(overview.evaluation?.run ?? "هنوز ارزیابی انجام نشده است.", {
        exact: false,
      })
      .waitFor();
    await check();
    await menu();
    await page.getByRole("button", { name: "تنظیمات" }).click();
    await page.getByText("پاک کردن همهٔ گفت‌وگوها").click();
    await page.getByRole("button", { name: "حذف همه" }).click();
    await page.locator(".suggestions").waitFor();
    assert.equal(await page.locator(".thread").count(), 0);
    // Mock only this isolated page. Never publish fixture scores or participant data.
    await page.route("**/api/v1/overview", async (route) => {
      const response = await route.fetch();
      const overview = await response.json();
      overview.evaluation = {
        run: "UI unit test",
        metrics: { accuracy: 0 },
        counts: { accuracy: 1 },
        details: {
          target: "category",
          correct: 0,
          accuracy_wilson_95: [0, 79.35],
          errors: [{ expected: "family", predicted: "ip", count: 1 }],
          classes: {
            family: { precision: 0, recall: 0, "f1-score": 0, support: 1 },
          },
          calibration: [{ count: 1, bin: 9, confidence: 0.99, accuracy: 0 }],
        },
      };
      await route.fulfill({ response, json: overview });
    });
    await page.reload();
    await page.waitForSelector(".suggestions");
    await menu();
    await page.getByRole("button", { name: "ارزیابی عملکرد مدل" }).click();
    await page.getByText("کالیبراسیون مدل", { exact: true }).waitFor();
    await page.getByText("محقق نشد", { exact: true }).waitFor();
    assert.equal(
      await page.getByText("ارزیابی نشده", { exact: true }).count(),
      2,
    );
    await check();
    assert.deepEqual(errors, []);
    console.log("passed", width);
    await page.close();
  }
} finally {
  await browser.close();
}
