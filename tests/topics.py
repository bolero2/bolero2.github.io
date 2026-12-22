"""Build docs first, then run with Playwright and Chrome."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run(base, shots=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 850})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base)
        strip = page.locator(".topic-strip")
        topics = page.locator("#middle")
        rows = page.locator(".row:visible")
        expect(strip).to_be_hidden()
        page.click('.filters button[value="ML"]')
        expect(strip).to_be_visible()
        assert not page.locator('#leaf, [data-leaf]').count()
        assert page.locator("#middle button").count() > 2
        if shots:
            page.screenshot(path=shots / "index.png")
        for w in [320, 390, 768, 1024, 1440]:
            page.set_viewport_size({"width": w, "height": 810})
            assert page.evaluate("document.documentElement.scrollWidth") <= w
            gaps = topics.evaluate("""el => [...el.children].slice(1).map(b =>
                b.offsetLeft - b.previousElementSibling.offsetLeft - b.previousElementSibling.offsetWidth)""")
            assert all(abs(g-12) <= 1 for g in gaps)
            if w == 390:
                if shots:
                    page.screenshot(path=shots / "narrow.png")
                page.click("#next-topic")
                page.wait_for_function("document.querySelector('#middle').scrollLeft > 100")
                page.click("#prev-topic")
                page.wait_for_function("document.querySelector('#middle').scrollLeft < 2")
        topics.get_by_role("button", name="모델 분석", exact=True).click()
        expect(rows.locator("small").first).to_have_text("AI / 연구 › 모델 분석")
        page.reload()
        expect(topics.locator('[aria-pressed="true"]')).to_have_text("모델 분석")
        page.click('.row[href="/posts/model-atlas-errors/"]')
        expect(page.locator("article .k")).to_have_text("← AI / 연구 › 모델 분석")
        expect(page.locator(".series-card li")).to_have_count(2)
        page.click("article .k")
        expect(topics.locator('[aria-pressed="true"]')).to_have_text("모델 분석")
        page.click("#reset")
        page.select_option("#series-filter", "RustFS 개발기")
        expect(rows).to_have_count(3)
        expect(rows.first).to_have_attribute("href", "/posts/rustfs-s3/")
        page.select_option("#sort", "title-desc")
        page.reload()
        expect(page.locator("#sort")).to_have_value("title-desc")
        expect(rows).to_have_count(3)
        page.click('.row[href="/posts/rustfs-ftps-amqp/"]')
        box = page.locator(".series-card")
        expect(box.locator("li [aria-current]")).to_contain_text("FTPS")
        assert box.bounding_box()["x"] + box.bounding_box()["width"] < page.locator("article").bounding_box()["x"]
        if shots:
            page.screenshot(path=shots / "series.png")
        page.set_viewport_size({"width": 390, "height": 800})
        expect(box.locator("ol")).to_be_hidden()
        box.locator("summary").click()
        expect(box.locator("ol")).to_be_visible()
        if shots:
            page.screenshot(path=shots / "smallcard.png")
        box.locator("li a").first.click()
        expect(page.locator("article h1")).to_contain_text("MinIO")
        page.goto(base+"posts/kl-divergence/")
        box.locator("summary").click()
        expect(box.locator("li")).to_have_count(7)
        box.locator(".series-all").click()
        expect(rows).to_have_count(7)
        page.fill('input[type="search"]', 'MNIST')
        # The full-text index loads asynchronously on the first search.
        expect(rows.first).to_be_visible(timeout=15000)
        assert 0 < rows.count() < 7
        page.click("#reset")
        expect(strip).to_be_hidden()
        for name, chapters in [("Agent Project Kit", 3), ("Agentic QA 개발기", 4), ("pg_lake 도입기", 4),
                               ("이미지 검색 개발기", 2), ("VLM 자동 라벨링 개발기", 2),
                               ("Model Atlas 개발기", 2), ("파일 업로드 개발기", 4)]:
            page.select_option("#series-filter", name)
            numbers = rows.evaluate_all("rs => rs.map(r => Number(r.dataset.number))")
            assert numbers == list(range(1, chapters + 1)), name
        page.goto(base + "posts/dataset-snapshot/")
        assert page.locator(".series-card").count() == 0
        page.goto(base + "posts/kubeflow-gpu/")
        page.locator('.meta a[href="/posts/kubeflow-medium/"]').click()
        expect(page.locator("article h1")).to_have_text("k8s/kubeflow pipeline gpu in on-premise")
        expect(page.locator('.meta a[href="/posts/kubeflow-gpu/"]')).to_be_visible()
        page.goto(base + "posts/gan-loss/")
        assert page.locator("article h1").text_content().endswith("대해서 ")
        expect(page.locator("figcaption a")).to_have_count(3)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[1] / "docs"
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=docs)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        run(f"http://127.0.0.1:{server.server_port}/")
