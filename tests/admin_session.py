"""Run after building docs, with Playwright and Chrome. GitHub is mocked."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def run(base):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        context = browser.new_context(viewport={"width": 390, "height": 844})
        page = context.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        user = {"login": "kslej", "id": 41134624}
        project = {"owner": dict(user), "permissions": {"push": True}, "default_branch": "master"}
        calls = []
        token = "github_pat_" + "mock_only"

        def github(route):
            req = route.request
            assert req.method == "GET"
            assert req.headers["authorization"] == "Bearer " + token
            calls.append(req.url)
            if req.url.endswith("/user"):
                route.fulfill(json=user)
            else:
                assert req.url.endswith("/repos/kslej/kslej.github.io")
                route.fulfill(json=project)

        context.route("https://api.github.com/**", github)
        page.goto(base + "admin/")
        field = page.locator("#credential")
        panel = page.locator("#workspace")

        def sign_in():
            expect(field).to_be_enabled()
            field.fill(token)
            page.locator("#login button").click()
            expect(panel).to_be_visible()

        sign_in()
        assert token not in page.evaluate("JSON.stringify([sessionStorage,localStorage])")
        page.locator("#new").click()
        page.locator("#title").fill("세션 테스트")
        assert not page.locator("#leaf").count()
        page.fill("#middle", "모델 분석")
        choice = page.locator("#series-choice")
        choice.select_option(label="RustFS 개발기")
        expect(page.locator("#series")).to_have_value("RustFS 개발기")
        choice.select_option(label="＋ 새 시리즈 만들기")
        page.fill("#series", "새 개발기")
        page.fill("#order", "2")
        body = page.locator("#body")
        chart = page.locator("#render .diagram img")
        body.fill("~~~mermaid\nflowchart TD\nA --> B\n~~~")
        expect(chart).to_be_visible(timeout=12000)
        body.fill("```mermaid\nsequenceDiagram\nA->>B: 확인\n```")
        expect(chart).to_be_visible()
        body.fill("~~~mermaid\ninvalid chart\n~~~")
        expect(page.locator("#render figcaption")).to_contain_text("문법")
        expect(page.locator("#render pre")).to_contain_text("invalid chart")
        expect(page.locator("#mode")).to_contain_text("임시 저장됨")
        page.reload()
        expect(panel).to_be_visible()
        expect(page.locator("#drafts")).to_contain_text("세션 테스트")
        page.locator("#drafts button").first.click()
        expect(page.locator("#series")).to_have_value("새 개발기")
        expect(page.locator("#order")).to_have_value("2")
        expect(page.locator("#middle")).to_have_value("모델 분석")
        page.click("#back")
        assert len(calls) == 4
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.locator("#logout").click()
        expect(field).to_be_visible()
        page.reload()
        expect(field).to_be_enabled()
        assert len(calls) == 4

        page.locator("#remember").uncheck()
        sign_in()
        page.reload()
        expect(field).to_be_enabled()
        assert len(calls) == 6
        page.locator("#remember").check()
        sign_in()
        expect(page.locator("#drafts")).to_contain_text("세션 테스트")
        user["login"] = "previous-name"
        page.reload()
        expect(page.locator("#notice")).to_contain_text("kslej")
        expect(panel).to_be_hidden()
        user["login"] = "kslej"
        sign_in()
        user["id"] = 0
        page.reload()
        expect(page.locator("#notice")).to_contain_text("kslej")
        expect(panel).to_be_hidden()
        user["id"] = 41134624
        sign_in()
        project["permissions"]["push"] = False
        page.reload()
        expect(page.locator("#notice")).to_contain_text("쓰기 권한")
        expect(panel).to_be_hidden()
        project["permissions"]["push"] = True
        sign_in()
        before = len(calls)
        page.clock.set_fixed_time(page.evaluate("Date.now() + 3601000"))
        page.reload()
        expect(field).to_be_enabled()
        expect(panel).to_be_hidden()
        assert len(calls) == before
        assert not errors, errors
        browser.close()
        print("Passed: reload, logout, opt-out, account, write access, expiry")


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[1] / "docs"
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=docs)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        run(f"http://127.0.0.1:{server.server_port}/")
