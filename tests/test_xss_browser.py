"""
Loads the real page in Chromium with hostile names and emails and checks that
they are shown as text and never run. Needs playwright (requirements-dev.txt).
"""
import functools
import http.server
import json
import os
import socket
import threading
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

import test_api  # not "from ... import": that would run the API tests twice

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAN = "window.__xss=(window.__xss||0)+1"
NAMES = [
    f'<img src=x onerror="{RAN}">',
    f"<script>{RAN}</script>",
    f"');{RAN};//",                       # breaks out of an inline onclick string
    f'\\\');{RAN};//',
    f'"><svg onload="{RAN}"></svg>',
    f"&#39;);{RAN};//",
]
EMAIL = f'<img src=y onerror="{RAN}">@x.io'


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    api_url = ""

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.split("?")[0] != "/config.js":
            return super().do_GET()
        body = f"window.APP_CONFIG = {json.dumps({'API_URL': self.api_url})};".encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/javascript")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.getenv("TEST_MYSQL_HOST") and sync_playwright, "needs TEST_MYSQL_HOST and playwright")
class XssTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            front_port = s.getsockname()[1]
        cls.front = f"http://127.0.0.1:{front_port}"

        class Api(test_api.ApiTest):
            pass

        cls.api = Api
        Api.setUpClass()
        cls.addClassCleanup(Api.doClassCleanups)
        # restart so the page's origin is allowed
        Api.stop()
        Api.env = {**Api.env, "ALLOWED_ORIGINS": cls.front}
        Api.start()

        handler = type("H", (QuietHandler,), {"api_url": f"http://127.0.0.1:{Api.port}"})
        server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", front_port), functools.partial(handler, directory=os.path.join(ROOT, "static")))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)

        for i, name in enumerate(NAMES):
            status, _, _ = Api.call("/api/auth/signup", {
                "username": f"evil{i}", "full_name": name, "password": "secret1",
                "email": EMAIL if i == 0 else f"evil{i}@x.io"})
            assert status == 201, status

        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch()
        cls.addClassCleanup(cls.browser.close)

    def open_as(self, email, password):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.goto(self.front)
        page.fill("#loginEmail", email)
        page.fill("#loginPass", password)
        page.click("#loginBtn")
        page.wait_for_selector("#appShell", state="visible")
        return page

    def test_hostile_names_and_emails_are_only_text(self):
        page = self.open_as("admin@fraudguard.ai", "admin-pass")
        page.click('.nav-item[data-page="users"]')
        page.wait_for_selector(".user-card-item")
        for name in NAMES:
            self.assertEqual(page.locator(".uc-name", has_text=name).count() >= 1, True, name)
        self.assertIn(EMAIL, page.locator(".uc-email").all_inner_texts())
        self.assertEqual(page.locator("#usersGrid img, #usersGrid script, #usersGrid svg").count(), 0)

        # every button on every card: the confirm dialog shows the name as text
        seen = []
        page.on("dialog", lambda d: (seen.append(d.message), d.dismiss()))
        for name in NAMES:
            card = page.locator(".user-card-item").filter(has=page.locator(".uc-name", has_text=name)).first
            for act in ["role", "status", "delete"]:
                card.locator(f'[data-act="{act}"]').click()
                self.assertIn(name, seen[-1])
        page.wait_for_timeout(500)
        self.assertIsNone(page.evaluate("window.__xss"))

    def test_own_name_in_the_sidebar_is_only_text(self):
        page = self.open_as(EMAIL, "secret1")
        page.wait_for_timeout(500)
        self.assertEqual(page.locator("#userName").inner_text(), NAMES[0])
        self.assertIsNone(page.evaluate("window.__xss"))

    def test_next_account_on_the_same_browser_sees_no_leftovers(self):
        status, _, _ = self.api.call("/api/auth/signup", {
            "username": "clean", "full_name": "Clean User", "email": "clean@x.io", "password": "secret1"})
        self.assertEqual(status, 201)
        page = self.open_as("admin@fraudguard.ai", "admin-pass")
        page.click('.nav-item[data-page="predict"]')
        page.click("#cardCheckBtn")
        page.wait_for_selector("#resultContent .verdict-id")
        page.click('.nav-item[data-page="history"]')
        page.wait_for_selector("#txBody td >> text=TXN-")
        page.evaluate("doLogout()")
        page.wait_for_selector("#loginBtn", state="visible")
        self.assertNotIn("TXN-", page.content())
        page.fill("#loginEmail", "clean@x.io")
        page.fill("#loginPass", "secret1")
        page.click("#loginBtn")
        page.wait_for_selector("#appShell", state="visible")
        page.wait_for_timeout(1000)
        self.assertNotIn("TXN-", page.content())


if __name__ == "__main__":
    unittest.main()
