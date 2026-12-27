"""
API tests against a real, throwaway MySQL database.

    TEST_MYSQL_HOST=127.0.0.1 TEST_MYSQL_PASSWORD=... python -m unittest discover tests -v

Optional: TEST_MYSQL_PORT, TEST_MYSQL_USER. Never point these at production:
the tests create a database and drop it afterwards.
"""
import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid

import pymysql

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAUD = {"Time": 43200, "Amount": 12500, "V1": -3.05, "V4": 3.24, "V14": -9.47, "V17": -18.3}


@unittest.skipUnless(os.getenv("TEST_MYSQL_HOST"), "set TEST_MYSQL_HOST to run")
class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = {
            "host": os.environ["TEST_MYSQL_HOST"],
            "port": int(os.getenv("TEST_MYSQL_PORT", "3306")),
            "user": os.getenv("TEST_MYSQL_USER", "root"),
            "password": os.environ["TEST_MYSQL_PASSWORD"],
        }
        cls.name = "fg_test_" + uuid.uuid4().hex[:8]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.env = {
            **os.environ,
            "MYSQLHOST": cls.db["host"], "MYSQLPORT": str(cls.db["port"]),
            "MYSQLUSER": cls.db["user"], "MYSQLPASSWORD": cls.db["password"],
            "MYSQLDATABASE": cls.name, "SECRET_KEY": "test-key",
            "ADMIN_PASSWORD": "admin-pass", "ALLOWED_ORIGINS": "https://front.example",
        }
        cls.start()
        cls.addClassCleanup(cls.drop)
        cls.addClassCleanup(cls.stop)

    @classmethod
    def start(cls):
        cls.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--port", str(cls.port)],
            cwd=ROOT, env=cls.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(180):
            try:
                cls.call("/api/health")
                return
            except urllib.error.URLError:
                time.sleep(1)
        cls.server.kill()
        raise RuntimeError("server did not start")

    @classmethod
    def stop(cls):
        cls.server.terminate()
        cls.server.wait(30)

    @classmethod
    def drop(cls):
        conn = pymysql.connect(**cls.db)
        with conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{cls.name}`")
        conn.close()

    @classmethod
    def call(cls, path, body=None, token=None, method=None, headers=None):
        headers = {"Content-Type": "application/json", **(headers or {})}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"http://127.0.0.1:{cls.port}{path}", headers=headers, method=method,
            data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw, r.headers
        except urllib.error.HTTPError as e:
            raw = e.read()
            return e.code, json.loads(raw) if raw.startswith(b"{") else raw, e.headers

    def login(self, email="admin@fraudguard.ai", password="admin-pass"):
        status, body, _ = self.call("/api/auth/login", {"email": email, "password": password})
        self.assertEqual(status, 200)
        return body["access_token"]

    def test_1_empty_history_has_no_samples(self):
        token = self.login()
        self.assertEqual(self.call("/api/transactions", token=token)[1]["total"], 0)
        stats = self.call("/api/stats", token=token)[1]
        self.assertEqual(
            (stats["total_transactions"], stats["fraud_rate"], stats["amount_blocked"], stats["top_alerts"]),
            (0, 0, 0, []))

    def test_2_register_and_login(self):
        user = {"username": "tester", "email": "t@example.com", "password": "secret1", "full_name": "Test User"}
        self.assertEqual(self.call("/api/auth/signup", user)[0], 201)
        self.assertEqual(self.call("/api/auth/signup", user)[0], 400)
        self.assertEqual(self.call("/api/auth/login", {"email": user["email"], "password": "bad"})[0], 401)
        token = self.login(user["email"], "secret1")
        self.assertEqual(self.call("/api/auth/me", token=token)[1]["username"], "tester")
        self.assertEqual(self.call("/api/auth/users", token=token)[0], 403)
        self.assertEqual(self.call("/api/auth/users", token=self.login())[0], 200)

    def test_3_prediction_routes_are_saved(self):
        token = self.login()
        for path, body in [("/api/predict", FRAUD), ("/api/predict/card", {"card_number": "4532015112830366", "amount": 250}),
                           ("/api/predict/batch", {"transactions": [FRAUD, {"Time": 1, "Amount": 5}]})]:
            self.assertEqual(self.call(path, body)[0], 401, path)
            self.assertEqual(self.call(path, body, token=token)[0], 200, path)
        history = self.call("/api/transactions", token=token)[1]
        self.assertEqual(history["total"], 4)
        stats = self.call("/api/stats", token=token)[1]
        fraud = [t for t in history["transactions"] if t["is_fraud"]]
        self.assertGreaterEqual(len(fraud), 2)
        self.assertEqual(stats["total_transactions"], 4)
        self.assertEqual(stats["fraud_detected"], len(fraud))
        self.assertAlmostEqual(stats["amount_blocked"], sum(t["amount"] for t in fraud), 2)
        self.assertEqual(sum(h["normal"] + h["fraud"] for h in stats["hourly_breakdown"]), 4)
        self.assertTrue(stats["top_alerts"][0]["reasons"])
        self.assertEqual(self.call("/api/model/metrics", token=token)[0], 200)

    def test_4_filter_search_paging(self):
        token = self.login()
        get = lambda q: self.call("/api/transactions?" + urllib.parse.urlencode(q), token=token)[1]
        self.assertTrue(all(t["status"] == "fraud" for t in get({"status": "fraud"})["transactions"]))
        self.assertEqual(get({"search": "0366"})["total"], 1)
        self.assertEqual(get({"search": "%"})["total"], 0)
        first, second = get({"limit": 2})["transactions"], get({"limit": 2, "offset": 2})["transactions"]
        self.assertEqual(len({t["id"] for t in first + second}), 4)

    def test_5_card_id_is_masked(self):
        token = self.login()
        for raw in ["4532015112830366", "4532 0151 1283 0366", "card 4532-0151-1283-0366"]:
            card = self.call("/api/predict", {**FRAUD, "card_id": raw}, token=token)[1]["card"]
            self.assertEqual(card, "4532-****-0366")
        card = self.call("/api/predict", {**FRAUD, "card_id": "<img src=x onerror=alert(1)>"}, token=token)[1]["card"]
        self.assertNotIn("<", card)

    def test_6_history_survives_restart(self):
        before = self.call("/api/transactions?limit=500", token=self.login())[1]
        self.stop()
        type(self).start()
        after = self.call("/api/transactions?limit=500", token=self.login())[1]
        self.assertGreater(before["total"], 0)
        self.assertEqual(before, after)

    def test_7_cors_and_health(self):
        for origin, allowed in [("https://front.example", "https://front.example"), ("https://evil.example", None)]:
            headers = self.call("/api/auth/login", method="OPTIONS",
                                headers={"Origin": origin, "Access-Control-Request-Method": "POST"})[2]
            self.assertEqual(headers.get("access-control-allow-origin"), allowed)
        self.assertEqual(self.call("/api/health")[1]["database"], "ok")


if __name__ == "__main__":
    unittest.main()
