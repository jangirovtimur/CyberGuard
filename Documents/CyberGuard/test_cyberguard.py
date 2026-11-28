"""
test_cyberguard.py — CyberGuard
---------------------------------
Unit tests for feature extraction, model loading, and the Flask API.

Run:
    python test_cyberguard.py
"""

import sys
import os
import json
import pickle
import unittest

# Add the project root so imports work
sys.path.insert(0, os.path.dirname(__file__))

from feature_extraction import extract_features, get_feature_names, get_feature_descriptions


class TestFeatureExtraction(unittest.TestCase):

    def test_feature_count(self):
        """extract_features must always return exactly 12 features."""
        feats = extract_features("https://www.google.com")
        self.assertEqual(len(feats), 12, "Expected 12 features")

    def test_https_flag_on(self):
        """Feature index 5 should be 1 for an https URL."""
        feats = extract_features("https://www.example.com")
        self.assertEqual(feats[5], 1)

    def test_https_flag_off(self):
        """Feature index 5 should be 0 for an http URL."""
        feats = extract_features("http://www.example.com")
        self.assertEqual(feats[5], 0)

    def test_ip_address_detected(self):
        """Feature index 6 should be 1 when URL contains a bare IP."""
        feats = extract_features("http://192.168.1.100/login.php")
        self.assertEqual(feats[6], 1)

    def test_ip_address_absent(self):
        """Feature index 6 should be 0 for a normal domain URL."""
        feats = extract_features("https://www.google.com")
        self.assertEqual(feats[6], 0)

    def test_at_symbol_detected(self):
        """Feature index 9 should be 1 when '@' is present."""
        feats = extract_features("http://attacker.com@victim.com/login")
        self.assertEqual(feats[9], 1)

    def test_at_symbol_absent(self):
        """Feature index 9 should be 0 for a normal URL."""
        feats = extract_features("https://www.amazon.com/products")
        self.assertEqual(feats[9], 0)

    def test_suspicious_words_phishing(self):
        """Suspicious word count (index 8) should be high for phishing URL."""
        url = "http://secure-login-verify-account.xyz/update"
        feats = extract_features(url)
        self.assertGreater(feats[8], 0, "Should detect suspicious words")

    def test_suspicious_words_clean(self):
        """Suspicious word count should be low for a clean URL."""
        feats = extract_features("https://www.wikipedia.org/wiki/Python")
        # 'python' is not in suspicious words
        self.assertEqual(feats[8], 0)

    def test_url_length(self):
        """Feature index 0 should equal len(url) for http-prefixed URLs."""
        url = "https://www.example.com"
        feats = extract_features(url)
        self.assertEqual(feats[0], len(url))

    def test_no_scheme_handled(self):
        """URLs without http:// scheme should still be parsed without error."""
        feats = extract_features("example.com/page")
        self.assertEqual(len(feats), 12)

    def test_malformed_url_handled(self):
        """Malformed or empty-ish input should not raise an exception."""
        try:
            feats = extract_features("not-a-valid-url-!!!!")
            self.assertEqual(len(feats), 12)
        except Exception as e:
            self.fail(f"extract_features raised {e} on malformed URL")

    def test_long_url_has_high_length(self):
        """A very long URL should return a high length feature."""
        url = "http://" + "a" * 300 + ".com"
        feats = extract_features(url)
        self.assertGreater(feats[0], 100)

    def test_query_params_counted(self):
        """Parameter count (index 10) should reflect actual parameters."""
        url = "https://example.com/search?q=test&page=1&sort=asc"
        feats = extract_features(url)
        self.assertEqual(feats[10], 3)

    def test_feature_names_count(self):
        """get_feature_names should return 12 names."""
        self.assertEqual(len(get_feature_names()), 12)

    def test_feature_descriptions_count(self):
        """get_feature_descriptions should return 12 descriptions."""
        self.assertEqual(len(get_feature_descriptions()), 12)

    def test_subdomain_count(self):
        """Subdomain count (index 4) should count correctly."""
        # mail.secure.example.com → www stripped → secure.example.com → 1 extra part
        feats = extract_features("http://mail.secure.example.com/page")
        # parts after www-strip: mail.secure.example.com → 4 parts → 4-2=2 subdomains
        self.assertGreaterEqual(feats[4], 1)

    def test_dot_count(self):
        """Dot count (index 1) should equal the actual number of dots."""
        url = "https://sub.sub2.example.com"
        feats = extract_features(url)
        self.assertEqual(feats[1], url.count("."))


class TestModelFiles(unittest.TestCase):

    def test_model_file_exists(self):
        """knn_model.pkl should exist after training."""
        path = "model/knn_model.pkl"
        if not os.path.exists(path):
            self.skipTest("Model not trained yet — run train_model.py first.")
        self.assertTrue(os.path.exists(path))

    def test_scaler_file_exists(self):
        """scaler.pkl should exist after training."""
        path = "model/scaler.pkl"
        if not os.path.exists(path):
            self.skipTest("Model not trained yet — run train_model.py first.")
        self.assertTrue(os.path.exists(path))

    def test_model_loads(self):
        """Model should load from disk without errors."""
        path = "model/knn_model.pkl"
        if not os.path.exists(path):
            self.skipTest("Model not trained yet.")
        with open(path, "rb") as f:
            model = pickle.load(f)
        self.assertIsNotNone(model)

    def test_scaler_loads(self):
        """Scaler should load from disk without errors."""
        path = "model/scaler.pkl"
        if not os.path.exists(path):
            self.skipTest("Scaler not trained yet.")
        with open(path, "rb") as f:
            scaler = pickle.load(f)
        self.assertIsNotNone(scaler)

    def test_metrics_file_exists(self):
        """metrics.json should contain expected keys."""
        path = "model/metrics.json"
        if not os.path.exists(path):
            self.skipTest("Metrics file not found — run train_model.py first.")
        with open(path, "r") as f:
            m = json.load(f)
        for key in ["accuracy", "precision", "recall", "f1_score", "k"]:
            self.assertIn(key, m, f"Missing key: {key}")

    def test_model_predicts(self):
        """Model should predict without error on a sample feature vector."""
        model_path  = "model/knn_model.pkl"
        scaler_path = "model/scaler.pkl"
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            self.skipTest("Model not trained yet.")

        import numpy as np
        with open(model_path, "rb")  as f: model  = pickle.load(f)
        with open(scaler_path, "rb") as f: scaler = pickle.load(f)

        url = "https://www.google.com"
        feats = extract_features(url)
        X = np.array(feats, dtype=float).reshape(1, -1)
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)
        self.assertIn(prediction[0], [0, 1])


class TestFlaskAPI(unittest.TestCase):

    def setUp(self):
        """Import the Flask app and create a test client."""
        # Only run if model is trained
        if not os.path.exists("model/knn_model.pkl"):
            self.skipTest("Model not trained yet — run train_model.py first.")
        import app as cyberguard_app
        cyberguard_app.app.config["TESTING"] = True
        self.client = cyberguard_app.app.test_client()

    def test_homepage_returns_200(self):
        """GET / should return 200."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_scanner_page_returns_200(self):
        """GET /scanner should return 200."""
        resp = self.client.get("/scanner")
        self.assertEqual(resp.status_code, 200)

    def test_ml_page_returns_200(self):
        """GET /machine_learning should return 200."""
        resp = self.client.get("/machine_learning")
        self.assertEqual(resp.status_code, 200)

    def test_stats_page_returns_200(self):
        """GET /statistics should return 200."""
        resp = self.client.get("/statistics")
        self.assertEqual(resp.status_code, 200)

    def test_about_page_returns_200(self):
        """GET /about should return 200."""
        resp = self.client.get("/about")
        self.assertEqual(resp.status_code, 200)

    def test_api_analyse_valid_url(self):
        """POST /api/analyse with a valid URL should return a result."""
        resp = self.client.post(
            "/api/analyse",
            json={"url": "https://www.google.com"},
            content_type="application/json"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("risk_level", data)
        self.assertIn(data["risk_level"], ["legitimate", "suspicious", "phishing"])

    def test_api_analyse_phishing_url(self):
        """POST /api/analyse with a phishing-like URL should return a result."""
        resp = self.client.post(
            "/api/analyse",
            json={"url": "http://192.168.1.1/secure-login-verify.php?token=abc"},
            content_type="application/json"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("risk_level", data)

    def test_api_analyse_no_url(self):
        """POST /api/analyse with no URL should return 400."""
        resp = self.client.post(
            "/api/analyse",
            json={},
            content_type="application/json"
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_analyse_empty_url(self):
        """POST /api/analyse with an empty string should return 400."""
        resp = self.client.post(
            "/api/analyse",
            json={"url": ""},
            content_type="application/json"
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_metrics(self):
        """GET /api/metrics should return JSON with accuracy."""
        resp = self.client.get("/api/metrics")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("accuracy", data)

    def test_api_stats(self):
        """GET /api/stats should return session counts."""
        resp = self.client.get("/api/stats")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("total", data)
        self.assertIn("legitimate", data)
        self.assertIn("phishing", data)

    def test_api_history(self):
        """GET /api/history should return a list."""
        resp = self.client.get("/api/history")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIsInstance(data, list)


if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureExtraction))
    suite.addTests(loader.loadTestsFromTestCase(TestModelFiles))
    suite.addTests(loader.loadTestsFromTestCase(TestFlaskAPI))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
