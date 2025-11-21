"""
Comprehensive test suite for the HealthCheck API
Run with: python test_api.py
"""

import unittest
import requests
import json
import time
from datetime import datetime

class TestHealthCheckAPI(unittest.TestCase):
    """Test suite for HealthCheck API"""

    BASE_URL = 'http://localhost:5001'

    @classmethod
    def setUpClass(cls):
        """Setup before all tests"""
        print("\n" + "="*70)
        print("Starting HealthCheck API Test Suite")
        print("="*70)

        # Check if API is running
        try:
            response = requests.get(f"{cls.BASE_URL}/health", timeout=5)
            if response.status_code != 200:
                raise Exception("API not healthy")
            print("✓ API is running and healthy")
        except Exception as e:
            print(f"✗ API is not running or not healthy: {e}")
            print("Please start the API server first: python api_enhanced.py")
            raise

    def setUp(self):
        """Setup before each test"""
        self.session = requests.Session()

    def tearDown(self):
        """Cleanup after each test"""
        self.session.close()

    # Health Check Tests
    def test_01_home_endpoint(self):
        """Test home endpoint returns correct info"""
        print("\n[TEST] Home endpoint...")
        response = self.session.get(f"{self.BASE_URL}/")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data['status'], 'ok')
        self.assertIn('version', data)
        self.assertIn('endpoints', data)
        print("✓ Home endpoint working")

    def test_02_health_endpoint(self):
        """Test health check endpoint"""
        print("\n[TEST] Health check endpoint...")
        response = self.session.get(f"{self.BASE_URL}/health")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn('status', data)
        self.assertIn('model_loaded', data)
        self.assertIn('timestamp', data)
        print(f"✓ Health check working - Status: {data['status']}")

    # Single Prediction Tests
    def test_03_predict_covid_factual(self):
        """Test prediction for factual COVID statement"""
        print("\n[TEST] Predicting factual COVID statement...")

        text = "CDC recommends wearing masks in crowded indoor settings to reduce COVID-19 transmission."
        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn('prediction', data)
        self.assertIn('confidence', data)
        self.assertIn('explanation', data)
        self.assertTrue(0 <= data['confidence'] <= 1)

        print(f"✓ Prediction: {data['prediction']} ({data['confidence']:.2%})")

    def test_04_predict_covid_misinfo(self):
        """Test prediction for COVID misinformation"""
        print("\n[TEST] Predicting COVID misinformation...")

        text = "COVID is a hoax created to control people with microchips in vaccines"
        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data['prediction'], 'fake')
        self.assertGreater(data['confidence'], 0.6)
        print(f"✓ Correctly identified as misinformation ({data['confidence']:.2%})")

    def test_05_predict_non_covid(self):
        """Test prediction for non-COVID content"""
        print("\n[TEST] Predicting non-COVID content...")

        text = "The weather is beautiful today, perfect for a picnic!"
        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn('prediction', data)
        print(f"✓ Prediction for non-COVID: {data['prediction']}")

    def test_06_predict_with_sentiment(self):
        """Test prediction with sentiment analysis"""
        print("\n[TEST] Predicting with sentiment analysis...")

        text = "I'm so happy the vaccines are helping people stay safe!"
        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text, 'include_sentiment': True}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn('sentiment', data)
        self.assertIn('sentiment_scores', data)
        print(f"✓ Sentiment: {data['sentiment']}")

    # Input Validation Tests
    def test_07_empty_text(self):
        """Test error handling for empty text"""
        print("\n[TEST] Empty text validation...")

        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': ''}
        )

        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn('error', data)
        print("✓ Empty text correctly rejected")

    def test_08_missing_text_field(self):
        """Test error handling for missing text field"""
        print("\n[TEST] Missing text field validation...")

        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={}
        )

        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn('error', data)
        print("✓ Missing field correctly rejected")

    def test_09_invalid_json(self):
        """Test error handling for invalid JSON"""
        print("\n[TEST] Invalid JSON handling...")

        response = self.session.post(
            f"{self.BASE_URL}/predict",
            data='invalid json',
            headers={'Content-Type': 'application/json'}
        )

        self.assertEqual(response.status_code, 400)
        print("✓ Invalid JSON correctly rejected")

    def test_10_very_long_text(self):
        """Test error handling for very long text"""
        print("\n[TEST] Very long text validation...")

        text = "COVID " * 2000  # Very long text
        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )

        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn('error', data)
        print("✓ Long text correctly rejected")

    # Batch Prediction Tests
    def test_11_batch_prediction(self):
        """Test batch prediction endpoint"""
        print("\n[TEST] Batch prediction...")

        texts = [
            "CDC recommends COVID vaccines for all eligible individuals.",
            "COVID vaccines contain microchips to track people.",
            "The weather is nice today."
        ]

        response = self.session.post(
            f"{self.BASE_URL}/predict/batch",
            json={'texts': texts}
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data['count'], 3)
        self.assertEqual(len(data['predictions']), 3)
        print(f"✓ Batch prediction successful ({data['count']} texts)")

    def test_12_batch_empty_list(self):
        """Test batch prediction with empty list"""
        print("\n[TEST] Batch prediction with empty list...")

        response = self.session.post(
            f"{self.BASE_URL}/predict/batch",
            json={'texts': []}
        )

        self.assertEqual(response.status_code, 400)
        print("✓ Empty batch correctly rejected")

    def test_13_batch_too_many_texts(self):
        """Test batch prediction with too many texts"""
        print("\n[TEST] Batch prediction with too many texts...")

        texts = ["test text"] * 100  # More than limit
        response = self.session.post(
            f"{self.BASE_URL}/predict/batch",
            json={'texts': texts}
        )

        self.assertEqual(response.status_code, 400)
        print("✓ Oversized batch correctly rejected")

    # Performance Tests
    def test_14_response_time(self):
        """Test API response time"""
        print("\n[TEST] Response time...")

        text = "COVID vaccines are safe and effective."
        start = time.time()

        response = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )

        elapsed = time.time() - start

        self.assertEqual(response.status_code, 200)
        self.assertLess(elapsed, 5.0)  # Should respond within 5 seconds
        print(f"✓ Response time: {elapsed:.3f}s")

    def test_15_cache_performance(self):
        """Test that caching improves performance"""
        print("\n[TEST] Cache performance...")

        text = "Unique test text for caching " + str(time.time())

        # First request (not cached)
        start1 = time.time()
        response1 = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )
        time1 = time.time() - start1

        # Second request (should be cached)
        start2 = time.time()
        response2 = self.session.post(
            f"{self.BASE_URL}/predict",
            json={'text': text}
        )
        time2 = time.time() - start2

        self.assertEqual(response1.status_code, 200)
        self.assertEqual(response2.status_code, 200)

        data1 = response1.json()
        data2 = response2.json()

        self.assertFalse(data1.get('cached', False))
        self.assertTrue(data2.get('cached', False))

        print(f"✓ First request: {time1:.3f}s, Cached request: {time2:.3f}s")
        print(f"  Speedup: {time1/time2:.1f}x")

    # Statistics Tests
    def test_16_stats_endpoint(self):
        """Test statistics endpoint"""
        print("\n[TEST] Statistics endpoint...")

        response = self.session.get(f"{self.BASE_URL}/stats")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn('cache_size', data)
        self.assertIn('model_type', data)
        print(f"✓ Stats: Cache size={data['cache_size']}, Model={data['model_type']}")

    # Integration Tests
    def test_17_end_to_end_workflow(self):
        """Test complete workflow from multiple texts"""
        print("\n[TEST] End-to-end workflow...")

        test_cases = [
            {
                'text': 'CDC recommends mask-wearing in crowded areas.',
                'expected': 'real'
            },
            {
                'text': 'COVID vaccines contain microchips.',
                'expected': 'fake'
            },
            {
                'text': 'Beautiful weather today!',
                'expected': 'non_covid'
            }
        ]

        results = []
        for i, case in enumerate(test_cases):
            response = self.session.post(
                f"{self.BASE_URL}/predict",
                json={'text': case['text']}
            )

            self.assertEqual(response.status_code, 200)
            data = response.json()
            results.append({
                'text': case['text'][:50],
                'prediction': data['prediction'],
                'confidence': data['confidence']
            })

        print("✓ End-to-end workflow completed successfully")
        for i, result in enumerate(results):
            print(f"  {i+1}. {result['prediction']} ({result['confidence']:.2%}) - {result['text']}...")

def run_tests():
    """Run all tests with summary"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestHealthCheckAPI)

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*70)

    return result.wasSuccessful()

if __name__ == '__main__':
    success = run_tests()
    exit(0 if success else 1)
