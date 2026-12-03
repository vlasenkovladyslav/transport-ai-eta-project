import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from eta_ai_prototype import train_model, predict_eta

class TestETAPrototype(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.metrics = train_model()

    def test_valid_prediction(self):
        out = predict_eta(self.model, 5.0, 30.0, 1.2, 3)
        self.assertEqual(out["status"], "predicted")
        self.assertGreater(out["eta_minutes"], 0)

    def test_stale_gps_fallback(self):
        out = predict_eta(self.model, 5.0, 30.0, 1.2, 3, gps_fresh=False, schedule_eta=14)
        self.assertEqual(out["status"], "fallback")
        self.assertEqual(out["eta_minutes"], 14)

    def test_zero_speed_rejected(self):
        out = predict_eta(self.model, 5.0, 0.0, 1.2, 3, schedule_eta=14)
        self.assertEqual(out["status"], "fallback")

    def test_out_of_training_range_rejected(self):
        out = predict_eta(self.model, 25.0, 30.0, 1.2, 3, schedule_eta=14)
        self.assertEqual(out["status"], "fallback")

    def test_missing_value_rejected(self):
        out = predict_eta(self.model, None, 30.0, 1.2, 3, schedule_eta=14)
        self.assertEqual(out["status"], "fallback")

if __name__ == "__main__":
    unittest.main()
