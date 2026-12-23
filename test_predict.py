import unittest
from predict import route

class RouteTests(unittest.TestCase):
    threshold = {"confidence": .5, "margin": .2}
    def test_high_confidence(self):
        r = route([.83,.03,.03,.03,.03,.03,.02], self.threshold)
        self.assertEqual(r["label"], "exam")
        self.assertTrue(r["accepted"])
    def test_unknown(self):
        r = route([.25,.03,.03,.03,.03,.03,.6], self.threshold)
        self.assertEqual(r["label"], "review_required")
    def test_ambiguous(self):
        r = route([.4,.35,.05,.05,.05,.05,.05], self.threshold)
        self.assertFalse(r["accepted"])
    def test_low_margin(self):
        r = route([.52,.47,.002,.002,.002,.002,.002], self.threshold)
        self.assertFalse(r["accepted"])

if __name__ == "__main__":
    unittest.main()
