import unittest

from gate.api import accept, later


class TestGate(unittest.TestCase):
    def test_short_reply(self):
        self.assertFalse(accept(5, 20))

    def test_retry(self):
        self.assertFalse(later(3))
