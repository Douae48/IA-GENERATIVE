import ast
from pathlib import Path
import unittest
class TestSyntax(unittest.TestCase):
    def test_python(self):
        root=Path(__file__).resolve().parents[1]
        for p in [root/'app.py',* (root/'src').glob('*.py')]:
            ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    def test_clean(self):
        from src.preprocessing import clean
        self.assertEqual(clean('Example\n5',5),'Example')
if __name__=='__main__': unittest.main()
