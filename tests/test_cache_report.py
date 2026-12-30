"""tools/cache-report.py reads event logs of any age."""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPORT = Path(__file__).resolve().parent.parent / "tools" / "cache-report.py"


class OldStartWords(unittest.TestCase):
    def test_a_start_in_the_old_words_counts_as_the_new_word(self):
        logs = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, logs)
        now = time.time()
        rows = [{"event": "request", "ts": now - i, "started": word}
                for i, word in enumerate(("warm slot", "slot", "saved prompt"))]
        (logs / f"cache-events-{time.strftime('%Y%m%d')}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        said = subprocess.run([sys.executable, str(REPORT), "--dir", str(logs)],
                              capture_output=True, text=True, check=True).stdout
        self.assertIn("started from:  slot=2  opening=1", said)


if __name__ == "__main__":
    unittest.main()
