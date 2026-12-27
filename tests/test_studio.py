from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.studio import app, r


class StudioTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        patcher = patch.object(r,"BASE",root)
        patcher.start()
        self.addCleanup(patcher.stop)
        r.write(root/"registry.json",{"repos":{"x/y":{"commit":"abc","snapshot":"snap"}}})
        (root/"snap").mkdir()
        r.write(root/"snap/files.json",{"a.py":{"content":"ok"}})
        self.c = TestClient(app)
        self.addCleanup(self.c.close)

    def test_list(self):
        self.assertEqual(self.c.get("/api/files?repo=x/y").json()["paths"],["a.py"])

    def test_read(self):
        self.assertEqual(self.c.get("/api/files?repo=x/y&path=a.py").json()["content"],"ok")

    def test_unindexed(self):
        self.assertEqual(self.c.get("/api/files?repo=x/y&path=../.env").status_code,404)

    def test_changed(self):
        self.assertEqual(self.c.get("/api/files?repo=x/y&revision=old").status_code,409)

    def test_unknown(self):
        self.assertEqual(self.c.get("/api/files?repo=x/z").status_code,404)
