import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from unit import test_router as router
import utils


class PresetProvisioning(unittest.TestCase):
    def setUp(self):
        self.first, self.second = Mock(), Mock()
        first, second = self.first, self.second

        class Presets:
            @staticmethod
            def first_model():
                return first

            @staticmethod
            def second_model():
                return second

        self.load = utils.ServerPreset.load_all
        patched = patch.object(utils, "ServerPreset", Presets)
        patched.start()
        self.addCleanup(patched.stop)

    def test_provisioning_uses_extended_deadline_and_stops_each_server(self):
        self.load()
        for server in (self.first, self.second):
            self.assertFalse(server.offline)
            server.start.assert_called_once_with(timeout_seconds=utils.DEFAULT_REQUEST_TIMEOUT)
            server.stop.assert_called_once_with()

    def test_failed_provisioning_stops_the_server_and_propagates_failure(self):
        self.first.start.side_effect = TimeoutError("provisioning deadline")
        with self.assertRaisesRegex(TimeoutError, "provisioning deadline"):
            self.load()
        self.first.stop.assert_called_once_with()
        self.second.start.assert_not_called()


class RouterCacheLocking(unittest.TestCase):
    def contender(self, path):
        code = """
import sys
from filelock import FileLock, Timeout
lock = FileLock(sys.argv[1])
try:
    lock.acquire(timeout=0)
except Timeout:
    sys.exit(73)
lock.release()
"""
        return subprocess.run([sys.executable, "-c", code, str(path)],
                              capture_output=True, text=True, timeout=30)

    def test_other_worker_is_excluded_through_server_cleanup(self):
        for failure in (None, "test", "cleanup"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                lock_path = Path(directory) / "router-download.lock"

                def stop():
                    result = self.contender(lock_path)
                    self.assertEqual(result.returncode, 73, result.stderr)
                    if failure == "cleanup":
                        raise RuntimeError("cleanup failed")

                server = Mock(stop=Mock(side_effect=stop))
                with patch.dict(os.environ, {"LLAMA_CACHE": directory}), patch.object(router, "server", server, create=True):
                    scope = inspect.unwrap(router.model_download_lock)(None)
                    next(scope)
                    try:
                        result = self.contender(lock_path)
                        self.assertEqual(result.returncode, 73, result.stderr)
                        if failure == "test":
                            with self.assertRaisesRegex(RuntimeError, "test failed"):
                                scope.throw(RuntimeError("test failed"))
                        elif failure == "cleanup":
                            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                                scope.close()
                        else:
                            scope.close()
                    finally:
                        scope.close()
                server.stop.assert_called_once_with()
                result = self.contender(lock_path)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_default_cache_matches_the_server_default(self):
        environment = dict(os.environ)
        environment.pop("LLAMA_CACHE", None)
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(router, "FileLock") as lock, patch.object(router, "server", Mock(), create=True):
            scope = inspect.unwrap(router.model_download_lock)(None)
            next(scope)
            scope.close()
        lock.assert_called_once_with(os.path.join("tmp", "router-download.lock"), timeout=utils.DEFAULT_REQUEST_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
