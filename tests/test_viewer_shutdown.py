"""CPU regression checks; real Viser servers require loopback socket access."""

from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ViewerShutdownTests(unittest.TestCase):
    def run_child(self, source):
        # A subprocess is essential: Python reports atexit errors on stderr while
        # still returning exit code zero. Exercise and inspect real process exit.
        preamble = "import sys\nsys.path.insert(0, 'scripts')\n"
        result = subprocess.run([sys.executable, "-c", preamble + textwrap.dedent(source)],
                                cwd=ROOT, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr, result.stderr)
        self.assertNotIn("Exception ignored", result.stderr, result.stderr)
        self.assertIn("checked", result.stdout, result.stdout + result.stderr)

    def test_explicit_stop_then_atexit(self):
        self.run_child("""
            import atexit
            import viser
            from eval_pointworld import install_viewer_shutdown_fix
            install_viewer_shutdown_fix()
            install_viewer_shutdown_fix()
            for _ in range(2):
                server = viser.ViserServer(host='127.0.0.1', port=0, verbose=False)
                atexit.register(server.stop)  # Same callback as PointWorld.
                server.scene.add_frame('/test')
                server.stop()
                transport = server._websock_server
                transport._server_thread.join(timeout=5)
                assert not transport._server_thread.is_alive(), 'server did not stop'
                assert transport._background_event_loop.is_closed()
                server.stop()
                transport.stop()
            print('checked')
        """)

    def test_atexit_without_explicit_stop(self):
        self.run_child("""
            import atexit
            import viser
            from eval_pointworld import install_viewer_shutdown_fix
            install_viewer_shutdown_fix()
            server = viser.ViserServer(host='127.0.0.1', port=0, verbose=False)
            atexit.register(server.stop)
            server.scene.add_frame('/test')
            print('checked')
        """)

    def test_real_stop_error_is_not_swallowed(self):
        self.run_child("""
            from types import SimpleNamespace
            from viser.infra import WebsockServer
            from eval_pointworld import install_viewer_shutdown_fix
            def broken_stop(server):
                raise RuntimeError('intentional stop failure')
            WebsockServer.stop = broken_stop
            install_viewer_shutdown_fix()
            server = SimpleNamespace(_background_event_loop=object())
            for _ in range(2):
                try:
                    WebsockServer.stop(server)
                except RuntimeError as exc:
                    assert str(exc) == 'intentional stop failure'
                else:
                    raise AssertionError('stop failure was suppressed')
            print('checked')
        """)


if __name__ == "__main__":
    unittest.main()
