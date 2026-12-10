import json
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = textwrap.dedent(
    """
    import os, subprocess, sys
    from yt_web.workers.protocol import Protocol

    protocol = Protocol()
    request = protocol.read()
    assert request is not None
    assert os.get_inheritable(1) is True
    os.write(1, b"native garbage\\n")
    subprocess.run(["echo", "child echo"], check=True)
    # The child must not see the protocol pipe: list its open descriptors.
    listing = subprocess.run(
        [sys.executable, "-c", "import os; print(sorted(map(int, os.listdir('/proc/self/fd'))))"],
        capture_output=True, text=True, check=True,
    ).stdout
    print("python print")
    protocol.send("event", payload={"text": "xin chào"})
    protocol.send("result", payload={"echo": request["command"], "fds": listing.strip()})
    protocol.close()
    """
)


class WorkerProtocolDescriptorTest(unittest.TestCase):
    def test_native_and_child_writes_do_not_corrupt_protocol(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        process = subprocess.Popen(
            [sys.executable, "-c", CHILD],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        with process:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(json.dumps({"command": "ping", "arguments": {}}) + "\n")
            process.stdin.flush()
            replies = [json.loads(line) for line in process.stdout]
            stderr = process.stderr.read() if process.stderr else ""
            self.assertEqual(process.wait(timeout=10), 0, stderr)
        self.assertEqual([reply["type"] for reply in replies], ["event", "result"])
        self.assertEqual(replies[0]["payload"], {"text": "xin chào"})
        self.assertEqual(replies[1]["payload"]["echo"], "ping")
        for text in ("native garbage", "child echo", "python print"):
            self.assertIn(text, stderr)
        if os.path.isdir("/proc/self/fd"):
            # The grandchild only sees stdin/stdout/stderr (plus its own listing fd).
            seen = json.loads(replies[1]["payload"]["fds"])
            self.assertLessEqual(len([fd for fd in seen if fd > 2]), 1, seen)


if __name__ == "__main__":
    unittest.main()
