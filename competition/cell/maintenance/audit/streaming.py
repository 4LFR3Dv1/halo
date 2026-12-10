"""Post-freeze replacement for the single inconsistent stream double in batch-slugs."""
import selectors
import subprocess
import sys


def test_streaming():
    # Unbuffered stdout isolates incremental input consumption from terminal buffering.
    with subprocess.Popen([sys.executable,"-u","-m","slugify","--stdin-lines"],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as process:
        try:
            process.stdin.write(b"ONE\n")
            process.stdin.flush()
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout,selectors.EVENT_READ)
                assert ready.select(timeout=8), "first result was not available while input was still open"
                assert process.stdout.readline()==b"one\n"
            process.stdin.write(b"TWO")
            process.stdin.close()
            assert process.wait(timeout=8)==0
            assert process.stdout.read()==b"two\n"
        finally:
            if process.poll() is None: process.kill()

    legacy=subprocess.run([sys.executable,"-m","slugify","--stdin"],
                          input=b"one\ntwo",capture_output=True,timeout=8)
    assert legacy.returncode==0 and legacy.stdout==b"one-two\n"
