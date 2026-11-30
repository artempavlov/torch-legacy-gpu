"""Stop only this build's process tree before the hosted job deadline."""
import subprocess
import sys


def execute(command, seconds):
    process = subprocess.Popen(command)
    try:
        return process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        print("Build deadline reached; stopping compiler tree before cache save", flush=True)
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False)
        # Fail if descendants cannot be stopped; never race the cache snapshot.
        process.wait(timeout=30)
        return 124


if __name__ == "__main__":
    sys.exit(execute([sys.executable, "scripts/build.py"] + sys.argv[1:], 300 * 60))
