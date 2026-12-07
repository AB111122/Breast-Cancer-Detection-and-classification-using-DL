import signal
import subprocess
import sys
import threading
from pathlib import Path

scripts_to_run = [
    ("Image inference server", "app.web", []),
    # [FYP-LATER] XAI/classification API is not needed for the detection UI — uncomment to re-enable
    # ("X-AI (classification) server", "legacy.classification_model", ["-c", "api"]),
    # [FYP-LATER] DICOM converter is not part of the current raster-image demo — uncomment to re-enable
    # ("DICOM to JPEG converter server", "legacy.dicom_to_jpeg_api", []),
    # [FYP-LATER] Hash router is an optional integration service — uncomment to re-enable
    # ("Hash router server", "legacy.hash_router", []),
    # [FYP-LATER] DICOM folder watcher is an optional integration service — uncomment to re-enable
    # ("Watchdog for DICOM folder", "legacy.watch_images_dir", [])
]

processes = []
project_root = Path(__file__).resolve().parent.parent

def run_script(title, module, args):
    print(f"[OK] Starting {title}...")
    cmd = [sys.executable, "-m", module] + args
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=project_root,
    )
    processes.append(process)
    stdout, stderr = process.communicate()
    print(f"Output of {title} ({module}):")
    print(stdout)
    if stderr:
        print(f"Error in {title} ({module}):")
        print(stderr)


def signal_handler(sig, frame):
    print("\n[INFO] Control+C pressed. Stopping all scripts...")
    for process in processes:
        process.terminate()
    sys.exit(0)


def main(modules_to_run):
    signal.signal(signal.SIGINT, signal_handler)

    threads = []
    for title, module, args in modules_to_run:
        thread = threading.Thread(target=run_script, args=(title, module, args))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main(scripts_to_run)
