import os


def mount_drive_if_needed():
    try:
        from google.colab import drive  # type: ignore
    except ImportError:
        return

    if not os.path.exists("/content/drive"):
        drive.mount("/content/drive")
