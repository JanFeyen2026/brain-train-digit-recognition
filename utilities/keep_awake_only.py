from __future__ import annotations

import ctypes
import time
from datetime import datetime

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002

print("KEEP-AWAKE TOOL ACTIVE.")
print("Windows should not sleep while this is running.")
print("Press Ctrl+C to stop.")

try:
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    )

    while True:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now}] active / ready / keeping awake")
        time.sleep(60)

except KeyboardInterrupt:
    print("Stopping keep-awake tool...")

finally:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    print("Keep-awake disabled.")