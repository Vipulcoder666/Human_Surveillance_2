import re
import os

filename = 'pi_surveillance.py'

if os.path.exists(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        code = f.read()

    # 1. Update camera thread to use _cap instead of cap
    clean_cam = '''def camera_thread():
    global _latest_frame, _frame_id, _camera_fps, _cap
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|stimeout;5000000|timeout;5000000")
    _cap = None; fails = 0

    def _open():
        global _cap
        if _cap: _cap.release()
        print("[Camera] Connecting ...")
        _cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
        _cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    _open()
    fc = 0; t0 = time.time()
    
    while True:
        ok = _cap.grab() if (_cap and _cap.isOpened()) else False
        if not ok:
            fails += 1
            if fails > 80: _open(); fails = 0
            time.sleep(0.01)
            continue
        fails = 0
        ok, frame = _cap.retrieve()'''
    
    code = re.sub(r'def camera_thread\(\):.*?ok, frame = [^\n]*\.retrieve\(\)', clean_cam, code, flags=re.DOTALL)

    # 2. Add graceful shutdown logic
    if 'graceful_shutdown' not in code:
        graceful_code = '''import signal
def graceful_shutdown(sig, frame):
    print("\\n[Server] Shutting down gracefully... Releasing camera to prevent lockout!")
    if '_cap' in globals() and _cap is not None:
        _cap.release()
    import sys
    sys.exit(0)
signal.signal(signal.SIGINT, graceful_shutdown)

if __name__ == "__main__":'''
        code = code.replace('if __name__ == "__main__":', graceful_code)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(code)
    print(f"Fixed {filename}")
