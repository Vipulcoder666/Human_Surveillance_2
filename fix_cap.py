import re
import os

files = ['app.py', 'theft_detection.py', 'surveillance_app.py']

# The clean camera thread code for app.py and theft_detection.py
clean_app_cam = '''def _cam_thread():
    global _frame, _fid, _cam_fps, _cap
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|stimeout;5000000|timeout;5000000")
    _cap = None; fails = 0

    def _open():
        global _cap
        if _cap: _cap.release()
        print("[Camera] Connecting …")
        _cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
        _cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    _open()
    t0 = time.time(); fc = 0
    while True:
        ok = _cap.grab() if (_cap and _cap.isOpened()) else False
        if not ok:
            fails += 1
            if fails > 80: _open(); fails = 0
            time.sleep(0.01); continue
        fails = 0
        ok, frm = _cap.retrieve()'''

# The clean camera thread code for surveillance_app.py
clean_surv_cam = '''def camera_thread():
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

for filename in files:
    if not os.path.exists(filename): continue
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    
    if filename in ['app.py', 'theft_detection.py']:
        content = re.sub(r'def _cam_thread\(\):.*?ok, frm = [^\n]*\.retrieve\(\)', clean_app_cam, content, flags=re.DOTALL)
    elif filename == 'surveillance_app.py':
        content = re.sub(r'def camera_thread\(\):.*?ok, frame = [^\n]*\.retrieve\(\)', clean_surv_cam, content, flags=re.DOTALL)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Cleaned {filename}")
