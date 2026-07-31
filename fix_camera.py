import re
import os

for filename in ['app.py', 'surveillance_app.py']:
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            code = f.read()
            
        # Make cap global in camera thread
        if 'global _frame' in code:
            code = code.replace('global _frame', 'global _frame, _cap\n    _cap = None\n    global _frame')
        code = code.replace('cap = cv2.VideoCapture(', '_cap = cv2.VideoCapture(')
        code = code.replace('cap.isOpened()', '_cap.isOpened()')
        code = code.replace('cap.read()', '_cap.read()')
        code = code.replace('cap.release()', '_cap.release()')
        code = code.replace('cap.get(', '_cap.get(')

        # Add graceful shutdown at the bottom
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
        print(f'Fixed {filename}')
    except Exception as e:
        print(f'Error fixing {filename}: {e}')
