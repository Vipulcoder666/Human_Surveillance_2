import re
import os

with open('theft_detection.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add Flask imports
code = code.replace('import os, sys, cv2, time, threading, numpy as np', 'import os, sys, cv2, time, threading, numpy as np\nfrom flask import Flask, Response, render_template_string')

# Build Flask app
flask_app = r'''
app = Flask(__name__)

def generate_stream():
    TOP_H = 36; BOT_H = 55
    lr_fid = -1; lr_pid = -1; lr_t = time.time()
    d_fps = 0.; t_fps = time.time()

    while True:
        now = time.time()
        if now - lr_t < 0.05:
            time.sleep(0.01)
            continue
        lr_t = now

        with _fl:  frm = _frame
        with _rl:  data = dict(_R); cf_fps = _cam_fps; if_fps = _inf_fps

        if frm is None: 
            time.sleep(0.05)
            continue

        disp = frm.copy(); H, W = disp.shape[:2]; now_t = time.time()

        for pid, (x1, y1, x2, y2) in data.get("people", {}).items():
            cv2.rectangle(disp, (x1,y1), (x2,y2), C_GREEN, 1, cv2.LINE_AA)
            _put(disp, f"P{pid}", (max(x1,0), max(y1-3, 12)), 0.38, C_GREEN, 1)

        for item in data.get("items", []):
            st  = item["st"]; box = item["box"]
            lbl = item["lbl"]; oid = item["oid"]
            rem = item["remaining"]; pid_ = item["pid"]
            col = _st_col(st)

            if box:
                x1, y1, x2, y2 = box
                cx = (x1+x2)//2; cy = (y1+y2)//2
                thick = 3 if st in (ST_WATCH, ST_MISS, ST_THEFT) else (2 if st == ST_NEAR else 1)
                cv2.rectangle(disp, (x1,y1), (x2,y2), col, thick, cv2.LINE_AA)

                if st in (ST_MISS, ST_THEFT):
                    tag = lbl
                    tw = len(tag)*10 + 8
                    cv2.rectangle(disp, (x1, y1-22), (x1+tw, y1), (0,0,0), -1)
                    _put(disp, tag, (x1+4, y1-7), 0.5, col, 2)
                else:
                    _put(disp, lbl, (x1, max(y1-5,10)), 0.45, col, 1)

                if pid_ and pid_ in data["people"]:
                    pb = data["people"][pid_]
                    px = (pb[0]+pb[2])//2; py = (pb[1]+pb[3])//2
                    cv2.line(disp, (cx,cy), (px,py), col, 1, cv2.LINE_AA)

                if st == ST_MISS:
                    flash = int(now_t * 2.5) % 2 == 0
                    if flash:
                        cv2.rectangle(disp, (x1-4,y1-4), (x2+4,y2+4), C_RED, 3, cv2.LINE_AA)
                        cv2.drawMarker(disp, (cx,cy), C_RED, cv2.MARKER_CROSS, 28, 3, cv2.LINE_AA)
                    if rem is not None:
                        cd_text = f"Missing! Alert in {rem:.0f}s"
                        tw2 = len(cd_text)*9 + 8
                        cv2.rectangle(disp, (x1, y2), (x1+tw2, y2+24), (0,0,0), -1)
                        _put(disp, cd_text, (x1+4, y2+17), 0.5, C_RED, 2)
                    if pid_:
                        _put(disp, f"Last assoc: P{pid_}", (x1, y1-28), 0.38, C_RED, 1)

        _fade(disp, 0, 0, W, TOP_H, 0.72)
        sc_str = data.get("status", ST_NORMAL); sc_col = _st_col(sc_str)
        cv2.line(disp, (0, TOP_H), (W, TOP_H), sc_col, 2)
        _put(disp, f"STATUS: {sc_str}", (10, 24), 0.62, sc_col, 2)
        ts_now = datetime.now().strftime("%H:%M:%S")
        _put(disp, f"Cam:{cf_fps:.0f}  AI:{if_fps:.1f}fps  {ts_now}", (W-240, 24), 0.42, C_WHITE, 1)

        _fade(disp, 0, H-BOT_H, W, H, 0.68)
        cv2.line(disp, (0, H-BOT_H), (W, H-BOT_H), (80,80,80), 1)

        hist = data.get("history", [])
        for i, h in enumerate(reversed(hist[-2:])):
            y = H - BOT_H + 18 + i*22
            _put(disp, f"[{h['timestamp']}] P{h['suspect_id']} took {h['category']}", (10, y), 0.42, C_YELLOW, 1)

        sup = data.get("suppressed", 0)
        if sup > 0:
            _put(disp, f"False alarms blocked: {sup}", (W-220, H-BOT_H+18), 0.38, C_GRAY, 1)

        d_fps = 0.9*d_fps + 0.1*(1/max(now_t-t_fps, 1e-6)); t_fps = now_t
        _put(disp, f"UI:{d_fps:.0f}fps", (W-75, H-8), 0.35, C_GRAY, 1)

        if data.get("alerts"):
            a    = data["alerts"][0]
            ay1  = H - BOT_H - 85
            ay2  = H - BOT_H
            _fade(disp, 0, ay1, W, ay2, 0.88, (0, 0, 150))
            flash = int(now_t * 2) % 2 == 0
            brd   = C_RED if flash else (100, 30, 30)
            cv2.rectangle(disp, (0, ay1), (W, ay2), brd, 3, cv2.LINE_AA)
            line1 = f"[!] THEFT: Person {a['suspect_id']} took {a['category'].upper()}  |  {a['timestamp']}"
            line2 = f"Evidence saved to /{EVIDENCE_DIR}/    |    Alerts: {len(data['alerts'])}"
            _put(disp, line1, (12, ay1+30), 0.58, C_WHITE, 2)
            _put(disp, line2, (12, ay1+58), 0.4,  (210,210,210), 1)

        _write_ev(disp)

        # Encode and stream
        ret, buffer = cv2.imencode('.jpg', disp, [int(cv2.imwrite_jpeg_quality), 80])
        if not ret: continue            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/stream')
def stream():
    return Response(generate_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/reset')
def reset():
    with _rl: _R["alerts"] = []; _reset_flag.set()
    return "Alerts reset!", 200

@app.route('/')
def index():
    return render_template_string("""
    <html>
      <head>
        <title>Pi AI Surveillance</title>
        <style>
          body { background: #111; color: #eee; font-family: sans-serif; text-align: center; margin: 0; padding: 20px; }
          img { max-width: 100%; border: 3px solid #333; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.5); }
          button { padding: 10px 20px; margin-top: 20px; font-size: 16px; background: #e74c3c; color: white; border: none; border-radius: 5px; cursor: pointer; }
          button:hover { background: #c0392b; }
        </style>
      </head>
      <body>
        <h2>Live AI Theft Detection</h2>
        <img src="/stream" />
        <br>
        <button onclick="fetch('/reset')">Reset Alerts</button>
      </body>
    </html>
    """)

if __name__ == "__main__":
    threading.Thread(target=_cam_thread,  daemon=True).start()
    threading.Thread(target=_inf_thread,  daemon=True).start()
    print("[Server] Starting Flask on port 8000...")
    app.run(host='0.0.0.0', port=8000, threaded=True, debug=False)
'''

# Replace the entire bottom main block
split_marker = '# ── Main Display Loop ─────────────────────────────────────────────────────────'
if split_marker in code:
    code = code.split(split_marker)[0] + flask_app
else:
    raise Exception("Split marker not found")

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('app.py generated')
