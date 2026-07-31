import re

with open('pi_surveillance.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add Flask imports
code = code.replace('import numpy as np', 'import numpy as np\nfrom flask import Flask, Response, render_template_string')

# Build Flask app for surveillance
flask_app = r'''
app = Flask(__name__)

def generate_stream():
    last_rendered_frame_id = -1
    last_rendered_processed_id = -1
    last_render_time = time.time()
    fps_display = 0.0

    while True:
        with _frame_lock:
            curr_frame_id = _frame_id
        with _results_lock:
            curr_processed_id = _processed_frame_id

        if curr_frame_id == last_rendered_frame_id and curr_processed_id == last_rendered_processed_id:
            time.sleep(0.01)
            continue

        with _frame_lock:
            frame = _latest_frame
        
        if frame is None:
            time.sleep(0.01)
            continue

        with _results_lock:
            boxes = list(_latest_boxes.values())
            count = _latest_count
            inf_fps = _inference_fps

        with _frame_lock:
            cam_fps = _camera_fps

        display = frame.copy()

        # Draw boxes
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw overlays
        cv2.rectangle(display, (10, 10), (350, 100), (0, 0, 0), -1)
        cv2.putText(display, f"Persons: {count}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display, f"Cam FPS: {cam_fps:.1f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display, f"AI FPS: {inf_fps:.1f}", (200, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        now = time.time()
        fps_display = 0.9 * fps_display + 0.1 * (1.0 / max(now - last_render_time, 1e-6))
        last_render_time = now

        cv2.putText(display, f"UI FPS: {fps_display:.1f}", (10, display.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        last_rendered_frame_id = curr_frame_id
        last_rendered_processed_id = curr_processed_id

        # Encode and stream
        ret, buffer = cv2.imencode('.jpg', display, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret: continue            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/stream')
def stream():
    return Response(generate_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return render_template_string("""
    <html>
      <head>
        <title>Pi Human Surveillance</title>
        <style>
          body { background: #111; color: #eee; font-family: sans-serif; text-align: center; margin: 0; padding: 20px; }
          img { max-width: 100%; border: 3px solid #333; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.5); }
        </style>
      </head>
      <body>
        <h2>Live Basic Human Surveillance</h2>
        <img src="/stream" />
      </body>
    </html>
    """)

if __name__ == "__main__":
    threading.Thread(target=camera_thread, daemon=True).start()
    threading.Thread(target=inference_thread, daemon=True).start()
    print("[Server] Starting Surveillance Flask on port 8001...")
    app.run(host='0.0.0.0', port=8001, threaded=True, debug=False)
'''

# Replace the entire bottom main block
split_marker = '# ============================================================\n# Main — Display'
if split_marker in code:
    code = code.split(split_marker)[0] + flask_app
else:
    raise Exception("Split marker not found")

with open('surveillance_app.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('surveillance_app.py generated')
