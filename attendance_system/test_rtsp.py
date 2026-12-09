import socket
import cv2
import os

# Optimize FFMPEG for RTSP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2000000|timeout;2000000"

discovered_ips = ["192.168.1.218", "192.168.1.43", "192.168.1.103", "192.168.1.57", "192.168.1.120"]
credentials = [
    ("admin", "Smarden@12"),
    ("admin", "Smarden%4012"),
    ("admin", "admin"),
    ("admin", "12345"),
    ("", "")
]

print("=== CHECKING RTSP PORT 554 ===")
open_ips = []
for ip in discovered_ips:
    s = socket.socket()
    s.settimeout(1.5)
    result = s.connect_ex((ip, 554))
    s.close()
    if result == 0:
        print(f"IP {ip}: Port 554 is OPEN!")
        open_ips.append(ip)
    else:
        print(f"IP {ip}: Port 554 is CLOSED (Error: {result})")

print("\n=== TESTING RTSP CONNECTION FOR OPEN PORTS ===")
common_paths = [
    "video/live?channel=1&subtype=1&unicast=true&proto=Onvif",
    "cam/realmonitor?channel=1&subtype=1",
    "h264/ch1/main/av_stream",
    "live/ch0",
    "onvif-media-by-gasp"
]

for ip in open_ips:
    found_any = False
    for user, pwd in credentials:
        for path in common_paths:
            if user:
                url = f"rtsp://{user}:{pwd}@{ip}:554/{path}"
            else:
                url = f"rtsp://{ip}:554/{path}"
                
            print(f"Testing: rtsp://{user}:***@{ip}:554/{path} ... ", end="")
            cap = cv2.VideoCapture(url)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print("SUCCESS! Frame read successfully.")
                    print(f"--> WORKING CAMERA URL found: {url}\n")
                    cap.release()
                    found_any = True
                    break
                else:
                    print("Connected, but failed to read frame.")
                cap.release()
            else:
                print("Failed to open.")
        if found_any:
            break
