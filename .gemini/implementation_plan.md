# Implementation Plan - Robust Theft & Occlusion Detection

We are redesigning the state machine in `theft_detection.py` to support the user's home security use case while preventing false alarms from camera flickers and occlusion (people standing in front of stable objects).

## Proposed Changes

### 1. State Machine Redesign (`theft_detection.py`)

We will implement the following logic:
1. **Immediate Interaction:** If a person is close to an object (distance < `INTERACT_PX`), we associate that person with the object immediately. We don't require them to stand there for 12 seconds.
2. **Intelligent Disappearance (Warning):** When an object disappears:
   - If a person **was near it** (within `INTERACT_PX`) right before it disappeared, we start the 10-second warning countdown (`ST_MISS`).
   - If **no person was near it**, we treat it as a camera glitch (YOLO flicker) and ignore it. This prevents stable laptops/monitors from triggering alerts.
3. **Occlusion Check (Alert Prevention):** When the 10-second countdown expires:
   - We check if the associated person has walked away (moved > `PERSON_LEAVE_PX` or left the camera view).
   - If they **walked away / left**, we trigger the `Possible Theft!` alert.
   - If they are **still sitting/standing there**, we assume they are just blocking the camera's view of the object (occlusion) and suppress the alert.

### 2. Configuration Parameter Adjustments
- `COUNTDOWN_SEC = 10.0` (10 seconds warning)
- `INTERACT_PX = 150` (Standard proximity radius)
- `PERSON_LEAVE_PX = 120` (Threshold to detect if person walked away)
- `MISS_GRACE_FRAMES = 15` (~5 seconds grace period before starting countdown to filter quick flickers)

## Verification Plan

1. **Test Case 1 (Pocketing Phone):** Approach the phone, pick it up, put it in pocket, and walk away. A warning should start immediately, and after 10 seconds, a theft alert should fire.
2. **Test Case 2 (Occlusion):** Stand in front of the laptop so it disappears from the camera view, but do not walk away. The system should detect that you are still there and suppress the alert.
3. **Test Case 3 (Stable Laptop Flicker):** Stable laptops on empty desks should not trigger warning/alerts even if they occasionally flicker out of YOLO's detection.
