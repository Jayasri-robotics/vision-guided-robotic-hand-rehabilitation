# Vision-Guided Robotic Hand Rehabilitation System

## Project Overview

This project explores a computer vision-based approach to monitoring hand rehabilitation exercises in real time. It aims to provide quantitative feedback on hand movements through camera-based tracking, joint angle estimation, and exercise performance analysis.

The system uses Python, OpenCV, and MediaPipe to detect hand landmarks and estimate finger joint angles. It supports finger extension, fist flexion, and thumb-index pinch exercises, with a dashboard for monitoring repetition counts, movement speed, range of motion, and movement consistency.

Developed as an academic prototype, the project focuses on integrating vision-based sensing with rehabilitation exercise monitoring. It provides a foundation for future research in intelligent assistive robotics, including the potential integration of physical rehabilitation mechanisms and adaptive feedback systems.

The current implementation is a software-based monitoring prototype and has not been clinically validated.

## System Architecture

The prototype follows a camera-based processing pipeline to monitor hand rehabilitation exercises in real time.

```text
Live Camera Input
       |
       v
Hand Landmark Detection (MediaPipe)
       |
       v
Finger Joint Angle Estimation
       |
       v
Exercise State and Repetition Tracking
       |
       v
Movement Metrics and Dashboard
```

The vision pipeline converts detected hand landmarks into joint angle estimates. Exercise tracking uses these estimates to monitor movement during finger extension, fist flexion, and thumb-index pinch exercises. The dashboard presents exercise metrics for review.

## Methodology

### 1. Camera input and hand tracking

The application captures live camera frames using OpenCV and processes them with the MediaPipe Hand Landmarker in video mode. It supports tracking up to two hands and maintains separate tracking states for the left and right hands.

### 2. Landmark processing and joint angles

Detected landmarks are smoothed before joint angles are calculated from sets of three landmarks. The application tracks minimum and maximum joint angles to estimate the observed range of motion (ROM). A deadband reduces small angle changes, and the left-hand angle pipeline additionally uses median filtering and adaptive smoothing.

### 3. Exercise recognition and repetition counting

The system identifies open, partial, and closed hand states and confirms state changes across multiple frames. Finger extension and fist flexion repetitions are counted from confirmed transitions. Thumb-to-finger pinch tracking uses separate close and release thresholds, frame confirmation, and a cooldown. Finger abduction and adduction are tracked using a filtered finger-spread ratio and distinct transition thresholds.

### 4. Movement metrics and visualization

The dashboard displays per-hand joint angles, observed ROM, exercise repetitions, and movement timing. Opening and closing times are used to calculate cycle duration when valid timing data is available. These are prototype measurements derived from camera observations, not clinically validated assessments.

## Testing and Results

An initial bilateral hand test was performed using 10 simultaneous open–close cycles. The dashboard displayed separate repetition counts for each hand.

| Hand | Manual count | Dashboard count |
| --- | ---: | ---: |
| Left | 10 | 10 |
| Right | 10 | 10 |

Both counts matched the manual count in this trial. Further testing across different lighting conditions, hand positions, and repeated trials is needed to assess reliability.

## Features

- Real-time hand tracking
- Left and right hand detection
- Finger joint angle measurement (MCP, PIP, DIP)
- Thumb joint angle analysis
- Range of Motion (ROM) measurement
- Finger extension and flexion repetition counting
- Thumb-to-finger pinch sequence tracking
- Finger abduction and adduction monitoring
- Movement speed and consistency analysis
- Real-time exercise monitoring dashboard

## Technologies Used

- **Python** – Application logic and exercise tracking
- **OpenCV** – Webcam input and real-time dashboard rendering
- **MediaPipe** – Hand landmark detection
- **NumPy** – Numerical calculations and landmark processing

## Project Structure

- `main.py` - Main application
- `models/`
  - `hand_landmarker.task`
  - `haarcascade_frontalface_default.xml`
- `docs/` - Dashboard screenshots
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation
- `.gitignore` - Git exclusions

## Installation

1. Clone the repository:

```bash
git clone https://github.com/Jayasri-robotics/vision-guided-robotic-hand-rehabilitation.git
```

2. Navigate to the project folder:

```bash
cd vision-guided-robotic-hand-rehabilitation
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Download the hand tracking model:

Download [hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) from MediaPipe and place it at:

`models/hand_landmarker.task`

5. Run the application:

```bash
python main.py
```

## Controls

- `Q` - Quit the application.
- `R` - Reset exercise repetition counters.

## Project Status

**Academic prototype — functional and under development.**

The current version supports bilateral hand tracking, joint angle and
range-of-motion estimation, and repetition counting for open–close
and thumb-to-finger pinch exercises.

Initial manual tests have been completed. Future work includes testing
under varied camera distances, lighting conditions, and movement speeds,
as well as exploring integration with a physical rehabilitation mechanism.

## Disclaimer

This project is intended for educational and research purposes.
The measurements and repetition counts are derived from camera-based
hand tracking and have not been clinically validated. The prototype
is not a medical device and should not be used for diagnosis,
treatment decisions, or unsupervised rehabilitation.

## Author

**Jayasri**

Robotics and Automation Engineering Student

GitHub: https://github.com/Jayasri-robotics

## Dashboard Preview

![Dashboard screenshot 1](docs/ss1.png)

![Dashboard screenshot 2](docs/ss2.png)

![Dashboard screenshot 3](docs/ss3.png)

![Dashboard screenshot 4](docs/ss4.png)

## Open-Close Rep Counting Test Results

Three trials were performed, with 10 manually counted open-close cycles per trial.

| Trial | Manual count | Dashboard count |
|---|---:|---:|
| 1 | 10 | 10 |
| 2 | 10 | 10 |
| 3 | 10 | 10 |

Total: 30 manual cycles, 30 dashboard cycles (100% count agreement in these three trials).

Raw results: [Rep test CSV](docs/rep_test_results.csv)

## Pinch Counting Test Results

Four trials were performed using both hands, with five pinches per finger per hand in each trial.

| Trial | Speed | Manual count | Dashboard count |
|---|---|---:|---:|
| 1 | Fast | 40 | 39 |
| 2 | Fast | 40 | 39 |
| 3 | Slow | 40 | 40 |
| 4 | Slow | 40 | 40 |
| Total | | 160 | 158 |

The dashboard recorded 158 of 160 manually counted pinches (98.75% count agreement). Both missed counts occurred during fast trials. This is a small prototype test, not clinical validation or overall model accuracy.

Raw results: [Pinch test CSV](docs/pinch_test_results.csv)

In trial 4, movements were very slow and performed close to the camera. The dashboard counted all 40 pinches in that trial.

## Results and Limitations

The prototype demonstrated separate repetition counting for both hands during the bilateral open-close test. Across four pinch trials, the dashboard recorded 158 of 160 manually counted repetitions (98.75% count agreement).

Both missed counts occurred in fast trials. The two slow trials each recorded 40 out of 40 pinches. Speed and camera distance were not independently controlled, so the cause of missed counts remains uncertain. Further testing across lighting conditions, hand positions, speeds, and distances is needed. This prototype has not been clinically validated.

