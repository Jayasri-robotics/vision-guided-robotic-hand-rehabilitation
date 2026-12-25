# Vision-Guided Robotic Hand Rehabilitation System

## Project Overview

The Vision-Guided Robotic Hand Rehabilitation System is a computer vision-based project designed to monitor hand movements and analyze finger joint movements using a webcam.

The system uses Python, OpenCV, and MediaPipe to detect hand landmarks, calculate joint angles, measure Range of Motion (ROM), and monitor rehabilitation exercises.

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

- Python
- OpenCV
- MediaPipe
- NumPy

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

4. Run the application:

```bash
python main.py
```

## Controls

- `Q` â€“ Quit the application
- `R` â€“ Reset exercise counters

## Project Status

Academic prototype â€“ Under development.

## Disclaimer

This project is developed for educational and research purposes. It is not a clinically validated medical device.

## Author

**Jayasri**

Robotics and Automation Engineering Student

GitHub: https://github.com/Jayasri-robotics

## Dashboard Preview

### Screenshot 1
![Screenshot 1](docs/WhatsApp%20Image%202026-12-24%20at%2010.21.30%20PM.jpeg)

### Screenshot 2
![Screenshot 2](docs/WhatsApp%20Image%202026-12-24%20at%2010.22.52%20PM.jpeg)

### Screenshot 3
![Screenshot 3](docs/WhatsApp%20Image%202026-12-24%20at%2010.24.42%20PM%20%281%29.jpeg)

### Screenshot 4
![Screenshot 4](docs/dashboard.jpeg)


