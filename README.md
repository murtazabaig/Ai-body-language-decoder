# AI Body Language Decoder

## Introduction
The AI Body Language Decoder is a cutting-edge application that leverages the power of MediaPipe to detect and interpret body language in real-time using a webcam. This project utilizes advanced machine learning techniques to analyze pose, facial expressions, and hand gestures, providing insights into the body language of individuals.

## Features
- Real-time detection of body language.
- Integration with MediaPipe for pose, face, and hand landmark detection.
- Predictive modeling to classify different body language signals.
- Visual display of detection results and predictions.
- Rule-based gesture and posture tracking (hands up, waving, clapping, etc.).

## Prerequisites
- Python 3.x
- OpenCV
- MediaPipe
- Pandas
- Numpy
- Pickle

## Installation
To set up the AI Body Language Decoder, follow these steps:

1. **Clone the Repository**

2. **Install Dependencies**

`python -m venv .venv`

`.\.venv\Scripts\python -m pip install -r requirements.txt`


3. **Load the Pre-trained Model**
Ensure you have the `body_language.pkl` model file in the project directory.

## Usage
To run the AI Body Language Decoder, execute the following command:

`.\.venv\Scripts\python run.py`

- The application will activate the webcam.
- Start performing gestures or poses in front of the camera.
- The application will display the detected body language class and its probability.
- Posture and gesture labels appear in the status box.

## Sample Outputs
- Face, hand, and pose detection samples:

  ![Sample Image 1](images/3.png)


## Acknowledgements
This project is powered by [MediaPipe](https://google.github.io/mediapipe/), a robust framework for building multimodal applied machine learning pipelines.
