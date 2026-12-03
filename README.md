# Radar-Based Handwritten Digit Recognition System

A contactless, camera-free system designed to recognize digits (0--9)
written in the air. The project uses a **60 GHz SparkFun XM125 radar
module (Acconeer A121)** to sense hand movement and a **Convolutional
Neural Network (CNN)** to classify the captured radar data.

The radar reflections are converted into range-time maps, preprocessed,
and passed to the trained CNN. The recognized digit is displayed through
a Python graphical user interface.

## Project Files

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `capture_digit_data.py`             Captures radar data samples for
                                      handwritten digits.

  `preprocess_dataset.py`             Preprocesses the collected digit
                                      dataset.

  `train_cnn.py`                      Builds and trains the CNN
                                      digit-classification model.

  `live_ui.py`                        Provides the live digit-recognition
                                      graphical interface.

  `block-diagram.png`                 Block diagram of the proposed
                                      system.

  `software-code-flow.png`            Software code-flow diagram.

  `working-model.jpg`                 Photograph of the implemented
                                      working model.

  `report.pdf`                        Complete project report.
  -----------------------------------------------------------------------

## Project Overview

Conventional handwritten digit recognition systems commonly use cameras
and image processing. This project explores a radar-based alternative
that recognizes digits written in the air without capturing camera
images or requiring physical contact.

A SparkFun XM125 radar module, based on the Acconeer A121 pulsed
coherent radar, is connected to a laptop through USB-C. The radar
detects reflections from the user's hand as a digit is written in front
of the sensor.

The captured radar measurements are represented as a range-time map. The
data is preprocessed and classified by a CNN into one of ten digit
classes (0--9). The predicted digit is then displayed through the live
interface.

## System Workflow

1.  The XM125 radar senses hand movement in front of the sensor.
2.  Radar data is captured while the user writes a digit in the air.
3.  The captured measurements are arranged into a range-time map.
4.  Preprocessing removes near-field leakage and static background
    components, followed by normalization.
5.  The prepared samples are organized into training and validation
    datasets.
6.  A TensorFlow CNN is trained to classify digits from 0 to 9.
7.  The live interface captures a new gesture, displays its range-time
    map, and shows the predicted digit and confidence.
8.  New labelled samples can be saved, and the model can be retrained
    using the updated dataset.

## System Block Diagram

![System block diagram](block-diagram.png)

## Software Code Flow

![Software code flow](software-code-flow.png)

## Working Model

![Radar-based handwritten digit recognition working
model](working-model.jpg)

## Hardware Used

-   SparkFun XM125 Pulsed Coherent Radar Sensor (Acconeer A121)
-   Laptop / PC
-   USB-C connection

The project is designed for an approximate hand-to-sensor operating
distance of **10--40 cm**, as described in the project report.

## Software and Technologies

-   Python
-   Acconeer Exploration Tool (`acconeer-exptool`)
-   TensorFlow / Keras
-   NumPy
-   scikit-learn
-   Matplotlib
-   Tkinter

## Dataset and CNN

The project report describes the following implementation:

-   Recognition of digits 0--9.
-   Range-time map size: **70 × 105**.
-   CNN input shape: **(70, 105, 1)**.
-   Three convolutional blocks with 16, 32, and 64 filters.
-   Ten output classes corresponding to digits 0--9.
-   Training and validation dataset split.

## Limitations

-   The working range is approximately 10--40 cm.
-   A single radar measures distance over time rather than the complete
    2D hand path.
-   Recognition depends on the size and variety of the collected
    dataset.
-   Performance may vary for users with different writing styles.
-   The current system supports digits 0--9 only.
-   Nearby movement or another person may disturb radar measurements.
-   The user must write within a fixed capture window.
-   Serial communication limits the number of frames per second.

## Future Scope

-   Collect a larger dataset from more users.
-   Extend recognition to letters, words, and sentences.
-   Use multiple radars for 2D or 3D hand tracking.
-   Detect gesture start and end automatically.
-   Increase the radar communication frame rate.
-   Optimize the model for embedded platforms such as Raspberry Pi.
-   Explore CNN-LSTM or transformer-based models.
-   Integrate the system with smart-home controls and touchless kiosks.

## Project Documentation

The complete project report is available here:

[Download Project Report (PDF)](https://github.com/majayraju/Radar-Based-Handwritten-Digit-Recognition/raw/refs/heads/main/report.pdf)

It includes the project methodology, system architecture,
implementation, results, limitations, future scope, and references.

## Authors

-   Adithya H R
-   M. Ajay Raju
-   Mohammed Momin Ahmed
-   Shaik Umar Farooq

## Institution

**Department of Electronics and Communication Engineering**\
Rajiv Gandhi Institute of Technology (RGIT), Bengaluru\
Visvesvaraya Technological University (VTU), Belagavi

**Project:** Major Project Phase-2\
**Project Guide:** Mr. Matsa Satya Sreenivas, Assistant Professor,
Department of ECE.

------------------------------------------------------------------------

*Radar-Based Handwritten Digit Recognition System*
