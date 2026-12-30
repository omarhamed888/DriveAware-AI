# DriveAware AI

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
University students presenting a CNN project and evaluators following a live demonstration.

## Product Purpose
Show how eye state and yawning, measured over time, produce a fatigue warning. Make the measurements, limitations and evaluation evidence easy to inspect.

## Operating Context
A local FastAPI + React application on the presenter's laptop. The workflow includes webcam monitoring, short recorded videos, exports, model comparison, dataset inspection and project credits. English UI follows the repository.

## Capabilities and Constraints
MediaPipe locates a single face with OpenCV fallback. Keras classifies eyes and padded face regions. Local files supply models, plots and evaluation data. The webcam belongs to the server computer. This is an academic prototype without real-world driving validation.

## Evidence on Hand
Use models/evaluation_results.json, models/dataset_summary.json and models/plots. MRL subject separation applies only to the MRL split. Distinguish RGB results and yawn test results. Never substitute an illustrative image for inference.

## Product Principles
- Make a demonstration possible without webcam access.
- Keep missing observations distinct from normal readings.
- Show the task and test set with every reported accuracy.
- Keep controls readable on a projector and usable by keyboard.
