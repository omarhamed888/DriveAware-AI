# DriveAware AI
## Detecting driver drowsiness from eye closure and yawning

### Research question
Can a compact CNN trained from scratch or a fine-tuned MobileNetV2 classify eye state on unseen subjects? How well do those classifiers transfer from infrared images to color images, and how can their predictions support a timed alert?

### Proposed approach
Compare both eye classifiers under the same subject-separated split. Train a second MobileNetV2 on padded color face crops for yawning. Use MediaPipe landmarks to locate one face, extract regions and compute eye and mouth aspect ratios. Combine the frame decisions with closure duration, yawn duration and a rolling measure of eye closure.

### Data and evaluation plan
Use the MRL Eye dataset (84,898 infrared crops, 37 subjects) and Yawn-Eye (2,900 images). Keep MRL identities separate and retain the supplied yawn test folder. Report confusion matrices, accuracy, precision, recall, F1 and ROC AUC. Compare eye performance on 1,452 RGB crops separately and inspect influential regions using Grad-CAM.

### Prototype evidence
On 6,000 held-out MRL crops, MobileNetV2 achieved 95.50% accuracy and the custom CNN achieved 86.03%. On RGB eyes, accuracy fell to 80.23% and 72.59% respectively. The yawn model classified 194 of 215 test examples correctly (90.23%). These measurements describe individual images.

### Deliverables and limits
Deliver a local Streamlit application, trained weights, training scripts, video reports, CSV export and automated tests. Demonstrate alert transitions on a staged sequence. A future study should use independently labeled recordings to measure missed events, false alerts per hour and detection delay under changing lighting, eyewear and head pose.

### Scope
University computer vision prototype for controlled demonstrations. No on-road validation or claim of driving safety. Dataset sources and reproduction steps are in README.md.
