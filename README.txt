AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8 - Baseline vs Fine-Tuned Model

Student: Syed Muhammad Irtaza Hussain   Roll no.: F2023376115
GitHub repository: https://github.com/irtaza-zia/yolov8-visdrone-small-objects


1. DATASET
VisDrone2019-DET (drone images, 10 classes), https://github.com/VisDrone/VisDrone-Dataset
Original release zips (VisDrone2019-DET-train / -val / -test-dev) downloaded from the mirror
https://github.com/ultralytics/assets/releases/download/v0.0.0
(Kaggle copy: https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset - not used because its
labels are already converted and have no ignored regions.)

Classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor

Use of the splits:
  train     -> fine-tuning
  val       -> monitoring during training and selection of best.pt
  test-dev  -> test set for BOTH models (never used for training or model selection)
  test-challenge (labels not public) -> not used

                          folder  images  objects  objects/image (mean)  small %  medium %  large %  ignored regions
split                                                                                                               
train     VisDrone2019-DET-train    6471   343204                  53.0     60.5      34.0      5.5            10343
val         VisDrone2019-DET-val     548    38759                  70.7     68.6      28.7      2.8             1410
test   VisDrone2019-DET-test-dev    1610    75102                  46.6     67.7      29.1      3.2             2445

Instances per class:
split             train    val   test
class                                
pedestrian        79337   8844  21006
people            27059   5125   6376
bicycle           10480   1287   1302
car              144866  14064  28074
van               24956   1975   5771
truck             12875    750   2659
tricycle           4812   1045    530
awning-tricycle    3246    532    599
bus                5926    251   2940
motor             29647   4886   5845
total            343204  38759  75102


2. PREPROCESSING
- VisDrone categories 1-10 -> YOLO class ids 0-9 (id = category - 1).
- Category 0 ("ignored region", score 0) and 11 ("others") are not used as training labels. In evaluation,
  detections lying more than 50% inside an ignored region are removed unless they match a real
  object with IoU >= 0.5 (same for both models).
- Boxes clipped to the image, converted to normalised (x_center, y_center, width, height); empty boxes dropped.
- Images are not modified on disk; Ultralytics letterboxes them to 1024 px at load time.
- Augmentation only during training (Ultralytics defaults, see training config).


3. MODELS AND TRAINING
Baseline:   yolov8s.pt (COCO pretrained), no fine-tuning. COCO classes mapped to VisDrone:
            person->pedestrian, bicycle->bicycle, car->car, motorcycle->motor, bus->bus, truck->truck.
Fine-tuned: same YOLOv8s architecture, initialised from yolov8s.pt, trained on the VisDrone train split.
Both models use image size 1024.

Training configuration (from args.yaml, full file: training_config_args.yaml):
                                     value
model                           yolov8s.pt
data           /tmp/VisDrone/visdrone.yaml
epochs                                 100
patience                                20
batch                                   16
imgsz                                 1024
fraction                               1.0
optimizer                              SGD
lr0                                   0.01
lrf                                   0.01
momentum                             0.937
weight_decay                        0.0005
warmup_epochs                            3
cos_lr                               False
amp                                   True
close_mosaic                            10
mosaic                                 1.0
mixup                                  0.0
hsv_h                                0.015
hsv_s                                  0.7
hsv_v                                  0.4
degrees                                0.0
translate                              0.1
scale                                  0.5
fliplr                                 0.5
seed                                    42
deterministic                         True

Epochs run: 83   best epoch (val fitness): 63   training time: 2.80 h


4. EVALUATION PROTOCOL
- Same 1610 test-dev images, same inference settings for both models:
  imgsz=1024, conf=0.001, NMS IoU=0.7, max_det=1000.
- mAP@0.5, mAP@0.5:0.95, AP small/medium/large: pycocotools, COCO area ranges in original pixels.
- Precision / recall / TP / FP: confidence >= 0.25, IoU >= 0.5, greedy matching by confidence.
- Speed: batch 1, FP32, after 10 warm-up images, mean over 200 test images, on Tesla T4.
  Inference time = forward pass; FPS = 1000 / (preprocess + inference + postprocess time).
- Protocol A: all 10 VisDrone classes. Protocol B: 6 classes shared with COCO
  (pedestrian+people->person, car+van->car, bicycle, truck, bus, motor; tricycles ignored).


5. RESULTS (test-dev)
Protocol A - VisDrone 10 classes
                           Baseline  Fine-tuned  Change
Precision                     0.649       0.670   0.020
Recall                        0.153       0.538   0.384
mAP@0.5                       0.083       0.390   0.307
mAP@0.5:0.95                  0.049       0.228   0.179
AP small                      0.019       0.126   0.107
AP medium                     0.092       0.341   0.249
AP large                      0.203       0.473   0.269
Inference time (ms)          18.983      19.112   0.129
Total time per image (ms)    23.374      23.044  -0.330
FPS                          42.783      43.395   0.613

Protocol B - 6 shared classes
                           Baseline  Fine-tuned  Change
Precision                     0.766       0.732  -0.033
Recall                        0.181       0.585   0.405
mAP@0.5                       0.150       0.485   0.335
mAP@0.5:0.95                  0.087       0.284   0.197
AP small                      0.035       0.155   0.120
AP medium                     0.163       0.412   0.249
AP large                      0.345       0.502   0.156
Inference time (ms)          18.983      19.112   0.129
Total time per image (ms)    23.374      23.044  -0.330
FPS                          42.783      43.395   0.613

By object size (small < 32x32 px, medium < 96x96 px, large otherwise)
                     GT objects  recall Baseline  AP@0.5:0.95 Baseline  recall Fine-tuned  AP@0.5:0.95 Fine-tuned
protocol     size                                                                                                
A_visdrone10 small        50816            0.066                 0.019              0.419                   0.126
             medium       21876            0.325                 0.092              0.780                   0.341
             large         2410            0.435                 0.203              0.836                   0.473
B_shared6    small        50279            0.079                 0.035              0.460                   0.155
             medium       21327            0.385                 0.163              0.849                   0.412
             large         2367            0.489                 0.345              0.877                   0.502

More tables in results/, figures in figures/.


6. EXECUTION ENVIRONMENT
Platform: Kaggle Notebook
GPU: Tesla T4
Python 3.13.16
Libraries:
  ultralytics==8.4.246
  torch==2.11.0+cu130
  torchvision==0.26.0+cu130
  numpy==2.1.3
  pandas==2.3.3
  matplotlib==3.10.0
  opencv-python==4.14.0.94
  opencv-python-headless==4.14.0.94
  pycocotools==2.0.11
  Pillow==13.0.0
  PyYAML==6.0.3
  tqdm==4.67.3
Random seed: 42 (python, numpy, torch; Ultralytics seed=42, deterministic=True).
GPU training is not bit-exact, so a rerun can give slightly different numbers.


7. HOW TO REPRODUCE
1. Open CV_Assignment2_YOLOv8_VisDrone.ipynb on Kaggle (GPU + internet on) or Google Colab (T4 GPU).
2. Run all cells in order. The notebook installs the libraries, downloads and converts VisDrone,
   evaluates the baseline, fine-tunes YOLOv8s, evaluates it and writes all tables and figures.
   On Colab the outputs go to MyDrive/CV_A2_VisDrone; if the session drops, run all cells again and
   training resumes from last.pt.
3. Real-time demo on a laptop:
     pip install ultralytics
     python realtime_demo.py --weights best.pt --source 0 --seconds 20 --out demo_webcam.mp4
   (--source can also be a video file or an rtsp:// camera stream)
   demo_video.mp4 was made with:
     python realtime_demo.py --weights best.pt --source drone_clip.mp4 --seconds 20 --imgsz 1024 --out demo_video.mp4


8. FILES
best.pt                        fine-tuned weights (best validation fitness)
training_config_args.yaml      full Ultralytics training configuration
training_log_results.csv       per-epoch losses and validation metrics
visdrone.yaml                  dataset configuration
realtime_demo.py               real-time detection script with FPS overlay and recording
demo_video.mp4                 MAIN DEMO (19.5 s): best.pt run frame by frame on a free drone clip
                               (Pexels video 8783039, aerial view of an intersection), recorded by
                               realtime_demo.py on a laptop CPU (about 1.2 FPS, shown on screen);
                               saved at the clip's 30 fps and downscaled to 720p for GitHub
demo_video_notebook.mp4        demo produced in the notebook on a Kaggle T4 GPU (VisDrone test-dev frames)
results/                       comparison tables (csv)
figures/                       loss curves, comparison graphs, sample detections
requirements.txt               library versions used
