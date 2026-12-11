# Text-Prompted Video Segmentation Evaluation Summary

Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU | VRAM: 5.67 GB | PyTorch: 2.15.0+cu132

## Sample Clips (Grounding DINO + SAM 2.1 vs Frame-by-Frame BiRefNet Baseline)

| clip                    | scenario                                        | level        | prompt                   |   frames |   num_tracks |   track_ftf_iou |   union_ftf_iou |   avg_fps |   peak_vram_gb |   baseline_ftf_iou |   baseline_avg_fps |
|:------------------------|:------------------------------------------------|:-------------|:-------------------------|---------:|-------------:|----------------:|----------------:|----------:|---------------:|-------------------:|-------------------:|
| horse_rider_clip.mp4    | one object                                      | simple       | horse                    |      120 |            1 |          0.8088 |          0.8088 |      4.86 |          2.227 |             0.8657 |               5.95 |
| horse_rider_clip.mp4    | one object                                      | attribute    | the brown horse          |      120 |            1 |          0.8087 |          0.8087 |      5.25 |          2.225 |             0.8657 |               5.95 |
| horse_rider_clip.mp4    | one object                                      | multi_object | horse and person         |      120 |            3 |          0.8335 |          0.8335 |      3    |          2.239 |             0.8657 |               5.95 |
| sample_clip.mp4         | several objects                                 | simple       | bicycle                  |      120 |            1 |          0.816  |          0.816  |      5.57 |          1.967 |             0.7765 |               6.21 |
| sample_clip.mp4         | several objects                                 | attribute    | the boy                  |      120 |            1 |          0.8004 |          0.8004 |      5.59 |          1.968 |             0.7765 |               6.21 |
| sample_clip.mp4         | several objects                                 | multi_object | boy, bicycle, and helmet |      120 |            3 |          0.7867 |          0.8244 |      3.15 |          1.978 |             0.7765 |               6.21 |
| street_traffic_clip.mp4 | object entering mid-video and partial occlusion | simple       | bicycle                  |      120 |            1 |          0.6213 |          0.6146 |      5.4  |          2.226 |             0.5918 |               6    |
| street_traffic_clip.mp4 | object entering mid-video and partial occlusion | attribute    | the moving car           |      120 |            1 |          0.8413 |          0.8413 |      5.32 |          2.226 |             0.5918 |               6    |
| street_traffic_clip.mp4 | object entering mid-video and partial occlusion | multi_object | person and bicycle       |      120 |           22 |          0.5966 |          0.6917 |      0.64 |          2.288 |             0.5918 |               6    |

## Frame-by-Frame BiRefNet Baseline (No Prompt)

| clip                    |   num_frames |   baseline_ftf_iou |   baseline_avg_fps |   baseline_peak_vram_gb |   elapsed_s |
|:------------------------|-------------:|-------------------:|-------------------:|------------------------:|------------:|
| horse_rider_clip.mp4    |          120 |             0.8657 |               5.95 |                    1.17 |      20.177 |
| sample_clip.mp4         |          120 |             0.7765 |               6.21 |                    1.17 |      19.336 |
| street_traffic_clip.mp4 |          120 |             0.5918 |               6    |                    1.17 |      19.99  |

## Edge Refinement Ablation (`sample_clip.mp4`, first 60 frames)

| refine   |   frames |   num_tracks |   track_ftf_iou |   refine_s |   total_s |   avg_fps |   peak_vram_gb |
|:---------|---------:|-------------:|----------------:|-----------:|----------:|----------:|---------------:|
| none     |       60 |            2 |          0.7993 |      0.011 |    15.279 |      3.93 |          1.962 |
| hqsam    |       60 |            2 |          0.8245 |     10.488 |    25.962 |      2.31 |          1.962 |
| birefnet |       60 |            2 |          0.6072 |     18.598 |    33.907 |      1.77 |          2.018 |

## DAVIS 2017 Validation Subset (Zero-Shot Text Prompts)

| sequence       | prompt             |   frames |   J_iou |   F_boundary |   J_and_F |   union_ftf_iou |   num_tracks |   id_switches |   avg_fps |   peak_vram_gb |
|:---------------|:-------------------|---------:|--------:|-------------:|----------:|----------------:|-------------:|--------------:|----------:|---------------:|
| blackswan      | black swan         |       50 |  0.9592 |       0.9864 |    0.9728 |          0.9487 |            1 |             0 |      4.99 |          2.222 |
| bmx-trees      | person and bicycle |       80 |  0.6941 |       0.9182 |    0.8061 |          0.6054 |            3 |            14 |      2.7  |          2.237 |
| camel          | camel              |       90 |  0.8386 |       0.8662 |    0.8524 |          0.9053 |            2 |             0 |      3.37 |          2.224 |
| car-roundabout | car                |       75 |  0.7819 |       0.7887 |    0.7853 |          0.9376 |           11 |             0 |      1.27 |          2.233 |
| cows           | cow                |      104 |  0.9525 |       0.9487 |    0.9506 |          0.9203 |            1 |             0 |      5.23 |          2.224 |
| dog            | dog                |       60 |  0.9586 |       0.9903 |    0.9745 |          0.7889 |            1 |             0 |      5.16 |          2.221 |

Mean J=0.8641, Mean F=0.9164, Mean J&F=0.8903

## Failure Cases

| case                             | clip                    | prompt                             | status   |   num_tracks | contact_sheet                                                | note                                                                                                  |
|:---------------------------------|:------------------------|:-----------------------------------|:---------|-------------:|:-------------------------------------------------------------|:------------------------------------------------------------------------------------------------------|
| failure_01_relational            | horse_rider_clip.mp4    | the person left of the brown horse | ok       |            2 | outputs/text_video_eval/failure_01_relational.png            | Relational spatial phrasing: Grounding DINO grounds nouns/phrases without spatial relation reasoning. |
| failure_02_absent_or_high_thresh | street_traffic_clip.mp4 | person                             | ok       |            4 | outputs/text_video_eval/failure_02_absent_or_high_thresh.png | Overly high box_threshold=0.65 drops mid-confidence or partially occluded pedestrians.                |
| failure_03_lookalike_crowd       | police_crowd_clip.mp4   | police officer                     | ok       |            7 | outputs/text_video_eval/failure_03_lookalike_crowd.png       | Look-alike dense crowd + rapid motion causes overlapping tracks and ID churn.                         |
| failure_04_bmx_heavy_occlusion   | bmx-trees.mp4           | person and bicycle                 | ok       |            3 | outputs/text_video_eval/failure_04_bmx_heavy_occlusion.png   | Heavy tree-trunk occlusion splits thin bicycle parts or shifts ID when re-emerging.                   |
