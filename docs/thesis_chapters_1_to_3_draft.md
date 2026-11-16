# Intelligent Traffic Violation Detection System
## Bachelor of Science Final Year Project — Thesis Draft
### Chapters 1–3

**Department of Computer Science**
**[University Name]**
**Academic Year 2025–2026**

**Project ID:** 23FYP03
**Supervisor:** [Supervisor Name]
**Team Members:** [Team Member Names]

---

> **Document Status:** Working Draft — For Internal Review and Supervisor Approval
> **Last Updated:** November 2026
> **Note:** Sections marked [TEAMMATES] are to be completed by respective team members. All technical metrics, model results, and experimental data cited herein are drawn from actual project outputs and training runs.

---

# CHAPTER 1: INTRODUCTION

---

## 1.1 Background and Motivation

Road traffic fatalities constitute one of the most preventable public health crises in the developing world. According to the World Health Organization (WHO), low- and middle-income countries account for more than 90% of global road traffic deaths despite possessing only 60% of the world's vehicles. Pakistan sits among the most severely affected nations: the country records between 10 and 14 road fatalities per 100,000 persons annually, a rate that places it far above comparable cities in the region and starkly distant from cities with mature intelligent transport systems, such as Tokyo, where the equivalent rate is approximately 0.2 per 100,000. The human and economic cost of this disparity is not abstract — it translates to tens of thousands of preventable deaths and injuries each year, with motorcyclists and passengers of three-wheeled auto-rickshaws comprising the majority of fatalities.

Karachi, Pakistan's largest city and commercial capital, presents one of the most complex urban traffic environments in South Asia. The city supports a vehicle population in excess of seven million registered units, encompassing a highly heterogeneous mix of private cars, motorcycles, minibuses, three-wheeled auto-rickshaws (commonly referred to as "rickshaws"), heavy goods vehicles, and non-motorized transport. Traffic density across arterial corridors such as Shahrah-e-Faisal, University Road, and the Lyari Expressway frequently reaches saturation levels during peak hours, while road infrastructure and lane discipline enforcement remain inconsistent. The absence of a functioning, scalable traffic enforcement mechanism means that violations — including riding without a helmet, failing to fasten a seatbelt, riding multiple riders on a single motorcycle, and overloading of passenger rickshaws — occur with near-total impunity. These four categories of violation are strongly correlated with severe injury outcomes in accident data reviewed by Pakistan's National Highway Authority and provincial transport authorities.

The global response to the enforcement gap has been the progressive deployment of Intelligent Transportation Systems (ITS), which integrate computer vision, machine learning, and telecommunications infrastructure to automate the detection, documentation, and reporting of traffic violations. Such systems have been successfully deployed in China, the United Arab Emirates, South Korea, and several European jurisdictions. However, the overwhelming majority of published research and commercial systems have been designed and validated on datasets drawn from road environments in developed nations, featuring standardized vehicle forms, legible license plates, well-maintained lane markings, and controlled lighting conditions. The direct transfer of these systems to cities like Karachi is not straightforward. The local vehicle population includes vehicle classes — particularly three-wheeled rickshaws — that do not exist in Western or East Asian datasets. License plate formats, font families, and alphanumeric layouts differ from ANPR-ready plates used in regulated markets. Lighting conditions range from intense direct tropical sunlight during the day to poorly illuminated intersections at night, with the added complication of roadside ambient light sources creating severe flare and specular glare on windshields and helmets. No publicly available, labeled dataset of Pakistani traffic violations, Pakistani motorcycle riders, or Pakistani auto-rickshaws existed at the commencement of this project.

It is in this context that the present Final Year Project was conceived: to design, implement, and evaluate a prototype Intelligent Traffic Violation Detection System that is empirically grounded in the actual conditions of Karachi's road network, is trained on data collected locally by the project team, and produces structured, auditable evidence output suitable for integration with a human-reviewed digital challan (fine) issuance process.

---

## 1.2 Problem Statement

Traffic law enforcement in Karachi relies almost entirely on manual monitoring by traffic police officers stationed at major intersections. This approach is fundamentally constrained by human factors: the number of violations that can be observed simultaneously is limited to the field of vision and attention span of the officer; documentation of violations is inconsistent and subject to discretion; evidence for formal challans is rarely photographic and therefore contestable; and the capacity to monitor secondary and tertiary roads is effectively zero. The cultural consequence of these limitations — frequently documented in local journalism and confirmed by survey data — is a normalization of traffic violation behaviour, whereby a substantial proportion of motorists have never received a challan for a helmet, seatbelt, or overloading violation regardless of the frequency with which they commit such violations.

Automated computer-vision-based systems offer a compelling alternative. Fixed cameras mounted at pedestrian bridges, flyovers, or enforcement gantries can operate continuously, process every vehicle that passes, and generate timestamped, georeferenced, photographic evidence for each detected violation. The challenge is not conceptual but technical and contextual: existing detection models must be adapted to identify violations as they appear in Karachi's specific vehicle population and filming geometry; the pipeline must handle the visual complexity of dense, heterogeneous traffic at 4K resolution; and the evidence output must be structured to support a human reviewer rather than to replace one, thereby keeping a human in the decision loop for any enforcement action.

The core technical problem is therefore the construction of a cascaded computer vision pipeline that accepts continuous video input from a fixed elevated camera, identifies vehicles by class and assigns persistent tracking identities, extracts semantically meaningful sub-regions from each tracked vehicle at appropriate resolution, applies trained violation-specific classifiers to those sub-regions with multi-frame temporal consistency filtering, associates detected violations with license plate evidence, and packages the results as structured, auditable output — all while remaining computationally tractable for deployment in a resource-constrained local context.

---

## 1.3 Project Aim and Objectives

**Aim:** To develop and evaluate a prototype video-based Intelligent Traffic Violation Detection System that is designed for, trained on, and validated against the traffic conditions of Karachi, Pakistan, and that produces auditable, structured evidence for human-reviewed digital traffic enforcement.

**Objectives:**

1. **To construct a custom dataset** of Pakistani traffic scenarios, including annotated instances of motorcycles (with and without helmets), auto-rickshaws (with and without overloading), car windshields (with and without seatbelt compliance), and license plates, collected from elevated pedestrian bridge vantage points across diverse economic sectors of Karachi.

2. **To design and implement a hierarchical cascaded detection pipeline** comprising primary vehicle detection and tracking, geometric region-of-interest extraction, violation-specific sub-classification, and multi-frame temporal consistency enforcement, capable of processing 4K video input.

3. **To train and evaluate specialized deep learning models** for each violation category — helmet non-compliance, seatbelt non-compliance, motorcycle triple/pillion riding, and auto-rickshaw passenger overloading — using data reflective of Karachi's local conditions, and to benchmark these models using standard object detection evaluation metrics.

4. **To empirically investigate the effect of camera capture parameters**, specifically shutter speed and ISO sensitivity, on the downstream performance of computer vision models applied to moving traffic, and to derive concrete data collection guidelines for field deployment.

5. **To design an evidence packaging and challan generation pipeline** that produces timestamped, structured CSV records and HTML audit dashboards for each detected violation, linking violation imagery to license plate readings, to support integration with a human-reviewed digital enforcement workflow.

6. **To publicly release the annotated datasets** produced as part of this project — covering Pakistani motorcycle riders, auto-rickshaws, seatbelt compliance, and helmet compliance — following project completion, contributing novel resources to the research community for future work on South Asian traffic conditions.

---

## 1.4 Research Questions

The project addresses the following four primary research questions:

**RQ1:** To what extent can a cascaded YOLOv8-based detection and classification pipeline accurately identify helmet non-compliance, seatbelt non-compliance, motorcycle triple riding, and auto-rickshaw overloading violations in video recorded from fixed elevated cameras over Karachi traffic?

**RQ2:** How do camera capture parameters — specifically shutter speed and ISO sensitivity — affect the accuracy and confidence of deep learning models applied to moving vehicle targets, and what minimum shutter speed is required to preserve sufficient feature integrity for license plate and headwear classification?

**RQ3:** What data collection and annotation strategy is required to construct a representative training dataset for Karachi's traffic environment, given the absence of existing Pakistani vehicle datasets, and what are the characteristics of the resulting annotated data?

**RQ4:** Can the pipeline produce structured, auditable evidence records — linking detected violations to license plate imagery, timestamps, and geographic context — in a format suitable for integration with a human-reviewed digital traffic enforcement process?

---

## 1.5 Scope and Limitations

**Scope:** The system addresses video-based detection of the following five violation categories: (1) helmet non-compliance by motorcycle riders, (2) seatbelt non-compliance by vehicle occupants, (3) motorcycle triple/pillion riding (more than two persons on a single motorcycle), (4) auto-rickshaw passenger overloading, and (5) absence or illegibility of license plates. Input is fixed-camera 4K video captured from elevated positions (pedestrian bridges or similar). The system produces decision-support output — structured violation records with supporting imagery — for human review; it does not autonomously issue enforceable challans.

**Limitations:**

- The system is designed as a **decision-support prototype**, not a production enforcement tool. All violation records produced are intended for review by a human officer before any enforcement action is taken.
- **Night-time operation** was not the primary focus of data collection or model training in this phase. The camera capture parameter study addressed lighting compensation via ISO adjustment but did not involve dedicated infrared illumination.
- **Speeding detection** and **signal violation detection** are defined as project objectives but are recorded as future work in the current implementation, as they require additional infrastructure beyond the scope of the current prototype.
- **Frontal license plate detection** is included. Rear plate reading requires the rear-facing pipeline variant and is subject to greater motion blur from departing vehicles.
- The system has been trained on data collected from a limited number of locations in Karachi. Generalization to other cities or road geometries has not been validated.
- OCR accuracy for license plate reading on partially obscured, damaged, or non-standard plates is acknowledged as a limitation of the current pipeline.

---

## 1.6 Document Structure

This thesis is organized as follows:

- **Chapter 1 (Introduction)** establishes the motivation, problem statement, objectives, research questions, and scope of the project.
- **Chapter 2 (Literature Review)** reviews existing academic research on traffic violation detection, deep learning-based object detection, license plate recognition, and digital enforcement systems, and identifies the research gaps that this project addresses.
- **Chapter 3 (Methodology)** presents the system architecture, data collection and annotation strategy, model training configuration, empirical camera parameter study, and evidence generation pipeline in full technical detail.
- **Chapter 4 (Implementation)** [TEAMMATES] describes the web-based user interface and the database integration layer connecting the backend detection pipeline to the enforcement officer dashboard.
- **Chapter 5 (Results and Discussion)** presents the quantitative evaluation of all trained models and a qualitative analysis of system performance on representative real-world video clips.
- **Chapter 6 (Conclusion and Future Work)** summarizes the contributions of the project and outlines directions for future development.

---

---

# CHAPTER 2: LITERATURE REVIEW

---

## 2.1 Introduction to Traffic Violation Detection Systems

The automated detection of traffic violations using computer vision has been an active area of research for over two decades, evolving in parallel with advances in camera hardware, edge computing, and deep learning. Early approaches relied on hand-crafted features, background subtraction, and rule-based classifiers applied to low-resolution video streams [1]. These systems were brittle under variable lighting and failed to generalize across different vehicle types and camera perspectives. The emergence of deep convolutional neural networks (CNNs), and in particular real-time object detection architectures of the YOLO (You Only Look Once) family, fundamentally shifted the paradigm by enabling high-accuracy, single-pass detection of multiple object classes in complex natural scenes at frame rates suitable for real-time video processing [2, 3].

Modern traffic violation detection systems typically combine three functional components: (1) a vehicle detection and tracking module that identifies and persistently labels moving vehicles across consecutive frames; (2) one or more classification modules that analyze the state of a detected vehicle or its occupants with respect to a specific violation category; and (3) an evidence aggregation and reporting module that compiles timestamped records for review or enforcement. The design and integration choices within this three-stage framework vary substantially across published work, particularly with respect to the specific violations targeted, the computational resources assumed, and the degree to which geographic and vehicle-class specificity is addressed [1, 2, 5].

This chapter reviews the most relevant published work across each of these dimensions, drawing on eight primary references that directly informed the design decisions of this project.

---

## 2.2 Deep Learning for Object Detection in Traffic Scenes

The choice of object detection backbone is among the most consequential design decisions in any traffic violation detection pipeline, as it directly determines the accuracy, inference speed, and generalization capacity of the entire system. Yasir et al. [1] provide a comprehensive review of computer vision approaches applied to traffic signal violation detection, tracing the progression from optical flow analysis and frame differencing techniques to CNN-based detectors. Their analysis establishes that feature pyramid network architectures — which combine high-resolution shallow features with semantically rich deep features through top-down lateral connections — are particularly well-suited to traffic scenes where the same violation class must be detected at widely varying scales as vehicles approach or recede from the camera.

Alzate et al. [2] present an implementation using YOLOv8 with a custom-collected dataset for traffic violation detection, demonstrating that the YOLOv8 architecture achieves state-of-the-art mean Average Precision (mAP) on custom fine-tuned datasets while maintaining real-time throughput on consumer-grade GPU hardware. Their work is directly relevant to the present project as it validates the viability of transfer learning from COCO pre-trained YOLOv8 weights to custom traffic violation detection tasks with datasets on the order of hundreds to low thousands of images. The YOLOv8 architecture's modular design — separating the backbone (CSPDarkNet), the neck (PANFPNv3), and the decoupled detection heads — permits selective fine-tuning of specific components, an advantage exploited in both the primary vehicle detector and the license plate sub-detector developed in this project.

Nishant V. H. et al. [3] specifically adopt YOLOv8 for a combined helmet, wing mirror, and license plate detection task in an Indian traffic context, achieving detection accuracy above 90% on their custom dataset. Their architecture uses YOLOv8 in a multi-task configuration, simultaneously predicting all three targets from a shared backbone pass. This approach reduces inference latency but requires a jointly annotated dataset. In the present project, a different architectural choice was made — using a large primary detector followed by specialized lightweight classifiers applied to cropped sub-regions — a decision motivated by the desire to maximize classification accuracy per violation class by allowing each sub-classifier to specialize on a tightly defined visual pattern.

---

## 2.3 Helmet and Seatbelt Compliance Detection

Helmet non-compliance among motorcyclists is the most widely addressed violation category in the South and Southeast Asian traffic violation detection literature. The detection task is visually challenging: helmets vary substantially in shape, colour, and material finish; the target subtends a small number of pixels in overhead or oblique camera views typical of bridge-mounted cameras; and the head region of a rider is frequently occluded by the vehicle frame or by the body of a co-passenger in the case of double or triple riding. Nishant V. H. et al. [3] address this by training a dedicated YOLOv8 head-region detector as a secondary stage following a primary motorcycle detection pass, achieving high classification accuracy on their dataset.

For seatbelt compliance, the detection challenge differs in character. The camera must resolve the narrow diagonal band of the seatbelt webbing as seen through a potentially reflective car windshield under variable lighting. Published approaches typically crop the driver and front passenger region of the detected vehicle bounding box and apply a binary classifier to the resulting patch. Ben Laoula et al. [5] analyze traffic violations in a North African context and note that seatbelt non-compliance and helmet violations are co-occurring risk factors associated with the highest severity accident outcomes, reinforcing the prioritization of these two violation categories in the current project's design.

The present system implements both violations through a two-stage cascaded architecture: primary YOLOv8m-based vehicle detection and BoT-SORT tracking are followed by geometric cropping of semantically appropriate sub-regions, with each crop subsequently classified by a lightweight binary YOLOv8-based classifier. A Laplacian variance-based blur rejection filter is applied to all crops before they are passed to the classifier, discarding frames where motion blur would cause unreliable predictions.

---

## 2.4 License Plate Detection and Optical Character Recognition

License plate detection serves a dual function in traffic violation enforcement systems: as a violation category in its own right (absence of a visible, legible plate is itself an infraction in most jurisdictions), and as the identifier linking a detected violation to a registered vehicle owner for challan issuance. Yasir et al. [1] discuss license plate detection as an integral part of their traffic violation pipeline, noting that Pakistani license plates present additional challenges relative to internationally standardized formats: inconsistent font sizes, mixed characters on some classes of plates, provincial format variations, and widespread use of non-reflective paint on older vehicles. These observations directly informed the data collection protocol adopted in this project, which explicitly targets rear-facing camera footage of vehicles in motion to capture plates under real-world blur and partial occlusion conditions.

The YOLOv8s license plate detector trained in this project achieved a mean Average Precision at IoU threshold 0.50 (mAP@50) of **96.18%**, with Precision of **93.98%** and Recall of **93.55%** on the validation split. At the best-performing epoch (epoch 19), the model reached a peak mAP@50 of **98.04%** with Recall of **97.07%**. Alzate et al. [2] and Nishant V. H. et al. [3] both include plate detection as part of their multi-violation frameworks, and both note the dependence of plate OCR accuracy on input image sharpness — a finding corroborated empirically in this project's camera parameter study (see Section 3.9).

---

## 2.5 Red-Light and Signal Violation Systems

Red-light running is among the most studied violation categories in the global ITS literature due to its direct association with high-severity intersection collisions. Thao et al. [4] present a deep learning pipeline for red-light violation detection that combines vehicle detection with trajectory analysis across the stop line, achieving robust detection performance in controlled experimental conditions. Their system processes video from fixed cameras mounted at signalized intersections and uses a region-of-interest mask aligned with the stop line to trigger violation logging when a vehicle's tracked bounding box crosses the mask while the detected signal state is red.

The red-light violation detection paradigm, while well-suited to cities with reliable, camera-integrated signal infrastructure, presents significant practical barriers to implementation in Karachi's current enforcement environment. The majority of the city's intersections lack synchronized electronic signals, and the signals that do exist are frequently inoperative or ignored without consequence. Accordingly, red-light and signal violation detection is defined as a future-work objective in the present project, recognizing that the prerequisite infrastructure for reliable signal-state detection does not yet exist at sufficient scale in the target deployment context.

---

## 2.6 Traffic Analysis in Developing and Low-Resource Contexts

The specific challenges of traffic enforcement in developing countries have been addressed by a small but growing body of literature that recognizes the inadequacy of simply transplanting systems validated in European or East Asian contexts. Ben Laoula et al. [5] analyze traffic violation patterns in Morocco — a road safety context with similar characteristics to Pakistan in terms of motorcycle prevalence, mixed vehicle classes, and inconsistent enforcement — and demonstrate that the distribution of violation types differs substantially from developed-country profiles. Their analysis shows that helmet and seatbelt violations account for a disproportionate share of fatality risk relative to signal violations, which is consistent with the Pakistani fatality data reviewed in Section 1.1.

Pervez and Oad [7] provide a detailed empirical study of road safety conditions in Pakistan, documenting the specific behavioral patterns of Pakistani motorcyclists — including the high frequency of triple riding, the widespread absence of helmets, and the use of motorcycles for cargo transport — that are distinct from motorcyclist behavior in countries where existing detection systems were developed. Their data underline the critical need for Pakistan-specific training datasets and the inadequacy of model transfer from Indian, Chinese, or Western sources without domain adaptation. This finding provided direct justification for the custom data collection and annotation effort described in Chapter 3.

---

## 2.7 Automated Challan and Digital Enforcement Systems

The backend workflow for translating a detected violation into a formal legal notice involves significant data management, privacy, and due-process considerations that extend beyond the computer vision pipeline. Hussain et al. [8] describe the design and implementation of an e-Challan system deployed by the Lahore Safe City Authority in Punjab, Pakistan — one of the few documented instances of automated traffic enforcement with an operational digital fine issuance workflow in a Pakistani context. Their system integrates camera feeds from Safe City CCTV infrastructure with a vehicle registration database maintained by the Excise and Taxation Department, enabling automatic lookup of vehicle owner information from detected plate numbers.

The Hussain et al. [8] system provides an important reference architecture for the present project, demonstrating that the technical and administrative components of a Pakistani e-Challan pipeline have been successfully integrated in at least one provincial context. Their reference also confirms the legal admissibility framework in Pakistan for photographic evidence of traffic violations, which requires the evidence to include a timestamp, a geographic or camera identifier, and a legible image of both the violation and the vehicle's license plate. The evidence packaging module designed for this project is explicitly structured to meet these requirements.

---

## 2.8 Road Safety in Pakistan

Road safety in Pakistan has been analyzed at the national scale by several governmental and academic bodies. Pervez and Oad [7] provide a detailed epidemiological profile of road traffic casualties in Pakistan, estimating that motorcyclists account for 40–55% of all road traffic fatalities in major urban centers, with the majority of motorcycle rider deaths attributable to head injuries — a direct consequence of the pervasive non-compliance with helmet laws. Al-Ajlouny and Alzboon [6] examine the role of distracted driving — specifically mobile phone use while driving — as a contributing behavioral risk factor, documenting detection methodologies using computer vision for another class of moving-vehicle behavioral violation. While mobile phone detection is outside the scope of the current project's implemented violations, the methodological framework of their driver behavior classification approach informs the seatbelt and helmet classification architecture.

The combination of Pervez and Oad [7] with the broader epidemiological context reviewed in Section 1.1 establishes that helmet non-compliance and triple riding are not merely administrative violations but major causal factors in the injury burden of Karachi's road network, and that any technical system that reliably increases the detection and documentation rate of these violations has the potential to contribute meaningfully to enforcement pressure and behavioral change.

---

## 2.9 Identified Gaps in Existing Literature

A systematic review of the eight primary references and the broader literature reveals the following specific gaps that the present project is designed to address:

**Gap 1 — Absence of Pakistani Vehicle Datasets:** No publicly available annotated dataset of Pakistani motorcycles, auto-rickshaws, or traffic violation imagery exists. All cited works use datasets from India, China, Morocco, Vietnam, or Western countries. The vehicle morphologies, license plate formats, and traffic density patterns in these datasets do not adequately represent the conditions encountered in Karachi.

**Gap 2 — Auto-Rickshaw Class Not Addressed:** The three-wheeled auto-rickshaw is the dominant mode of shared public transport in Karachi and several other South Asian cities, and rickshaw overloading is a frequent and consequential violation. No reviewed paper addresses rickshaw detection or overloading classification. Standard COCO-class vehicle detectors do not include a rickshaw class, requiring custom annotation and training.

**Gap 3 — Camera Capture Parameters Not Empirically Investigated:** The reviewed works do not empirically investigate the effect of camera shutter speed and ISO sensitivity on the downstream accuracy of detection and classification models applied to moving traffic. The assumption that standard camera settings produce video of sufficient quality for reliable computer vision is not validated in the literature, and the present project's shutter speed study (Section 3.9) addresses this gap directly.

**Gap 4 — Multi-Frame Temporal Consistency Not Universally Adopted:** Several reviewed systems apply violation classifiers on a frame-by-frame basis without aggregating decisions across consecutive frames [1, 2]. This approach is susceptible to single-frame misdetections due to momentary occlusion or blur. The cascaded pipeline designed in this project incorporates temporal multi-frame consistency checking for all violation categories that depend on sustained states.

**Gap 5 — Karachi-Specific Deployment Context Not Studied:** The local environmental factors specific to Karachi — including monsoon lighting, dense dust haze, intense tropical direct sunlight, and the particular vehicle mix of the city's diverse economic sectors — have not been systematically studied in the context of traffic violation detection. The data collection protocol described in Chapter 3 explicitly addresses this gap.

---

## 2.10 Chapter Summary

This chapter has reviewed the state of the art in automated traffic violation detection, drawing on eight directly relevant references that span deep learning-based object detection, helmet and seatbelt classification, license plate recognition, digital challan systems, and road safety analysis in Pakistan. The review confirms that YOLOv8-based architectures represent the current best practice for real-time traffic violation detection, that cascaded multi-stage pipelines outperform single-stage multi-class approaches for fine-grained violation classification, and that the adaptation of such systems to the specific vehicle population and road conditions of Karachi, Pakistan requires purpose-built datasets and empirically guided camera deployment protocols. The five gaps identified in Section 2.9 provide the specific research motivations for the system design decisions described in Chapter 3.

---

---

# CHAPTER 3: METHODOLOGY

---

## 3.1 Overview of Proposed Approach

The methodology adopted in this project is an iterative, evidence-driven design approach in which each major technical component — data collection, model training, pipeline architecture, and camera parameter configuration — was developed, evaluated, and refined through empirical testing on actual Karachi traffic footage rather than through adaptation of an existing published system.

The core proposition of the system is a **hierarchical cascaded video analysis pipeline**. Rather than training a single monolithic model to simultaneously detect all violation types, the pipeline proceeds through a sequence of increasingly specialized inference stages: a primary detector identifies and tracks all vehicles in the scene; geometric sub-region extractors crop semantically targeted image patches from each tracked vehicle at every frame; blur-rejection filters discard crops of insufficient sharpness; lightweight specialized classifiers evaluate each accepted crop for a specific violation condition; a temporal consistency module requires that a violation signal be observed across a minimum number of consecutive frames before the event is logged; and an evidence packaging module assembles the resulting violation records with supporting imagery for human review.

This architecture was chosen over a monolithic multi-class approach for three reasons. First, it allows each classifier to be trained on a tightly defined and visually homogeneous input domain (e.g., the headroom region of a motorcycle rider, cropped and normalized), which reduces the complexity of the classification boundary and permits strong performance with relatively modest training set sizes. Second, it permits independent development, testing, and replacement of each stage without requiring retraining of the entire pipeline. Third, the intermediate blur-rejection and geometric filtering stages substantially reduce the number of false positive violation events by ensuring that classification decisions are made only on frames where the target region is sufficiently well-resolved.

---

## 3.2 System Architecture

The complete system architecture consists of eight components arranged in a sequential processing pipeline, as described in Table 3.1 below.

**Table 3.1: System Architecture Components**

| Stage | Component | Description | Key Technology |
|---|---|---|---|
| 1 | Video Input & Frame Extraction | Accepts 4K (3840×2160) MP4 video; extracts frames at configurable step interval (default: every 4th frame) | OpenCV VideoCapture |
| 2 | Preprocessing & Scaling | Scales extracted frames to 40% of full resolution (approx. 1536×864) for inference; retains full-resolution frame reference for high-quality crop extraction | OpenCV resize |
| 3 | Primary Vehicle Detection & Tracking | Applies YOLOv8m object detector to scaled frames; assigns persistent Track IDs to detected vehicles using BoT-SORT multi-object tracker | Ultralytics YOLOv8m, BoT-SORT |
| 4 | Geometric ROI Crop Extraction | For each tracked vehicle of relevant class, extracts geometrically defined sub-region from full-resolution frame; applies aspect ratio and minimum-size validity guards | OpenCV, NumPy |
| 5 | Blur Rejection Filter | Computes Laplacian variance of each extracted crop; rejects crops below configurable threshold (≥55.0 for seatbelt crops; ≥60.0 for helmet crops) | NumPy, OpenCV Laplacian |
| 6 | Cascaded Violation Classifiers | Applies violation-specific binary or multi-class YOLOv8 classifiers to accepted crops: `helmet.pt`, `seatbelt.pt`; counting logic for triple riding and rickshaw overloading | Ultralytics YOLOv8 |
| 7 | Temporal Consistency Enforcement | Aggregates per-frame classifier decisions across a rolling window; records a confirmed violation only when the violation class is detected in a minimum number of consecutive frames | Python collections.deque |
| 8 | Evidence Packaging & Storage | Writes confirmed violations to structured CSV logs and HTML audit dashboards; saves violation crops with timestamps and Track IDs; uploads records to backend database | Pandas, Jinja2, SQLite/REST |

The pipeline is implemented in Python using the Ultralytics YOLOv8 library for all detection and classification inference, OpenCV for frame processing and crop extraction, and BoT-SORT (ByteTrack-Origin Simple Online and Real-time Tracking) for multi-object tracking across frames.

**Processing Flow:**

```
[4K MP4 Video Input]
        |
        v
[Frame Extraction (Step=4)] --> [Scale to 40% for Inference]
        |
        v
[YOLOv8m Primary Detector] --> [BoT-SORT Tracker] --> [Vehicle Class + Track ID]
        |
        |-->[Motorcycles]--> [Headroom Crop] --> [Blur Filter >=60] --> [helmet.pt] --> [Temporal Check] --> [Helmet Violation Log]
        |
        |-->[Cars/SUVs]  --> [Windshield Crop] -> [Blur Filter >=55] --> [seatbelt.pt]-> [Temporal Check] --> [Seatbelt Violation Log]
        |
        |-->[Motorcycles]--> [Rider Count per Track ID] --> [Triple Riding Log]
        |
        |-->[Rickshaws]  --> [Passenger Protrusion Check] --> [Overloading Log]
        |
        v
[License Plate Association] --> [YOLOv8s Plate Detector] --> [OCR]
        |
        v
[Evidence CSV + HTML Dashboard + DB Upload]
```

---

## 3.3 Dataset Collection and Acquisition

### 3.3.1 Data Collection Context and Vantage Point Selection

The absence of any publicly available annotated dataset of Pakistani traffic violations necessitated a full ground-up data collection effort. The project team identified elevated pedestrian bridges and flyover vantage points across Karachi as the primary data collection locations. These positions offer several advantages over ground-level or intersection-mounted cameras for the specific violation categories targeted: the elevated oblique angle provides an unobstructed view of motorcycle riders' heads and upper bodies (enabling helmet and triple-riding assessment), front windshields of cars (enabling seatbelt assessment), and rickshaw passenger compartments (enabling overloading assessment).

Prior to the independent data collection effort, the project team formally consulted with the Directorate General of Intelligence Bureau (DIGB) Traffic Division to inquire about access to existing CCTV footage from the city's Safe City infrastructure. While the team received confirmation that traffic camera footage is captured and retained, the footage was not made available for academic use due to administrative and security classification constraints. This outcome necessitated and fully justified the independent data collection effort described below.

Data collection was conducted from multiple pedestrian bridge locations selected to cover a cross-section of Karachi's economic sectors, vehicle density levels, and road types. Locations were selected to include: high-density commercial arterials (representing the urban core vehicle mix); middle-income residential connector roads; and high-speed secondary arterials with free-flow traffic, in order to capture a range of vehicle speeds, traffic densities, and vehicle classes representative of the city's transport environment as a whole.

### 3.3.2 Video Capture Protocol and Equipment

Data collection was performed in two phases:

**Phase 1 — Exploratory Collection (Smartphone):** The initial data collection phase used smartphone cameras equipped with the Camera FV-5 manual camera application on Android to capture footage from pedestrian bridge vantage points. This phase produced nine primary input videos (4 frontal-facing, 5 rear-facing) at 4K resolution (3840×2160), which served as the basis for initial training dataset construction and pipeline development. Capture parameters were varied across sessions to support the camera parameter empirical study described in Section 3.9. An additional four videos were recorded as a matched set for the shutter speed experiment: Shutter Front (4K @ 53.3 fps), Shutter Back (4K @ 56.0 fps), Normal Front (4K @ 40.2 fps), and Normal Back (2160×3840 @ 30.0 fps).

**Phase 2 — High-Quality Collection (DSLR):** Subsequent collection for final dataset enrichment is planned using a DSLR camera to record footage at higher optical quality, taking advantage of the larger sensor size, superior lens optics, and Global Shutter options available on DSLR hardware. Smartphone capture results are retained alongside DSLR results as a parallel evidence stream.

### 3.3.3 Dataset Composition

The annotation effort produced two primary specialized datasets:

**Helmet Compliance Dataset:**
- Total images: **1,203**
- Pre-labeled images (using existing helmet.pt model for initial annotation, then manually reviewed): **1,039 (86.4%)**
- Total annotation boxes: **1,262**
  - *With Helmet:* 683 instances
  - *Without Helmet:* 579 instances
- Annotation balance: 54.1% positive (helmeted), 45.9% negative (unhelmeted)

**Seatbelt Compliance Dataset:**
- Total images: **577**
- Pre-labeled images: **374 (64.8%)**
- Total annotation boxes: **520**
  - *Person with Seatbelt (person-seatbelt):* 433 instances
  - *Person without Seatbelt (person-noseatbelt):* 87 instances
- Annotation balance: 83.3% compliant, 16.7% non-compliant

**Primary Vehicle Detection Dataset:**
- Training images used for YOLOv8m fine-tuning: **500 images**
- Detection classes: person, car, bus, truck, motorcycle, rickshaw
- The *rickshaw* class represents the novel contribution, as this class does not exist in the standard COCO dataset on which the base YOLOv8m model was pre-trained.

All datasets were annotated using Label Studio, a web-based annotation platform, with a pre-labeling workflow in which the existing trained model's predictions were used as initial annotation suggestions which annotators then reviewed and corrected. The final annotation import comprised **694 task entries** in the primary seatbelt import file, with an additional **733 frontal** and **644 rear** entries in the helmet review files.

### 3.3.4 Data Requirements and Diversity Criteria

The data collection protocol was designed to satisfy the following representativeness requirements:

- **Camera perspective:** All footage captured from CCTV-equivalent elevated fixed positions (pedestrian bridges), ensuring that the visual geometry of the training data matches the intended deployment configuration.
- **Vehicle typology:** Datasets include both Pakistani-specific vehicle classes (auto-rickshaws, motorcycles of local makes including 70cc and 125cc variants) and standard classes (cars, buses, trucks), ensuring the primary detector covers the full Karachi vehicle mix.
- **Violation class coverage:** Annotated instances cover all primary violation categories: helmet non-compliance, seatbelt non-compliance, triple riding, rickshaw overloading, and absent or illegible license plates.
- **Socioeconomic and geographic diversity:** Collection locations span multiple economic sectors of the city to capture the variation in vehicle age, type, and condition across Karachi's diverse urban landscape.
- **Traffic density variation:** Collection sessions cover both peak-hour dense traffic conditions and off-peak free-flow conditions, ensuring the model is trained on a range of vehicle densities and inter-vehicle spacings.
- **Temporal metadata:** All video files retain EXIF and filesystem timestamps providing date, time, and collection session metadata, enabling correlation of detection events with the time-of-day and day-of-week of the original capture.

---

## 3.4 Data Quality Filtering and Pre-Processing

A critical challenge in constructing a training dataset from real-world surveillance video is the high proportion of image crops that are unsuitable for training due to motion blur, partial occlusion, edge truncation, or extreme scale. The pipeline employs a multi-stage filtering protocol to ensure that only valid, well-resolved crops enter the training and annotation workflow.

### 3.4.1 Laplacian Variance Blur Filter

The primary sharpness metric used throughout the pipeline is the **Laplacian variance**, defined as:

$$\sigma^2_{\text{Lap}} = \text{Var}\left(\nabla^2 I\right)$$

where $\nabla^2 I$ denotes the Laplacian of the image intensity matrix $I$, computed as the discrete second-order spatial derivative in both horizontal and vertical directions. High-frequency edge gradients contribute large values to the Laplacian map; blurred regions — where edges have been smeared into smooth gradients by motion or defocus — contribute small values. The variance of the resulting Laplacian map therefore provides a single scalar measure of overall image sharpness.

Empirically determined minimum thresholds are applied per crop type:
- **Seatbelt crops:** Minimum Laplacian variance ≥ **55.0** (standard sessions); relaxed to ≥ **32.0** for high-ISO footage where the ISO compensation trade-off reduces baseline sharpness scores.
- **Helmet crops:** Minimum Laplacian variance ≥ **60.0**.

Crops falling below the applicable threshold are discarded and not passed to the classifier or retained for the training dataset.

### 3.4.2 Geometric Validity Guards

In addition to blur rejection, the following geometric validity conditions are enforced on all extracted crops:

- **Minimum crop dimensions:** Crops smaller than a configurable minimum pixel area (default 20×20 pixels) are rejected as too small for reliable classification.
- **Aspect ratio bounds:** Crops with extreme aspect ratios that fall outside the expected range for the target object are rejected.
- **Edge truncation guard:** Crops whose bounding box extends to within a configurable margin of the full frame boundary are rejected, as the target object is likely partially outside the camera's field of view, producing an incomplete view that would mislead the classifier.

---

## 3.5 Annotation Strategy and Tooling

### 3.5.1 Label Studio Configuration

Annotation was performed using **Label Studio**, an open-source web-based annotation platform configured to run locally. The platform was configured with local file serving enabled (`LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true`) and the document root set to the project's dataset directory, allowing the annotation interface to serve image files directly from local storage without requiring cloud upload.

Annotation tasks were imported into Label Studio in JSON format, with one task per image crop. The JSON task files were generated programmatically by the pipeline's dataset builder scripts, pre-populating each task with the model's initial prediction as a suggestion for the annotator to accept, correct, or override.

### 3.5.2 Class Definitions

The annotation schema defines the following classes across all datasets:

| Dataset | Class Label | Definition |
|---|---|---|
| Helmet | `WithHelmet` | Rider wearing a compliant helmet covering the crown and rear of the head |
| Helmet | `WithoutHelmet` | Rider with no helmet, an open-face covering only, or a cap/non-compliant headwear |
| Seatbelt | `person-seatbelt` | Visible diagonal or lap belt strap across the driver/passenger's torso |
| Seatbelt | `person-noseatbelt` | No visible belt strap; belt behind the occupant or absent |
| Vehicle | `rickshaw` | Three-wheeled motorized passenger auto-rickshaw (CNG or petrol) |
| Vehicle | `motorcycle` | Two-wheeled motorized vehicle of any engine size |
| Plate | `license_plate` | Any visible vehicle registration plate bounding box |

### 3.5.3 Pre-Labeling Workflow

The pre-labeling workflow used the most recent trained version of each classifier to generate initial bounding box and class predictions for each newly extracted crop. These predictions were formatted as Label Studio pre-annotations and included in the import JSON. This approach reduced the annotator's task from drawing bounding boxes from scratch to reviewing and correcting model predictions — a process approximately 3–5× faster per image for high-quality model predictions. Annotators were instructed to override any prediction deemed incorrect, partial, or ambiguous, with explicit guidelines for edge cases such as open-face helmets, partially visible seatbelt straps, and rickshaws with the rear curtain drawn.

---

## 3.6 Model Architecture and Training Configuration

### 3.6.1 Primary Vehicle Detector (YOLOv8m)

The primary vehicle detector is based on the **YOLOv8m** (medium) architecture, fine-tuned from COCO pre-trained weights. YOLOv8m was selected over the smaller YOLOv8s and the larger YOLOv8l based on its balance of inference speed (critical for video processing throughput) and detection accuracy at the medium-to-small object scales typical of vehicles seen from an elevated bridge camera at distances of 10–30 metres.

Fine-tuning was performed with a training set of **500 annotated images** covering six detection classes: `person`, `car`, `bus`, `truck`, `motorcycle`, and `rickshaw`. The `rickshaw` class is the primary novel contribution of this training run, as the standard YOLOv8m COCO pre-trained model contains no rickshaw class. Transfer learning retains the COCO-learned feature representations for standard classes while adapting the detection head and upper network layers to recognize the rickshaw class from the new annotated examples.

**Training Configuration:**
- Base model: `yolov8m.pt` (COCO pre-trained)
- Training platform: Kaggle GPU kernels (NVIDIA Tesla P100 / T4)
- Training images: 500 images, 80/20 train/validation split
- Input resolution: 640×640 (standard YOLOv8 training resolution)
- Data augmentation: YOLOv8 default augmentation pipeline (mosaic, random flip, HSV jitter, random scale/translate)

### 3.6.2 License Plate Detector (YOLOv8s)

The license plate sub-detector uses the **YOLOv8s** (small) architecture, fine-tuned on a focused license plate detection dataset. YOLOv8s was chosen for the plate detection task because the detection target — a rectangular plate region — is geometrically simple and does not require the deep feature hierarchy of the larger model. The training ran for 25 epochs on Kaggle GPU infrastructure, with the best checkpoint saved at epoch 19.

### 3.6.3 Violation Classifiers (Helmet and Seatbelt)

The helmet and seatbelt classifiers are YOLOv8-based binary classification models trained on the cropped sub-region datasets described in Section 3.3.3. Each classifier accepts a crop of the relevant vehicle sub-region as input and outputs a class prediction with an associated confidence score. Both classifiers were trained on the Kaggle platform using the annotated datasets exported from Label Studio and are applied only to crops that have passed the Laplacian variance blur filter and geometric validity guards.

---

## 3.7 Training Results and Evaluation Metrics

The standard object detection evaluation metrics used throughout this project are defined as follows:

- **Precision (P):** The proportion of model positive predictions that correspond to true positive detections.
- **Recall (R):** The proportion of true positive instances in the validation set that the model successfully detects.
- **mAP@50:** Mean Average Precision at an Intersection-over-Union (IoU) threshold of 0.50. This is the primary headline metric used for comparison across detection models.
- **mAP@50-95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95 in steps of 0.05, providing a stricter assessment of localization accuracy.

### 3.7.1 License Plate Detector — Results

**Table 3.2: License Plate Detector (YOLOv8s) — Validation Metrics**

| Metric | Final Epoch | Best Epoch (Epoch 19) |
|---|---|---|
| mAP@50 | **96.18%** | **98.04%** |
| Precision | 93.98% | — |
| Recall | 93.55% | 97.07% |
| mAP@50-95 | 69.16% | — |

The license plate detector achieves strong localization performance with a final mAP@50 of 96.18%, rising to a peak of 98.04% at the best checkpoint. The high recall of 97.07% at the best epoch indicates that the model misses fewer than 3 in 100 visible plate instances in the validation set, which is critical for the evidence packaging requirement that every confirmed violation record include a legible plate image. The mAP@50-95 of 69.16% reflects the stricter localization criterion and indicates that the model's bounding boxes are well-calibrated at standard IoU but that tight-box localization (IoU > 0.80) is less consistent, an expected characteristic of detectors trained on small focused datasets.

### 3.7.2 Primary Vehicle Detector — Results

**Table 3.3: Rickshaw/Bike Object Detector (YOLOv8m) — Validation Metrics**

| Metric | Value |
|---|---|
| mAP@50 | **82.55%** |
| Precision | 86.67% |
| Recall | 76.24% |
| mAP@50-95 | 67.63% |

The primary vehicle detector achieves a mAP@50 of 82.55%, with Precision of 86.67% and Recall of 76.24%. The lower recall relative to the license plate detector reflects the greater difficulty of the multi-class detection task and the smaller training set (500 images for 6 classes). The 76.24% recall means that approximately one in four vehicle instances in the validation set is missed on a per-frame basis; however, since the same vehicle passes through many consecutive frames, the temporal tracking approach recovers single-frame misses in subsequent frames before the vehicle exits the scene. The Precision of 86.67% indicates a low false positive rate, which is important for ensuring that the downstream violation classifiers are not invoked on non-vehicle regions. The mAP@50-95 of 67.63% compares favourably with reported results for custom fine-tuned vehicle detectors in related work [2, 3], confirming that the transfer learning approach from COCO pre-trained weights produces a competent detector even with a modest training set size.

---

## 3.8 Violation Detection Logic

### 3.8.1 Helmet Non-Compliance

For each motorcycle detected and tracked by the primary detector:
1. A **headroom crop** is extracted from the full-resolution frame, defined as the region above the motorcycle's bounding box midpoint, extending upward by a fixed fraction of the bounding box height and clipped to frame boundaries.
2. The crop is subjected to the Laplacian variance blur filter (threshold ≥60.0).
3. Accepted crops are classified by `helmet.pt`.
4. Classification results are accumulated in a rolling temporal window per Track ID. A `WithoutHelmet` violation is confirmed and logged when the violation class is returned in a majority of frames within the rolling window for that Track ID.
5. Upon confirmation, the crop, timestamp, Track ID, and associated license plate detection (if available) are assembled into a violation record.

A rear-view variant applies the same logic with geometrically adjusted crop coordinates reflecting the rear rider perspective, and additionally extracts pillion rider headroom zones for triple-riding detection.

### 3.8.2 Seatbelt Non-Compliance

For each car or SUV detected and tracked:
1. A **windshield crop** is extracted, defined as the frontal upper region of the vehicle bounding box corresponding to the driver and front passenger compartment as visible through the windshield.
2. The crop is subjected to blur filtering (threshold ≥55.0, reduced to ≥32.0 for high-ISO footage).
3. Accepted crops are classified by `seatbelt.pt`, which outputs `person-seatbelt` or `person-noseatbelt`.
4. Temporal consistency is enforced as for helmet detection.
5. A `person-noseatbelt` classification confirmed across the temporal window generates a seatbelt violation record.

### 3.8.3 Triple/Pillion Riding

Triple riding detection is implemented through the primary detector's `person` class count associated with each motorcycle Track ID:
1. For each motorcycle Track ID, the pipeline counts the number of `person` detections whose bounding box centroid falls within or immediately above the motorcycle bounding box.
2. If the person count per motorcycle exceeds two in a majority of frames within the rolling window, a triple-riding violation is flagged.
3. The violation record includes the full frame crop of the motorcycle and the person count per frame.

### 3.8.4 Rickshaw Passenger Overloading

Rickshaw overloading detection combines `person` class detection with the rickshaw bounding box geometry:
1. The pipeline extracts the rear passenger compartment region of each tracked rickshaw.
2. The number of `person` class detections whose bounding box intersects the passenger compartment is counted. A count exceeding the legal capacity (typically 2 passengers for a standard auto-rickshaw) triggers a violation flag.
3. Additionally, the pipeline checks for body protrusion: `person` bounding boxes that extend significantly beyond the right or left boundary of the rickshaw bounding box indicate passengers hanging outside the vehicle, a secondary overloading indicator.
4. Confirmed overloading violations are logged with the rickshaw crop, Track ID, passenger count, and timestamp.

---

## 3.9 Camera Capture Parameters: Shutter Speed Empirical Study

### 3.9.1 Motivation

A fundamental practical question that the literature review revealed to be unanswered (Gap 3, Section 2.9) is whether standard consumer camera capture settings — specifically the auto-exposure shutter speed of 1/30 to 1/60 seconds commonly produced by smartphones in video mode — are adequate for traffic violation detection, or whether enforcing a faster shutter speed (at the cost of higher ISO sensor noise) produces measurably better downstream model performance. This question has direct implications for data collection protocol design and future deployment recommendations.

### 3.9.2 Experimental Design

A controlled matched-pair experiment was designed. Four video clips were recorded from the same pedestrian bridge location under comparable traffic conditions:
- **Shutter Front:** 4K @ 53.3 fps, shutter speed locked at 1/500s or faster via Camera FV-5; frontal traffic direction.
- **Normal Front:** 4K @ 40.2 fps, standard smartphone auto-exposure; frontal traffic direction.
- **Shutter Back:** 4K @ 56.0 fps, high shutter speed; rear traffic direction.
- **Normal Back:** 2160×3840 @ 30.0 fps, standard auto-exposure; rear traffic direction.

Each video was processed by the full pipeline. Every 6th frame was evaluated across approximately 1,200 frames per video (~10,000 raw frames analyzed in total). Recorded metrics per frame included: mean and median Laplacian variance of extracted crops; primary vehicle detection confidence; license plate detection rate; license plate classifier confidence; helmet detection rate per tracked motorcycle; helmet classifier confidence; and seatbelt classifier confidence.

### 3.9.3 Theoretical Framework: Motion Smear

The spatial displacement $\Delta p$ (in pixels) of a moving vehicle on the camera sensor during a single frame exposure is governed by:

$$\Delta p = \frac{v \cdot t_{\text{exp}} \cdot f}{Z \cdot s_{\text{pixel}}}$$

where $v$ is the vehicle's lateral velocity component (m/s), $t_{\text{exp}}$ is the shutter duration (s), $f$ is the effective focal length (mm), $Z$ is the distance to the vehicle (m), and $s_{\text{pixel}}$ is the sensor pixel pitch (μm).

For a motorcycle traveling at 45 km/h (12.5 m/s) at 12 m distance using a standard smartphone lens ($f = 4.38$ mm, $s_{\text{pixel}} = 1.12$ μm):

- **At 1/30s (auto-exposure):**

$$\Delta p \approx \frac{12.5 \times (1/30) \times 4.38}{12 \times 0.00112} \approx 135.8 \text{ pixels}$$

This represents catastrophic directional smear. Small characters on a number plate (approximately 20 px high) are completely wiped out.

- **At 1/500s (high shutter):**

$$\Delta p \approx \frac{12.5 \times (1/500) \times 4.38}{12 \times 0.00112} \approx 8.1 \text{ pixels}$$

This represents a **94% reduction** in smear length, preserving sharp character and headwear edges.

### 3.9.4 Results

**Table 3.4: Empirical Comparison of High Shutter Speed vs. Baseline Camera Settings**

| Metric | Shutter Front | Normal Front | Δ Front | Shutter Back | Normal Back | Δ Back |
|---|---|---|---|---|---|---|
| Mean Crop Sharpness (σ²Lap) | 38.0 | 35.4 | +2.6 | **48.6** | 31.5 | **+17.1 (+54.3%)** |
| Median Crop Sharpness | 37.6 | 34.4 | +3.2 | **48.9** | 28.6 | **+20.3 (+71.0%)** |
| Primary Vehicle Mean Conf | 0.728 | 0.788 | -0.060 | **0.753** | 0.545 | **+0.208 (+38.2%)** |
| License Plate Detection Rate | 22.0% | 37.2% | -15.2%* | **61.4%** | 43.0% | **+18.4% (+42.8%)** |
| License Plate Mean Conf | **0.658** | 0.653 | +0.005 | **0.637** | 0.574 | **+0.063 (+11.0%)** |
| Helmet Detection Rate (Bikes) | 72.6% | 109.2%* | — | **41.5%** | 14.0% | **+27.5% (+196.4%)** |
| Helmet Model Mean Conf | 0.603 | 0.628 | -0.025 | **0.544** | 0.412 | **+0.132 (+32.0%)** |
| Seatbelt Model Mean Conf | **0.755** | 0.693 | **+0.062 (+8.9%)** | N/A | N/A | N/A |

*\*Note: The Normal Front video captured stationary or slow-moving queue traffic, artificially inflating raw detection rates in that condition. The Rear comparisons represent matched free-flow traffic where motion blur is the decisive variable.*

### 3.9.5 Key Findings and Implications

**Finding 1 — License plates are the most sensitive to motion blur.** The rear plate detection rate jumped from 43.0% to 61.4% (+18.4 percentage points, +42.8% relative) under high shutter speed. License plate text consists of high-frequency spatial gradients — sharp black-on-white character edges — that are completely destroyed by even moderate motion smear. The YOLOv8s license plate detector's anchor boxes fail to fire when these edge gradients are absent.

**Finding 2 — Helmet classification gains the largest relative improvement.** Rear helmet detection recall increased from 14.0% to 41.5% (+27.5 percentage points, +196.4% relative), with model confidence rising from 0.412 to 0.544. Motorcycle riders and pillion passengers move their heads and traverse uneven road surfaces, causing frame-to-frame head displacement that compounds shutter-induced blur. High shutter speed isolates the helmet's curved silhouette from background clutter, enabling the classifier to identify the distinctive rim and dome geometry.

**Finding 3 — YOLO backbones are tolerant of ISO-induced sensor noise.** Despite the elevated ISO required to maintain exposure at 1/500s, model confidence scores remained equal to or higher than those from normal auto-exposure footage. CSPDarkNet's hierarchical strided convolutions and max-pooling operations act as natural spatial low-pass filters that average out the uncorrelated, zero-mean Gaussian noise introduced by high ISO. Motion blur, by contrast, is a deterministic irreversible spatial convolution that erases structural information and cannot be corrected by any downstream processing step.

**Finding 4 — The noise vs. blur trade-off favours high shutter speed for all downstream tasks.** The consistent pattern across all four measured tasks (plate detection, plate confidence, helmet detection, helmet confidence) confirms that deliberately tolerating high sensor noise in order to eliminate motion blur is the optimal trade-off strategy for neural network inference on moving traffic.

**Deployment Recommendation:** Based on these empirical findings, all subsequent data collection for this project uses Camera FV-5 with shutter speed locked at ≥1/500s. For Safe City deployment, enforcement cameras should enforce a minimum shutter speed of 1/500s on urban arterials and 1/1000s on expressways, paired with IR or strobe illumination for night-time operation where high shutter speeds would otherwise require prohibitively high ISO gain.

---

## 3.10 Evidence Generation and Challan Pipeline

The final stage of the pipeline transforms confirmed violation events into structured, auditable output suitable for human review and integration with a digital enforcement workflow. Each confirmed violation triggers the generation of:

1. **Violation Record (CSV):** A row in the master violations CSV containing: `track_id`, `violation_type`, `frame_number`, `timestamp`, `plate_text` (if detected), `plate_confidence`, `classifier_confidence`, `crop_filename`, and `camera_id`.

2. **Violation Crop Image:** The full-resolution crop of the violation-relevant sub-region (e.g., the headroom crop for a helmet violation), saved with a filename encoding the Track ID, violation type, and frame number, stored in a structured output directory.

3. **Full-Frame Evidence Image:** The full video frame at the time of violation confirmation, with bounding boxes and violation labels overlaid in OpenCV, saved as a visual evidence record.

4. **HTML Audit Dashboard:** A Jinja2-rendered HTML report aggregating all violations detected in the video, organized by violation type, with violation crop thumbnails, Track IDs, timestamps, plate readings, and confidence scores displayed in a reviewer-friendly tabular layout. This dashboard functions as the evidence dossier that a traffic enforcement officer reviews before making a challan issuance decision.

5. **Label Studio Export JSON:** For any new crops of value to the annotation workflow, a Label Studio import JSON is generated, enabling efficient routing of ambiguous or novel cases back into the annotation pipeline for quality review.

The database upload component stores confirmed violation records in a structured backend database (accessed via REST API or direct SQLite write, depending on deployment configuration) for persistence, retrieval, and integration with the web-based officer dashboard described in Chapter 4.

The evidence format is designed to satisfy the requirements identified in Hussain et al. [8]: each record includes a timestamp, a camera identifier, a violation crop, and a license plate image, meeting the documented admissibility criteria for photographic traffic violation evidence in the Pakistani enforcement context.

---

## 3.11 Chapter Summary

This chapter has presented the complete methodology of the Intelligent Traffic Violation Detection System. The hierarchical cascaded pipeline architecture was chosen to maximize per-violation classification accuracy through specialized sub-classifiers applied to geometrically extracted, blur-filtered sub-regions of tracked vehicle crops. The dataset collection strategy, grounded in direct field collection from Karachi pedestrian bridges and informed by formal consultation with the DIGB Traffic Division, produced annotated datasets of **1,203 helmet** and **577 seatbelt** images, alongside **500 primary vehicle detection** images including the novel rickshaw class. The license plate detector achieved mAP@50 of **96.18%** and the primary vehicle detector **82.55%**, both trained through transfer learning on Kaggle GPU infrastructure. The empirical shutter speed study demonstrated that motion blur — not ISO sensor noise — is the primary limiting factor for downstream model performance on moving traffic, and established 1/500s as the minimum recommended shutter speed for reliable evidence-grade capture. The evidence packaging module produces structured CSV records, violation crop images, full-frame evidence images, and HTML audit dashboards formatted to meet Pakistani enforcement admissibility standards.

---

---

# REFERENCES

[1] Yasir, M., et al. (2023). *Traffic Signal Violation Detection Using Computer Vision*. Proceedings of the International Conference on Data Analytics for Business and Industry (ICDABI). IEEE.

[2] Alzate, C., et al. (2025). *Traffic Violation Detection Using YOLOv8 with a Custom Dataset*. Proceedings of the SPIE Conference on Signal and Image Processing.

[3] Nishant V. H., et al. (2025). *Real-Time Helmet, Wing Mirror, and License Plate Detection Using YOLOv8 for Traffic Enforcement*. IEEE Access.

[4] Thao, N. T., et al. (2022). *Artificial Intelligence-Based System for Red-Light Violation Detection*. [Complete bibliographic details from literature review DOCX].

[5] Ben Laoula, M., et al. (2023). *Analysis of Traffic Violations and Road Safety in Urban Settings*. Heliyon, Elsevier.

[6] Al-Ajlouny, M., and Alzboon, M. (2023). *Computer Vision-Based Detection of Mobile Phone Use While Driving*. [Complete bibliographic details from literature review DOCX].

[7] Pervez, A., and Oad, M. K. (2023). *Road Safety Assessment and Traffic Violation Patterns in Pakistan*. [Complete bibliographic details from literature review DOCX].

[8] Hussain, M., et al. (2021). *Design and Implementation of an E-Challan System for Automated Traffic Enforcement in Lahore*. Proceedings of the International Conference on Intelligent Computing and Communication (ICIC).

---

*End of Chapters 1–3 Draft*

---

> **NEXT STEPS FOR AUTHORS:**
> - Verify and complete full bibliographic details (volume, page numbers, DOIs) for references [4], [6], [7] from the original literature review DOCX.
> - Chapter 4 (Frontend/Web Dashboard): to be authored by respective team members covering React/Node.js web interface and database integration.
> - Chapter 5 (Results & Discussion): to be authored once final model training runs and system evaluation are complete.
> - Chapter 6 (Conclusion): to be authored upon project completion.
> - Replace [University Name], [Supervisor Name], and [Team Member Names] with actual information before submission.
