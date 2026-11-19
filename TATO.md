I would now make TATO a more concrete research proposal. I would also make one important adjustment: the UNI-T UTi120Mobile should be treated as a low-cost thermal observation device for estimating the external thermal behavior of computing hardware, not as a replacement for internal GPU/CPU temperature sensors.

# 1. Assessing your thermal camera: UNI-T UTi120Mobile

UNI-T UTi120Mobile (https://images.openai.com/static-rsc-4/0Sd_jJePkA86-ze4ewwHS_lyVqv4S4CN2QELvPwNlAkN8oKZA9x7BGT2N7RqjHKWuPTJpHOBNtwrB6HnUBZfkXHOtp3oIyc2XyxnoX1Qk-Adf6OfLpUv5KQsu62JSMzPqVWn9-TqCKqO-oBAKCdrKO-8BnnDk8OIAoaQfAGHwbg?purpose=inline)


Usable for a pilot study

Official manufacturer: [UNI-T product specifications](https://meters.uni-trend.com.cn/content/1048.html?utm_source=chatgpt.com)

User manual: [UTi120Mobile manual](https://www.lemona.lt/Files/Instrukcijos/Pdf/UTi120Mobile%20User%20Manual.pdf?utm_source=chatgpt.com)

## Its specifications and research implications

| Specification        | UTi120Mobile                      | Research implication                                               |
| -------------------- | --------------------------------- | ------------------------------------------------------------------ |
| IR resolution        | 120 × 90                          | Suitable for broad thermal regions, not tiny component hotspots    |
| Frame rate           | Up to 25 Hz                       | Adequate for observing relatively slow thermal evolution           |
| NETD                 | Less than 60 mK                   | Can detect small temperature differences under suitable conditions |
| Measurement accuracy | ±2°C or ±2%, whichever is greater | Be careful interpreting small temperature changes                  |
| Temperature range    | -20°C to 400°C                    | More than sufficient for computer hardware                         |
| Spectral range       | 8–14 μm                           | Standard long-wave infrared measurement                            |
| FOV                  | 50° × 38°                         | Requires a controlled camera position and distance                 |
| Emissivity           | Adjustable                        | Important for different hardware surface materials                 |

Sources: UNI-T's product information and user manual.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://meters.uni-trend.com.cn\&sz=32)

meters.uni-trend.com.cn+1



### What this means for TATO

I see three practical limitations.

1\. Resolution

120 × 90 is relatively low resolution.

You should not attempt to identify individual transistors, GPU dies or tiny electronic components.

Instead, define relatively large Regions of Interest (ROIs):

- GPU backplate.
- GPU heatsink.
- GPU exhaust region.
- CPU heatsink.
- Edge-device heatsink.
- Enclosure surface.

2\. Measurement accuracy

The camera's ±2°C or ±2% accuracy means that small absolute temperature differences should not be treated as definitive.

However, it can still be useful for studying repeated thermal patterns and relative changes under controlled conditions.

Use a fixed camera position, emissivity settings and environmental conditions. Do not interpret a 0.5°C change as a meaningful physical difference without validating measurement uncertainty.

3\. Access to actual thermal data

Important feasibility check

This is the first thing I would investigate.

Your camera supports USB-UVC communication and image/video capture. However, that does not automatically mean you can retrieve calibrated per-pixel temperature matrices through the standard application.

There are two possible data paths:

- Preferred: Retrieve radiometric temperature frames or calibrated temperature matrices.
- Fallback: Extract image frames and analyze their spatial temperature patterns using the camera's temperature scale, after validating the mapping.

Do not assume that a saved colorized JPG contains accurate temperature data for every pixel.

There is also an existing community implementation that investigates connecting the UNI-T UTi120M camera to Python through USB:

[UNI-T UTi120 Python project](https://github.com/diegosainz/uni-t-thermal-uti120?utm_source=chatgpt.com).

It may help with experimentation, although you must validate compatibility with your exact device and firmware.

My recommendation: Before finalizing the research, establish whether you can obtain synchronized, quantitative thermal frames. If not, your research must be framed around image-derived relative features rather than precise surface-temperature prediction.

# 2. Revised research positioning

I would retain the TATO name but slightly change the title.

Recommended title

# TATO: Thermography-Assisted Thermal-Aware Adaptive Training Optimization for Energy-Efficient Image Classification Across Heterogeneous Computing Devices

Research domain: Computer Science / Computer Engineering.

Subfields:

- Energy-efficient machine learning systems.
- Thermal-aware computing.
- Predictive resource management.
- Model Predictive Control (MPC).
- Edge and heterogeneous computing.

Why this title?

The original title emphasizes thermal-aware training. The revised title emphasizes the actual contribution: using thermography to assist predictive optimization across different hardware platforms.

I would also avoid claiming that TATO is a universal deep learning optimizer. Your experiments will focus on image classification.

## 3. Revised research gap

Here is the research gap I would use in your proposal.

Proposed research gap

Existing research has explored energy-efficient deep learning training through dynamic GPU power management, performance profiling, and adaptive workload scheduling. Thermal-aware scheduling has also been investigated to mitigate overheating and performance degradation in mobile and embedded computing environments.

However, conventional hardware telemetry primarily characterizes the thermal state through component-level sensor readings, while providing limited spatial information about the external thermal distribution and its evolution across observable hardware surfaces. Infrared thermography offers a complementary source of spatial and temporal thermal observations, potentially providing additional information about heat accumulation and cooling behavior during sustained computational workloads.

The extent to which such thermal-image-derived information improves thermal-state prediction beyond conventional hardware telemetry, and whether it can be effectively incorporated into predictive training workload management, remains an empirical question requiring investigation.

Furthermore, heterogeneous computing platforms exhibit different thermal characteristics and resource-control capabilities. A common optimization framework that integrates telemetry-based monitoring, thermographic observations, and predictive control therefore presents an opportunity to investigate adaptive training strategies across resource-constrained edge devices and higher-performance desktop GPU systems.

This research proposes TATO, a thermography-assisted adaptive training optimization framework based on Model Predictive Control, to investigate whether incorporating spatial and temporal thermal information can improve the trade-off between training energy consumption, execution time, and thermal stability while maintaining classification performance.

### What is actually novel here?

I would separate the novelty into three contributions:

| Contribution                  | Description                                                                                                 |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| C1 — Thermal characterization | A comparative study of training-induced spatial and temporal thermal behavior across heterogeneous devices. |
| C2 — Thermal-state estimation | An evaluation of whether infrared-derived features improve predictions beyond hardware telemetry alone.     |
| C3 — Predictive optimization  | An MPC-based training controller that uses the estimated thermal state to adapt workload intensity.         |

The third contribution is the main system contribution. The second establishes why the thermal camera is worth incorporating.

Importantly, none of these should be presented as a proven gap until the literature review and pilot experiments confirm it.

# 4. Research questions and objectives

I recommend four research questions and four corresponding objectives.

| Research questions                                                                                                                                                                  | Research objectives                                                                                                                                                               |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RQ1. How do sustained image-classification training workloads affect the spatial and temporal thermal characteristics of heterogeneous computing devices?                           | RO1. Characterize the thermal behavior of selected edge and desktop computing platforms using hardware telemetry and infrared thermography under controlled training workloads.   |
| RQ2. To what extent do infrared thermal features provide additional predictive information beyond conventional hardware telemetry for estimating future thermal conditions?         | RO2. Develop and evaluate thermal-state prediction models using telemetry-only and telemetry-plus-thermography inputs.                                                            |
| RQ3. How can thermography-assisted thermal-state prediction be integrated into an MPC-based optimizer to balance energy consumption, training performance, and thermal constraints? | RO3. Design and implement an MPC-based adaptive training optimization framework that dynamically adjusts workload intensity according to predicted thermal conditions.            |
| RQ4. How does the effectiveness of the proposed optimizer vary across heterogeneous computing platforms?                                                                            | RO4. Evaluate and compare the proposed framework across edge and desktop GPU devices in terms of energy efficiency, training performance, thermal stability, and system overhead. |

I would keep these RQs because they establish a logical progression:

RQ1 — Understand

Characterize thermal behavior

RQ2 — Establish value

Does thermography add useful information?

RQ3 — Develop

Build the MPC optimizer

RQ4 — Validate

Test across different hardware platforms

# 5. Proposed system architecture

This is how I envision the complete TATO framework.

## TATO framework architecture

Image classification training workload

CNN / image classification model and dataset

Telemetry collector

Temperature, power, utilization, frequency, memory, fan speed

Thermal observation

UTi120Mobile, image capture, ROI extraction, thermal features

Thermal-state estimation

- Spatial thermal features.
- Temporal thermal features.
- Sensor readings.
- Estimated thermal headroom.
- Predicted future thermal state.

MPC optimization engine

Core contribution

1. Predict future thermal behavior.
2. Evaluate candidate workload configurations.
3. Minimize the optimization cost over a prediction horizon.
4. Select the next control action.

Adaptive workload controller

Power / frequency

Batch size

Duty cycle

Feedback loop: observe → predict → optimize → execute → observe again

## 5.1. Thermal observation module

This module combines two information sources.

A. Hardware telemetry

Depending on the device, collect:

- CPU/GPU temperature.
- CPU/GPU power.
- Utilization.
- Clock frequency.
- Memory usage.
- Fan speed, where accessible.

Possible tools:

- NVIDIA-SMI / NVML for NVIDIA desktop GPUs.
- Jetson tegrastats for Jetson platforms.
- Operating-system monitoring tools for CPU telemetry.

B. Infrared thermography

Use your UTi120Mobile to capture thermal sequences.

I would initially extract six features:

| Feature                 | Meaning                                                 |
| ----------------------- | ------------------------------------------------------- |
| Mean ROI temperature    | Average surface temperature of the selected region      |
| Maximum ROI temperature | Hottest observable surface region                       |
| Temperature variance    | Spatial temperature variation                           |
| Hotspot area            | Proportion of ROI above a defined temperature threshold |
| Temperature rise rate   | Rate of surface heating                                 |
| Cooling recovery rate   | Rate of surface cooling after workload reduction        |

You don't need to use all six. Start with them and conduct feature selection during experimentation.

## 5.2. Thermal-state prediction module

This module estimates the future thermal state.

I would start with regression models rather than deep learning.

Candidates:

- Linear Regression.
- Random Forest Regressor.
- XGBoost.
- A simple autoregressive thermal model.

For example, predict the surface temperature of a particular ROI 30 seconds into the future.

You could also predict the probability of a thermal event within the next 60 seconds.

Importantly, use separate prediction targets:

1. Future surface thermal behavior.
2. Internal hardware thermal conditions and throttling risk, where reliable sensor labels are available.

Do not assume surface temperature is interchangeable with internal GPU temperature.

## 5.3. MPC optimization module

This is where the computer science contribution becomes tangible.

MPC is suitable because it considers predicted future conditions instead of responding only to current measurements.

At each control interval, the optimizer:

1. Receives the latest thermal and telemetry observations.
2. Predicts the thermal response under different workload configurations.
3. Evaluates candidate actions over a future prediction horizon.
4. Selects the best action.
5. Applies only the first action.
6. Repeats the process after receiving new measurements.

A conceptual objective function could be:

\\[ \min\_{u\_{0:H-1}} \sum\_{k=0}^{H-1} \left[ \alpha E_k+ \beta T_k+ \gamma R_k+ \delta S_k \right] \\]

Where:

- \\(E_k\\): energy consumption.
- \\(T_k\\): training time or a throughput-related penalty.
- \\(R_k\\): thermal constraint violation or thermal-risk penalty.
- \\(S_k\\): deviation from the desired training progress.
- \\(u_k\\): workload control action.
- \\(H\\): prediction horizon.
- \\(\alpha,\beta,\gamma,\delta\\): weighting coefficients.

You would also impose constraints:

\\[ \text{Accuracy} \geq A\_{\min} \\]

\\[ T\_{\text{internal}} \leq T\_{\text{safe}} \\]

\\[ u\_{\min} \leq u_k \leq u\_{\max} \\]

The accuracy constraint can be checked at defined validation checkpoints rather than continuously.

The thermal limit should come from the hardware manufacturer's documented operating limits, not from an arbitrary temperature chosen for the experiment.

One technical detail: The UTi120Mobile should be a supervisory observation source, not the only input to a fast MPC loop. I would initially use a relatively slow control interval, perhaps 5–15 seconds, and tune it according to measured camera and system latency. Hardware telemetry remains responsible for faster protection.

# 6. Experimental methodology

I would divide the experiment into five stages.

## Stage 1 — Hardware and workload characterization

Use two platforms:

| Platform | Target                                              | Purpose                                                            |
| -------- | --------------------------------------------------- | ------------------------------------------------------------------ |
| Edge     | NVIDIA Jetson Orin Nano or another available Jetson | Constrained computing and cooling                                  |
| Desktop  | NVIDIA RTX desktop GPU                              | Higher-performance computing and different cooling characteristics |

The exact Jetson model should be selected based on availability. Do not assume an Orin Nano has been acquired yet.

Use image classification datasets with manageable training requirements.

Suggested datasets:

- CIFAR-10 — primary experimental dataset.
- Fashion-MNIST — lightweight secondary workload.
- CIFAR-100 — optional more demanding classification task.

I would use one consistent CNN architecture initially, such as ResNet-18, with appropriate adjustments for the edge platform.

Vary:

- Batch size.
- Model workload.
- Input resolution.
- Training duration.
- Device power mode.

You need enough workload variation to observe different thermal responses.

## Stage 2 — Thermal characterization and data collection

Collect synchronized data throughout training.

| Data source         | Sampling strategy                   |
| ------------------- | ----------------------------------- |
| GPU/CPU telemetry   | Approximately 1 second              |
| Power consumption   | Approximately 1 second              |
| Thermal images      | Approximately 1–5 seconds initially |
| Training metrics    | Per epoch or per defined interval   |
| Ambient temperature | Approximately 30–60 seconds         |

The camera is capable of higher frame rates, but you don't need to process 25 frames every second for this research.

Keep the camera fixed in position, and use the same ROIs throughout each experimental run.

Also record:

- Ambient temperature.
- Camera-to-device distance.
- Surface emissivity assumptions.
- Device power mode.
- Fan configuration.
- Workload start/end times.

This stage answers RQ1.

## Stage 3 — Predictive model development

Build two models.

Model A — Telemetry-only

Baseline prediction model

GPU temperature + power + utilization + frequency

Predicted future thermal conditions

Model B — Telemetry + thermography

Proposed enhanced model

Model A inputs + thermal image-derived features

Predicted future thermal conditions

Compare:

- MAE.
- RMSE.
- \\(R^2\\).
- Thermal-event precision, recall and F1 where applicable.

Most importantly, evaluate on separate training runs, not randomly split adjacent frames. Otherwise, temporal correlation can make the prediction results look artificially good.

This stage answers RQ2.

## Stage 4 — MPC-based TATO implementation

Implement three configurations:

| System   | Function                             |
| -------- | ------------------------------------ |
| Baseline | Normal training without TATO         |
| TATO-T   | MPC using hardware telemetry only    |
| TATO-TI  | MPC using telemetry and thermography |

For the first version, use a simplified control space:

- Power limit or frequency adjustment where supported.
- Workload duty-cycle adjustment.

Batch size can be an additional experimental control, but I would initially hold it fixed to make comparisons easier.

This stage answers RQ3.

## Stage 5 — Cross-device evaluation

Run all three configurations on both hardware platforms.

Compare:

| Category             | Metrics                                                                     |
| -------------------- | --------------------------------------------------------------------------- |
| Energy               | Total Wh, Wh per epoch                                                      |
| Training performance | Duration, samples per second                                                |
| Classification       | Accuracy, F1                                                                |
| Thermal              | Maximum internal sensor temperature, surface temperature, throttling events |
| Optimization         | Number of control actions, recovery time                                    |
| Overhead             | Camera processing cost, controller latency                                  |

You should also include an ablation experiment:

- Remove spatial thermal features.
- Remove temporal thermal features.
- Use telemetry alone.
- Use all features.

This will help establish which part of thermography actually contributes value.

This stage answers RQ4.

# 7. Scope and out-of-scope boundaries

I would explicitly constrain the project as follows.

| Included in scope                       | Excluded from scope                                |
| --------------------------------------- | -------------------------------------------------- |
| Image classification training           | Object detection, segmentation, NLP                |
| One edge platform and one desktop GPU   | Large-scale multi-device clusters                  |
| Hardware telemetry collection           | Developing new hardware sensors                    |
| Infrared thermal observation            | Semiconductor-level heat transfer modeling         |
| Thermal feature extraction              | Advanced thermal-fluid simulation                  |
| Thermal-state prediction                | General-purpose thermal prediction for all devices |
| MPC-based optimization                  | Developing new reinforcement learning algorithms   |
| Power, frequency and duty-cycle control | Designing or modifying cooling systems             |
| Comparative hardware evaluation         | Universal hardware compatibility                   |

Important: The desktop GPU and edge device do not need to use identical control mechanisms. The framework should have a common optimization interface, with platform-specific adapters for the actions each device supports.

For example, a desktop GPU may expose NVIDIA power-limit controls, while an edge device may expose different CPU/GPU frequency and power-mode controls.

That is a more achievable form of cross-platform generalizability.

# 8. Literature to establish the research foundation

I would organize your literature review around four themes.

## A. Energy-efficient ML training

1\. Wang et al. (2022)

Dynamic GPU Energy Optimization for Machine Learning Training Workloads.

IEEE Transactions on Parallel and Distributed Systems, 33(11), 2943–2954.

- DOI: [10.1109/TPDS.2021.3137867](https://doi.org/10.1109/TPDS.2021.3137867?utm_source=chatgpt.com)
- Open paper: [arXiv](https://arxiv.org/abs/2201.01684?utm_source=chatgpt.com)

This is an essential baseline paper. GPOEO dynamically optimizes GPU energy consumption and execution time using performance counters, predictive models and search optimization.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI+1



## B. Thermal-aware deep learning

2\. Tan & Cao (2024)

Thermal-Aware Scheduling for Deep Learning on Mobile Devices with NPU.

IEEE Transactions on Mobile Computing, 23(12), 10706–10719.

- DOI: [10.1109/TMC.2024.3379501](https://doi.org/10.1109/TMC.2024.3379501?utm_source=chatgpt.com)
- [Full paper](https://mcn.cse.psu.edu/paper/tan-tianxiang/tan-tmc24.pdf?utm_source=chatgpt.com)

Especially relevant for understanding thermal-aware workload scheduling and why future consequences matter when making scheduling decisions.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pure.psu.edu\&sz=32)

Penn State+1



## C. MPC for thermal management

3\. Future-aware Dynamic Thermal Management in CPU-GPU Embedded Platforms (2022)

IEEE Real-Time Systems Symposium.

\- DOI: [10.1109/RTSS55097.2022.00041](https://doi.org/10.1109/RTSS55097.2022.00041?utm_source=chatgpt.com)

This is particularly important for your proposed controller. It investigates MPC-based scheduling for heterogeneous CPU-GPU embedded platforms, considering future thermal behavior and performance constraints.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



This is a good foundation for understanding how to formulate your MPC problem.

## D. Infrared thermography

4\. UNI-T UTi120Mobile technical documentation

- [Manufacturer specifications](https://meters.uni-trend.com.cn/content/1048.html?utm_source=chatgpt.com)
- [User manual](https://www.lemona.lt/Files/Instrukcijos/Pdf/UTi120Mobile%20User%20Manual.pdf?utm_source=chatgpt.com)

Use these to establish measurement limitations and calibration requirements.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://meters.uni-trend.com.cn\&sz=32)

meters.uni-trend.com.cn+1



I would add a dedicated literature search for infrared thermography applied to PCB thermal characterization, electronics cooling, and surface-temperature monitoring. This will support your feature extraction and measurement protocol.

One literature-review caution: Do not use the earlier-mentioned 2026 EURO paper as a core reference until you independently verify its publication record and full text. The three papers above provide a stronger verified starting foundation.

# 9. Proposed research timeline

For an approximately nine-month project:

| Period     | Activities                                                 | Deliverable                   |
| ---------- | ---------------------------------------------------------- | ----------------------------- |
| Month 1    | Literature review, camera data-access test, hardware setup | Feasibility report            |
| Months 2–3 | Thermal characterization and data collection               | Experimental dataset          |
| Month 4    | Feature extraction and predictive modeling                 | Thermal prediction evaluation |
| Months 5–6 | MPC development and integration                            | TATO prototype                |
| Month 7    | Edge and desktop evaluation                                | Comparative results           |
| Month 8    | Ablation studies and analysis                              | Final experimental results    |
| Month 9    | Paper writing and revision                                 | Research paper                |

I would make the camera data-access test a hard milestone in Month 1. If quantitative image data cannot be retrieved, you need to settle on an alternative before spending months building the pipeline.

# 10. Short explanation of TATO for presenting to others

Here is how I would explain the research to a supervisor, research team, or potential collaborator.

### TATO — Thermography-Assisted Thermal-Aware Adaptive Training Optimization

Deep learning training consumes considerable computational energy and generates heat, which can lead to thermal constraints, reduced hardware performance, and inefficient resource utilization during sustained workloads.

Although existing systems can monitor GPU and CPU temperatures, power consumption, and utilization, these measurements primarily describe the conditions reported by onboard hardware sensors. This research investigates whether infrared thermal imaging can provide complementary spatial and temporal information about heat distribution and accumulation across computing hardware.

TATO proposes an adaptive deep learning training framework that combines conventional hardware telemetry with infrared thermal observations to estimate future thermal conditions. Using Model Predictive Control (MPC), the framework dynamically adjusts training workload intensity to balance energy consumption, execution time, and thermal stability while maintaining classification performance.

The framework will be evaluated through image classification experiments on heterogeneous computing platforms, including an edge computing device and a desktop GPU. The research aims to determine whether thermography-assisted thermal prediction provides measurable benefits over conventional telemetry-based optimization and whether those benefits generalize across different hardware architectures.

For an even shorter verbal explanation:

> TATO is a thermal-aware deep learning training optimizer that combines GPU/CPU monitoring with infrared thermal imaging. Instead of simply reacting when a device gets too hot, it predicts future thermal conditions using Model Predictive Control and adjusts training intensity to improve energy efficiency while maintaining model performance. We investigate whether thermal imaging provides additional information that conventional hardware sensors cannot capture, and evaluate the framework across edge and desktop computing devices.

# 11. My final assessment: three things to prioritize

I think this is now a coherent research proposal, but there are three things I would not compromise on.

Priority 1

Prove that thermography adds value.

This is your most important novelty argument. If the camera does not improve thermal prediction or control decisions, the main justification for its inclusion becomes weak.

Priority 2

Make MPC the actual optimization contribution.

Don't just use MPC as a decorative component. Define the prediction model, optimization objective, constraints, control actions, and prediction horizon clearly.

Priority 3

Keep heterogeneous hardware evaluation manageable.

One edge device and one desktop GPU are sufficient for an initial study. You are investigating whether the framework can adapt across different hardware, not benchmarking every available platform.

One final technical question that I would resolve before locking the methodology: Can your UTi120Mobile stream actual thermal frames to a computer, or have you only used it through the smartphone application?

That determines whether we can build a continuous Python-based thermography pipeline, synchronize it with GPU telemetry, and feed its features into MPC. It is probably the most consequential feasibility issue in the entire proposal.
