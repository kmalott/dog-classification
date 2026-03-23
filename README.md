# Dog Breed Classification (Production ML / MLOps Project)

### Overview
This project implements an end-to-end machine learning system for classifying dog breeds from images, with a strong focus on production readiness and MLOps best practices.

Rather than optimizing for maximum model accuracy across hundreds of classes, this project emphasizes:
- Reproducible pipelines
- Model and data versioning
- Efficient inference and deployment
- Maintainable system design

The classification task is scoped to 9 common dog breeds to enable rapid experimentation and iteration while still demonstrating real-world ML system design.

### Key Features
- End-to-end ML pipelines (data → preprocessing, training → evaluation)
- Data & model versioning using DVC
- Experiment tracking with TensorBoard
- Optimized inference using ONNX Runtime
- Image scraping and dataset expansion pipeline
- Interactive web app using Gradio

### Tech Stack
- Programming language: Python
- Model design & training: PyTorch
- Model Inference, Deployment: ONNX/ONNXRuntime
- Experiment Tracking: TensorBoard
- Data & Model Versioning, pipelines: dvc
- Image scarping: SerpApi
- Frontend/UI: Gradio

### Model 
The system uses transfer learning with efficient CNN architectures:
- ConvNeXt-Tiny
- EfficientNetV2-Small

Both models are pretrained on ImageNet-1K and fine-tuned for the 9-class classification task.

Results:
 - 95% accuracy on evaluation set
 - Minimal fine-tuning required
 - Models chosen for strong accuracy vs. latency trade-off

### Inference Optimizations
Inference performance was a key focus to simulate production deployment constraints (CPU-only environment).

Hardware: AMD Ryzen 7 5825U (CPU)

| Method | Runtime (avg. of 1000 runs) |
|---|---|
| Pytorch | 35.2ms |
| TorchScript | 29ms |
| ONNX Runtime | 14.8ms |
| PyTorch Quantization -> ONNX Runtime | 16.9ms |
| ONNX Runtime (Session Optimizations)  | 14.6ms |

Key Takeaways:
- ONNX Runtime provides ~2.4× speedup vs PyTorch
- Quantization did not improve latency for this architecture (this is discussed more below)
- Graph-level optimizations offer marginal gains beyond ONNX baseline

Methodology details:
   - PyTorch: this is simply defining a model with PyTorch and running it on data. This is not optimized and is also not appropriate for running deployed models.
   - TorchScript: specifically I used script() and optimize_for_inference() from torch.jit to compile the model to TorchScript and apply some optimizations. This does reduce runtime (although not a lot), but is still not appropriate for running deployed models.
   - ONNX Runtime: this refers to exporting the model to .onnx format and running it using onnx runtime. This process by default applies many optimizations to the model and ONNX model format is appropriate for deployed models!
   - PyTorch Quantization -> ONNX Runtime: this is the same as above but I quantized the model using PyTorch before exporting it to the ONNX format. This process does not always lead to runtime improvements and it is often better to use onnx runtime to quantize the model.
   - ONNX Runtime (Session Optimizations): this refers to allowing ONNXRuntime to use all graph level optimizations leading to a slight decrease in runtime. 

### Data
 - Base dataset: Stanford Dogs Dataset (~20k images, 120 breeds)
 - Subset of 9 selected breeds:
Beagle, Border Collie, Boxer, Chihuahua, Cocker Spaniel, Golden Retriever, Pug, Rottweiler, Standard Poodle
 - This repository also contains code to scrape and preprocess google image data so that the original dataset can be expanded. 

## Future Work
This repository is still a work in progress and features I plan to add in the future include:
   - Production model logging and monitoring (data drifts, accuracy drop-off)
   - Upgrade the preprocessing pipeline to use dvc
   - Unit and Integration Testing
   - Dockerized envdeployment
   - CI/CD with GitHub actions 

## Limitations
This repository contains many aspects of a production ML system, but some common features are still missing.
While the section above list features that I plan to add, this section lists features that are common but I do not plan to add:
   - Exploratory data analysis: ideally an extensive EDA should be preformed on data before model training. I have chosen to skip over this simply to spend more time on other parts of the project. 
   - Distributed data pipeline: when working with very large amounts of data it is often necessary to process data using a distributed approach (e.g. using PySpark). However, for the size of data used in this project this is not necessary and data processing can be completed in a reasonable time on a single device. 

