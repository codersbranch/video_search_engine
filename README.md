# 🎥 AI Video Search Engine

An AI-powered video search application built with Python, OpenCLIP, FAISS, and Streamlit.

This application allows users to search through multiple videos using natural language queries. Instead of relying on filenames or tags, the system understands the semantic meaning of video frames and retrieves the most relevant videos along with matching timestamps.

---

## Features

* Search videos using natural language
* Index multiple videos inside a folder
* Extract frames automatically using OpenCV
* Generate semantic embeddings using OpenCLIP
* Fast similarity search using FAISS
* Display matching thumbnails
* Show video duration and similarity score
* Jump directly to the matching timestamp
* Reindex videos from the Streamlit UI
* Support for CPU and CUDA-enabled GPUs

---

## How It Works



---

## Architecture

```text
Videos Folder
      │
      ▼
OpenCV Frame Extraction
      │
      ▼
OpenCLIP Image Embeddings
      │
      ▼
FAISS Vector Index
      │
      ▼
Metadata Storage
      │
      ▼
Streamlit User Interface
      │
      ▼
Text Query
      │
      ▼
OpenCLIP Text Embedding
      │
      ▼
FAISS Similarity Search
      │
      ▼
Matching Videos + Timestamps
```

---

## Project Structure

```text
project/
│
├── app.py
├── helper.py
├── video_frames.index
├── video_metadata.pkl
├── thumbnails/
├── videos/
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone git@github.com:codersbranch/video_search_engine.git
cd video_search_engine
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Requirements

```text
streamlit
opencv-python
faiss-cpu
open-clip-torch
torch
torchvision
torchaudio
numpy
pillow
tqdm
```

---

## Run the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

---

## Building the Index

1. Enter the video folder path.
2. Click **Index Videos**.
3. The application will:

   * Scan all videos
   * Extract frames
   * Generate embeddings
   * Build the FAISS index

After indexing, videos become searchable.

---

## Searching Videos

Enter a query such as:

```text
person giving presentation
dog running
car parked outside
people sitting in a meeting
beach scene
```

The application returns:

* Matching thumbnail
* Video name
* Timestamp
* Video duration
* Similarity score

Click **Play** to jump directly to the matching location inside the video.

---

## Similarity Threshold

The similarity threshold controls how closely a frame must match the search query.

* Lower values return more results
* Higher values return more accurate results

Recommended value:

```text
0.20 - 0.40
```

---

## OpenCLIP Model

Model:

```text
ViT-B-32
```

Pretrained Weights:

```text
laion2b_s34b_b79k
```

---

## GPU Acceleration

The application automatically detects CUDA-enabled GPUs.

Verify CUDA availability:

```python
import torch

print(torch.cuda.is_available())
```

Expected output:

```text
True
```

When CUDA is available, embedding generation is significantly faster.

---



## Future Improvements

* Incremental indexing
* Multiple thumbnail matches per video
* Video caption generation
* Hybrid CLIP + Vision LLM search
* FAISS IVF indexes for large collections
* Metadata filtering
* Distributed indexing

---

## Tech Stack

* Python
* Streamlit
* OpenCV
* OpenCLIP
* FAISS
* PyTorch
* NumPy

---

## License

This project is provided for educational and research purposes.
