# Coursework 2: TRecViT-MAG with UCF-101

This directory contains the finalized PyTorch implementation for the **Motion-Adaptive Gating for Recurrent Video Transformers (TRecViT-MAG)** project, tailored specifically to train and evaluate on the real **UCF-101** video dataset.

## Files
* `TRecViT_MAG_Real_UCF101_Colab.ipynb`: The primary, self-contained Colab notebook for the experiment.

---

## 🚀 Instructions to Run the Experiment

This notebook is fully self-contained. It handles its own dependency management, dataset downloading, extraction, preprocessing, training, and evaluation. 

### Step 1: Environment Setup
1. **Open the Notebook:** You can open `TRecViT_MAG_Real_UCF101_Colab.ipynb` locally using **VS Code** (with the Jupyter extension installed) or upload it to **Google Colab**.
2. **Enable GPU (Highly Recommended):** 
   - *In Colab:* Go to `Runtime > Change runtime type` and select `T4 GPU` (or better).
   - *In VS Code:* Ensure you have CUDA installed and select a Python kernel attached to an environment where `torch.cuda.is_available()` returns `True`.

### Step 2: Execute the Pipeline
Run the cells sequentially from top to bottom.

1. **Dependency Installation:** The first code cell runs `%pip install` to install required dependencies. Notably, it installs `av`, which is the PyAV backend required by PyTorch to decode actual `.avi` video files.
2. **Dataset Download (Automated):** The second code cell automatically downloads the UCF-101 `.rar` files (approx. 6.5 GB) and the train/test split annotations. 
    > ⚠️ **Note:** Depending on your internet connection and the environment, this cell will take a few minutes to download and extract the video files into the local `./data/` folder.
3. **Architecture Definition:** The notebook defines the LRU Blocks, the MAG mechanism, and the TRecViT network.
4. **Data Preparation:** Unlike mock datasets, this notebook uses `torchvision.datasets.UCF101` to ingest real video frames, rearrange them to `(T, C, H, W)`, and normalize them to PyTorch float specifications.
5. **Training:** The model trains across all 101 human action classes. Watch the training loop output to see the loss decrease and the accuracy rise!
6. **Evaluation:** The final cells run the model against the validation set and print out the **Average MAG Activation Gate Value** to prove the gate is analyzing motion dynamically.

## Expected Outcomes
Because you are now training on real temporal data, you will see the loss map decrease meaningfully and the accuracy increase from the baseline ~1.00% (random chance for 101 classes) towards competitive classification scores!
