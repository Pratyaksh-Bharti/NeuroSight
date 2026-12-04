# NeuroSight - Brain MRI Classification
Team Leader: Pratyaksh Bharti | CSE-AIML | LNCTE

Classifies brain MRI images as Glioma, Meningioma, Pituitary Tumor or No Tumor using a
pretrained ResNet18, with a Streamlit website and Grad-CAM explanations.
**For research and education only, not for diagnosis.**

## Files
| File | Purpose |
|---|---|
| preprocessing.py | finds the dataset, cleans it, crops, augments, builds loaders |
| model.py | ResNet18, model loading, Grad-CAM |
| train.ipynb | CUDA check, data exploration, training, evaluation |
| app.py | Streamlit website |
| check_gpu.py | tests CUDA |

## Setup (Windows)
Use 64-bit Python 3.12. Extract the zip, open the NeuroSight folder, type `cmd` in the address bar, then:

    py -3.12 -m venv venv
    venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
    python check_gpu.py
    python preprocessing.py
    jupyter notebook train.ipynb

In Jupyter choose **Run > Run All Cells**. The first run needs internet to download ResNet18 weights.
After training:

    streamlit run app.py

## Dataset location
The code searches your Downloads folder automatically for this layout:

    Downloads\archive\Training\{glioma, meningioma, notumor, pituitary}
    Downloads\archive\Testing\{glioma, meningioma, notumor, pituitary}

If it is not found, set `DATA_DIR` near the top of preprocessing.py. If the dataset is still a .zip, extract it first.

## Troubleshooting
| Problem | Fix |
|---|---|
| CUDA not available | Run `nvidia-smi`. If it fails, you have no NVIDIA GPU or no driver. If it works, reinstall PyTorch with the command above. |
| No NVIDIA GPU | In train.ipynb set `REQUIRE_GPU = False` (slow), or upload the project and data to Google Colab / Kaggle with a GPU. |
| CUDA out of memory | `BATCH_SIZE = 16` or `8` |
| Data loader error / hangs | `NUM_WORKERS = 0` |
| Weight download fails | Check internet, then rerun the cell |
