# VisionTune-ResNet: Fine-Tuning ResNet50 for CIFAR-100 Classification

This project demonstrates the power of transfer learning by fine-tuning a pre-trained ResNet50 model to classify images from the CIFAR-100 dataset. The implementation uses a strategic, multi-stage training approach to maximize accuracy while leveraging the robust features learned from the ImageNet dataset.

The entire process, from data loading and preprocessing to model training and evaluation, is detailed in the accompanying Jupyter Notebook.

## Key Features & Concepts

-   **Transfer Learning:** Utilizes the ResNet50 architecture pre-trained on ImageNet to serve as a powerful feature extractor.
-   **Multi-Stage Fine-Tuning:** Employs a strategic three-stage training process to carefully adapt the model to the new dataset, preventing catastrophic forgetting and improving performance.
-   **Efficient Data Pipeline:** Uses `tf.data.Dataset` to create an optimized and high-performance pipeline for image preprocessing, shuffling, and batching.
-   **Performance Visualization:** Includes Matplotlib plots to visualize the model's accuracy and loss during the key training stages, providing clear insights into its learning progress.
-   **Regularization:** Implements Dropout to prevent overfitting in the newly added classification head.

## Tech Stack

-   **TensorFlow & Keras:** For building, training, and evaluating the deep learning model.
-   **NumPy:** For numerical operations.
-   **Matplotlib:** For plotting the training history.

## Dataset

The model is trained on the **CIFAR-100 dataset**, using the **20 "coarse" labels (superclasses)**. This means the model's task is to classify an image into one of 20 high-level categories (e.g., "aquatic mammals," "vehicles," "flowers").

-   **Training Images:** 50,000
-   **Test Images:** 10,000
-   **Image Size:** Preprocessed from 32x32 to 224x224 to match ResNet50's input requirements.

---

## Fine-Tuning Methodology

The project's core is a carefully designed three-stage fine-tuning strategy:

### Stage 1: Training the Classification Head
-   The convolutional base of the pre-trained ResNet50 model is **frozen**.
-   A new classification head (consisting of `GlobalAveragePooling2D`, `Dropout`, and a `Dense` softmax layer) is added on top.
-   Only the weights of this new head are trained for 5 epochs with a learning rate of `1e-3`. This allows the new layers to learn the patterns of the CIFAR-100 dataset without disrupting the valuable pre-trained weights.

### Stage 2: Fine-Tuning the Top Layers
-   The top 20% of the layers in the ResNet50 base model are **unfrozen**.
-   The entire model is then trained for another 5 epochs with a much lower learning rate of `1e-4`. This allows the high-level features of the pre-trained model to gently adapt to the specifics of the new dataset.

### Stage 3 (Conditional): Full Model Fine-Tuning
-   This stage is only executed if the validation accuracy after Stage 2 is still below a certain threshold (75%).
-   If needed, the entire base model would be unfrozen and trained with a very low learning rate (e.g., `1e-5`). In this project, this stage was not necessary as high accuracy was achieved in Stage 2.

---

## Results

The multi-stage approach proved to be highly effective, showing significant improvement at each step.

-   **Validation Accuracy after Stage 1:** **78.81%**
-   **Final Validation Accuracy after Stage 2:** **85.34%**

The training and validation history plots are available in the notebook, illustrating the model's stable convergence. The final trained model is saved as `resnet50_trained_model.keras`.

## How to Use

### Prerequisites
-   Python 3.8+
-   `pip` and `venv` (recommended)

### Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/VisionTune-ResNet.git
    cd VisionTune-ResNet
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install tensorflow numpy matplotlib
    ```

4.  **Run the Jupyter Notebook:**
    Launch the `VisionTune_ResNet50_CIFAR100.ipynb` notebook and run the cells sequentially. The script will automatically download the CIFAR-100 dataset and start the training process.```