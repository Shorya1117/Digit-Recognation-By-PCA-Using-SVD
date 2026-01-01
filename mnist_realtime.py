"""
================================================================================
MNIST DIGIT RECOGNITION - COMPLETE PROJECT WITH WINDOWS CAMERA FIX, SUBSET CLASSIFICATION & PREDICTION CACHING
PCA (using SVD) for Dimensionality Reduction + Classification + Real-Time Camera
Includes robust camera scanning to detect DroidCam / USB / laptop webcams on Windows
================================================================================
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import time
import os


# ============================================================================
# PART 0: UNIVERSAL CAMERA INITIALIZATION (Fix for DroidCam)
# ============================================================================

def try_open_camera(index, backend=None):
    try:
        if backend is None:
            cap = cv2.VideoCapture(index)
        else:
            cap = cv2.VideoCapture(index, backend)

        if not cap or not cap.isOpened():
            return None

        # Try a quick read
        ret, _ = cap.read()
        if not ret:
            cap.release()
            return None

        return cap
    except Exception:
        return None


def get_camera():
    print("\n" + "=" * 80)
    print("INITIALIZING CAMERA (Scanning all sources)")
    print("=" * 80)

    # Backends to test. Order matters: prefer DirectShow then MSMF then any.
    backends = [
        getattr(cv2, 'CAP_DSHOW', None),
        getattr(cv2, 'CAP_MSMF', None),
        None  # default backend
    ]

    # Try camera indexes 0–9
    for index in range(0, 10):
        print(f"\nChecking camera index {index}...")

        for backend in backends:
            backend_name = 'DEFAULT' if backend is None else (
                'DSHOW' if backend == getattr(cv2, 'CAP_DSHOW', None) else (
                    'MSMF' if backend == getattr(cv2, 'CAP_MSMF', None) else str(backend)
                )
            )

            print(f"  Trying backend {backend_name}...")

            cap = try_open_camera(index, backend)

            if cap is not None:
                print(f"✓ Camera found! Index={index}, Backend={backend_name}")

                # set recommended properties (best-effort)
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                except Exception:
                    pass

                return cap

    print("\n✗ ERROR: No camera found on any index or backend.")
    print("If using DroidCam, ensure:")
    print("  • DroidCam app is running on the phone and client is open on PC")
    print("  • Windows DroidCam driver is installed / device visible in Device Manager")
    print("  • Try switching DroidCam video format (MJPEG / YUY2 / H264) in DroidCam client")
    return None


# ============================================================================
# PART 1: DATA LOADING AND PREPROCESSING
# ============================================================================

def load_mnist_data():
    print("\n" + "=" * 80)
    print("PART 1: LOADING MNIST DATASET")
    print("=" * 80)

    try:
        mnist_data = np.load("mnist.npz")
        print("✓ Dataset file found!")
    except FileNotFoundError:
        print("✗ ERROR: mnist.npz not found!")
        print("  Download from: https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz")
        raise SystemExit(1)

    x_train = mnist_data['x_train']
    y_train = mnist_data['y_train']
    x_test = mnist_data['x_test']
    y_test = mnist_data['y_test']

    print(f"\nDataset Structure:")
    print(f"  x_train: {x_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  x_test:  {x_test.shape}")
    print(f"  y_test:  {y_test.shape}")

    return x_train, y_train, x_test, y_test


def preprocess_data(x_train, x_test):
    print("\n" + "-" * 80)
    print("PREPROCESSING DATA")
    print("-" * 80)

    x_train_flat = x_train.reshape(x_train.shape[0], -1).astype(np.float32) / 255.0
    x_test_flat = x_test.reshape(x_test.shape[0], -1).astype(np.float32) / 255.0

    print(f"✓ Images flattened to 784 dimensions")
    print(f"✓ Normalized to [0, 1]")

    return x_train_flat, x_test_flat


# ============================================================================
# PART 2: PCA USING SVD
# ============================================================================

def perform_svd(X_centered, variance_threshold=0.95):
    print("\n" + "=" * 80)
    print("PART 2: PCA USING SINGULAR VALUE DECOMPOSITION (SVD)")
    print("=" * 80)

    print("\nPerforming SVD: X = U * Sigma * V^T")
    print("(This may take a minute, depending on your machine and dataset size...)")

    U, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)

    print(f" SVD completed!")

    n_samples = X_centered.shape[0]
    variance = (singular_values**2) / (n_samples - 1)
    cumulative_variance = np.cumsum(variance) / np.sum(variance)

    n_components = np.searchsorted(cumulative_variance, variance_threshold) + 1
    # print(f"K:",)
    print(f"\nVariance Analysis:")
    print(f"  Components needed: {n_components} (for {variance_threshold*100:.0f}% variance)")
    print(f"  Actual variance: {cumulative_variance[n_components-1]*100:.2f}%")
    print(f"  Reduction: 784 → {n_components}")

    return U, singular_values, Vt, n_components, cumulative_variance


def project_data_svd(X_centered, Vt, n_components):
    W_pca = Vt[:n_components].T
    X_projected = X_centered @ W_pca
    return X_projected, W_pca


# ============================================================================
# PART 3: CLASSIFICATION
# ============================================================================

def classify_nearest_neighbor(test_sample, train_data, train_labels, k=1):
    # Euclidean distances
    distances = np.linalg.norm(train_data - test_sample, axis=1)
    k_nearest_indices = np.argsort(distances)[:k]
    k_nearest_labels = train_labels[k_nearest_indices]
    predicted_label = np.bincount(k_nearest_labels).argmax()
    min_distance = distances[k_nearest_indices[0]]
    confidence = 1.0 / (1.0 + float(min_distance))
    return int(predicted_label), float(confidence)


def classify_batch(test_data, train_data, train_labels, verbose=True):
    n_test = test_data.shape[0]
    predictions = np.empty(n_test, dtype=train_labels.dtype)
    for i in range(n_test):
        if verbose and (i + 1) % 1000 == 0:
            print(f"  Classified {i+1}/{n_test}...")
        pred, _ = classify_nearest_neighbor(test_data[i], train_data, train_labels, k=1)
        predictions[i] = pred
    return predictions


# ============================================================================
# PART 4: EVALUATION
# ============================================================================

def compute_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def print_evaluation_report(y_test, y_test_pred):
    print("\n" + "=" * 80)
    print("PART 4: EVALUATION RESULTS")
    print("=" * 80)
    test_acc = compute_accuracy(y_test, y_test_pred)
    print(f"\nOverall Test Accuracy: {test_acc*100:.2f}%")
    print(f"\nPer-Digit Accuracy:")
    for digit in range(10):
        mask = y_test == digit
        if np.sum(mask) > 0:
            acc = np.mean(y_test_pred[mask] == y_test[mask]) * 100
            print(f"  Digit {digit}: {acc:6.2f}%")
    return test_acc


def plot_variance_explained(cumulative_variance):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, min(300, len(cumulative_variance)) + 1),
             cumulative_variance[:min(300, len(cumulative_variance))],
             linewidth=2)
    plt.axhline(y=0.95, linestyle='--', label='95% Threshold')
    plt.xlabel('Number of Components', fontsize=12)
    plt.ylabel('Cumulative Variance Explained', fontsize=12)
    plt.title('PCA: Variance Explained', fontweight='bold', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================================
# PART 5: REAL-TIME RECOGNITION WITH CAMERA FIX
# ============================================================================

def run_realtime_recognition(mean_train, W_pca, x_train_pca, y_train):
    print("\n" + "=" * 80)
    print("PART 5: REAL-TIME DIGIT RECOGNITION FROM WEBCAM")
    print("=" * 80)
    cap = get_camera()
    if cap is None:
        print("\n⚠ Camera not available. Skipping real-time recognition.")
        print("Use test_with_saved_image() instead.")
        return

    print("\nInstructions:\n  • Draw digit (0-9) on WHITE paper\n  • Hold it in GREEN rectangle\n  • Model predicts in real-time\n  • Press 'q' to quit\n  • Press 's' to save screenshot\n" + "=" * 80 + "\n")

    frame_count = 0
    saved_count = 0
    roi_size = 400

    # small cache to avoid repeated classification of identical arrays
    cache = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to read frame, skipping...")
            time.sleep(0.1)
            continue

        frame_count += 1
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        roi_x = (w - roi_size) // 2
        roi_y = (h - roi_size) // 2
        cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_size, roi_y + roi_size), (0, 255, 0), 3)
        cv2.putText(frame, "Draw digit here", (roi_x + 10, roi_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        roi = frame[roi_y:roi_y + roi_size, roi_x:roi_x + roi_size]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        _, roi_binary = cv2.threshold(roi_blur, 127, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(roi_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            largest = max(contours, key=cv2.contourArea)
            x, y, w_digit, h_digit = cv2.boundingRect(largest)
            if w_digit > 15 and h_digit > 15:
                digit_region = roi_binary[y:y + h_digit, x:x + w_digit]
                digit_28 = cv2.resize(digit_region, (28, 28))
                digit_norm = digit_28.astype(np.float32) / 255.0
                digit_flat = digit_norm.flatten()
                key = (digit_flat.tobytes())

                if key in cache:
                    predicted, confidence = cache[key]
                else:
                    digit_centered = digit_flat - mean_train
                    digit_pca = digit_centered @ W_pca
                    predicted, confidence = classify_nearest_neighbor(digit_pca, x_train_pca, y_train)
                    cache[key] = (predicted, confidence)

                cv2.putText(frame, f"Prediction: {predicted}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3)
                cv2.putText(frame, f"Confidence: {confidence:.2f}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
                digit_display = cv2.resize(digit_28, (100, 100))
                digit_display_3ch = cv2.cvtColor(digit_display, cv2.COLOR_GRAY2BGR)
                frame[10:110, w-110:w-10] = digit_display_3ch
                cv2.putText(frame, "Processed", (w-110, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Real-Time MNIST Recognition (Press q to quit)', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n✓ Quitting...")
            break
        elif key == ord('s'):
            filename = f"digit_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            saved_count += 1
            print(f"✓ Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nRecognition ended!\n  Frames processed: {frame_count}\n  Screenshots saved: {saved_count}\n")


# ============================================================================
# PART 6: CACHE PREDICTIONS TO SAVE TIME ON RECLASSIFICATION
# ============================================================================

def save_test_predictions(y_test_pred):
    np.save('y_test_pred.npy', y_test_pred)
    print("✓ Test set predictions saved to 'y_test_pred.npy'")


def load_test_predictions():
    try:
        y_test_pred = np.load('y_test_pred.npy')
        print("✓ Loaded saved test predictions from 'y_test_pred.npy'")
        return y_test_pred
    except Exception:
        print("✗ No saved test predictions found.")
        return None


def test_with_saved_image(mean_train, W_pca, x_train_pca, y_train, image_path='3.jpeg'):
    import matplotlib.pyplot as plt

    print("\n" + "=" * 80)
    print("PART 5: DIGIT RECOGNITION FROM IMAGE FILE")
    print("=" * 80)

    image = cv2.imread(image_path)  # load in color
    if image is None:
        print(f"✗ Error: Could not open file '{image_path}'")
        return

    # Convert to grayscale
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize to 28x28 and binarize (adaptive helps with varied lighting)
    digit_resized = cv2.resize(img_gray, (28, 28))
    digit_bw = cv2.adaptiveThreshold(digit_resized, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)

    digit_norm = digit_bw.astype(np.float32) / 255.0
    digit_flat = digit_norm.flatten()
    digit_centered = digit_flat - mean_train
    digit_pca = digit_centered @ W_pca

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(image[..., ::-1])   # Show original (RGB)
    plt.title("Original (RGB)")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(digit_resized, cmap='gray')
    plt.title("Resized Grayscale")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(digit_bw, cmap='gray')
    plt.title("Binarized+Inverted (Input to Model)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    pred, conf = classify_nearest_neighbor(digit_pca, x_train_pca, y_train)
    print(f"Predicted Digit: {pred}")
    print(f"Confidence: {conf:.2f}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + "MNIST DIGIT RECOGNITION - COMPLETE PROJECT".center(78) + "║")
    print("║" + "With Windows Camera Fix & Prediction Caching".center(78) + "║")
    print("╚" + "=" * 78 + "╝\n")

    # Load and preprocess
    x_train, y_train, x_test, y_test = load_mnist_data()
    x_train_norm, x_test_norm = preprocess_data(x_train, x_test)

    # Center data
    mean_train = np.mean(x_train_norm, axis=0)
    x_train_centered = x_train_norm - mean_train
    x_test_centered = x_test_norm - mean_train

    # SVD PCA
    U, singular_values, Vt, n_components, cumulative_variance = perform_svd(x_train_centered, variance_threshold=0.95)
    x_train_pca, W_pca = project_data_svd(x_train_centered, Vt, n_components)
    x_test_pca = x_test_centered @ W_pca

    # Load or classify test set
    y_test_pred = load_test_predictions()
    if y_test_pred is None:
        print("\nClassifying test set (this may take some time)...")
        y_test_pred = classify_batch(x_test_pca, x_train_pca, y_train, verbose=True)
        save_test_predictions(y_test_pred)

    # Evaluate
    test_acc = print_evaluation_report(y_test, y_test_pred)

    # Visualize variance
    plot_variance_explained(cumulative_variance)

    # Choose recognition mode
    print("\n" + "=" * 80)
    print("CHOOSE RECOGNITION MODE")
    print("=" * 80)
    print("1. Real-time camera (Recommended for Windows)")
    print("2. Test with image file")
    print("3. Skip")

    choice = input("\nEnter choice (1-3): ").strip()

    if choice == "1":
        run_realtime_recognition(mean_train, W_pca, x_train_pca, y_train)
    elif choice == "2":
        test_with_saved_image(mean_train, W_pca, x_train_pca, y_train)
    else:
        print("Skipped")

    print("\n" + "╔" + "=" * 78 + "╗")
    print("║" + f"Test Accuracy: {test_acc*100:.2f}%".center(78) + "║")
    print("╚" + "=" * 78 + "╝\n")


if __name__ == "__main__":
    main()
