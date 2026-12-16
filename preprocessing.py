
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Dataset settings
DATA_DIR = Path("data")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# 2. Class names
CLASS_NAMES = ["lung_aca", "lung_n", "lung_scc"]

# 3. Collect image paths and labels
image_paths = []
labels = []

for label, class_name in enumerate(CLASS_NAMES):
    class_folder = DATA_DIR / class_name

    if not class_folder.exists():
        raise FileNotFoundError(
            f"Missing dataset folder: {class_folder}"
        )

    for image_path in class_folder.glob("*"):
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            image_paths.append(str(image_path))
            labels.append(label)

print("Total images:", len(image_paths))

# 4. Split into training, validation and testing
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Testing images:", len(test_paths))

# 5. Read and resize images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    # Keep pixel values in the 0-255 range.
    # Each model will use its own preprocessing.
    image = tf.cast(image, tf.float32)

    return image, label

# 6. Create TensorFlow datasets
def create_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset

train_ds = create_dataset(
    train_paths, train_labels, training=True
)

val_ds = create_dataset(
    val_paths, val_labels
)

test_ds = create_dataset(
    test_paths, test_labels
)

# 7. Display final details
print("\nImage preprocessing completed!")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Classes:", CLASS_NAMES)

print("\nTraining, validation and testing datasets are ready!")
