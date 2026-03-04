"""
Matrix Factorization using TensorFlow.

This module implements collaborative filtering using matrix factorization
with TensorFlow. It supports both Funk MF and Regularized MF.

Output:
    - BestMFModel.npy: The predicted rating matrix from the best model
"""

import time
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn import metrics
from sklearn.model_selection import train_test_split

# Disable eager execution for TF 1.x style code
tf.compat.v1.disable_eager_execution()


def load_and_prepare_data(
    rating_matrix_path: str = "rating_matrix1000000.npy",
    test_size: float = 0.2,
    random_state: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load rating matrix and prepare train/test split.

    Args:
        rating_matrix_path: Path to the rating matrix numpy file.
        test_size: Fraction of data to use for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) arrays.
    """
    rating_matrix = np.load(rating_matrix_path)

    # Extract non-zero ratings as (user, item, rating) tuples
    X_data = []
    y_data = []

    for user_idx in range(len(rating_matrix)):
        for item_idx in range(len(rating_matrix[0])):
            if rating_matrix[user_idx][item_idx] > 0:
                X_data.append([user_idx, item_idx])
                y_data.append(rating_matrix[user_idx][item_idx])

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=test_size, random_state=random_state
    )

    X_train = np.array(X_train)
    X_test = np.array(X_test)
    y_train = np.array(y_train, dtype="float32").reshape((-1, 1))
    y_test = np.array(y_test, dtype="float32").reshape((-1, 1))

    return X_train, X_test, y_train, y_test


def build_training_matrix(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_users: int,
    num_items: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build training rating matrix and mask.

    Args:
        X_train: Training indices (user, item pairs).
        y_train: Training ratings.
        num_users: Total number of users.
        num_items: Total number of items.

    Returns:
        Tuple of (rating_matrix, mask) arrays.
    """
    R_train = np.hstack((X_train, y_train))

    rating_matrix = np.zeros((num_users, num_items), dtype=np.float32)
    for row in R_train:
        user_idx, item_idx, rating = int(row[0]), int(row[1]), row[2]
        rating_matrix[user_idx][item_idx] = rating

    mask = (rating_matrix > 0).astype(np.int32)
    return rating_matrix, mask


def create_mf_model(
    num_users: int,
    num_items: int,
    num_factors: int = 10,
    stddev: float = 0.35,
) -> Tuple[tf.Variable, tf.Variable]:
    """
    Create matrix factorization model variables.

    Args:
        num_users: Number of users (M).
        num_items: Number of items (N).
        num_factors: Number of latent factors (K).
        stddev: Standard deviation for weight initialization.

    Returns:
        Tuple of (P, Q) TensorFlow variables.
        P: User latent factors (M x K)
        Q: Item latent factors (K x N)
    """
    P = tf.Variable(
        tf.random.normal([num_users, num_factors], stddev=stddev),
        dtype=tf.float32,
        name="user_factors",
    )
    Q = tf.Variable(
        tf.random.normal([num_factors, num_items], stddev=stddev),
        dtype=tf.float32,
        name="item_factors",
    )
    return P, Q


def regularized_mf_loss(
    P: tf.Variable,
    Q: tf.Variable,
    rating_matrix: np.ndarray,
    mask: np.ndarray,
) -> tf.Tensor:
    """
    Compute regularized matrix factorization loss.

    Loss = 0.5 * ||mask * (P @ Q - R)||^2 + 0.5 * (||P||^2 + ||Q||^2)

    Args:
        P: User latent factors.
        Q: Item latent factors.
        rating_matrix: Ground truth rating matrix.
        mask: Binary mask for observed ratings.

    Returns:
        Scalar loss tensor.
    """
    prediction = tf.matmul(P, Q)
    reconstruction_loss = tf.reduce_sum(
        tf.square(tf.multiply(prediction - rating_matrix, mask))
    )
    regularization = tf.reduce_sum(tf.square(P)) + tf.reduce_sum(tf.square(Q))
    return 0.5 * reconstruction_loss + 0.5 * regularization


def funk_mf_loss(
    P: tf.Variable,
    Q: tf.Variable,
    rating_matrix: np.ndarray,
    mask: np.ndarray,
) -> tf.Tensor:
    """
    Compute Funk MF loss (without regularization).

    Loss = 0.5 * ||mask * (P @ Q - R)||^2

    Args:
        P: User latent factors.
        Q: Item latent factors.
        rating_matrix: Ground truth rating matrix.
        mask: Binary mask for observed ratings.

    Returns:
        Scalar loss tensor.
    """
    prediction = tf.matmul(P, Q)
    return 0.5 * tf.reduce_sum(tf.square(tf.multiply(prediction - rating_matrix, mask)))


def train_mf_model(
    rating_matrix_path: str = "rating_matrix1000000.npy",
    num_factors: int = 10,
    num_epochs: int = 200,
    learning_rate: float = 0.05,
    output_path: str = "BestMFModel.npy",
) -> np.ndarray:
    """
    Train matrix factorization model.

    Args:
        rating_matrix_path: Path to input rating matrix.
        num_factors: Number of latent factors.
        num_epochs: Number of training epochs.
        learning_rate: Adam optimizer learning rate.
        output_path: Path to save the best model.

    Returns:
        The best predicted rating matrix.
    """
    print("Loading and preparing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data(rating_matrix_path)

    # Get dimensions
    rating_matrix = np.load(rating_matrix_path)
    num_users, num_items = rating_matrix.shape

    print(f"Users: {num_users}, Items: {num_items}")
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Build training matrix
    train_matrix, mask = build_training_matrix(X_train, y_train, num_users, num_items)

    # Create model
    P, Q = create_mf_model(num_users, num_items, num_factors)

    # Define loss function
    def loss_fn():
        return regularized_mf_loss(P, Q, train_matrix, mask)

    # Setup optimizer
    optimizer = tf.optimizers.Adam(learning_rate)
    train_op = optimizer.minimize(loss_fn, var_list=[P, Q])

    # Prepare test data
    R_test = np.hstack((X_test, y_test))

    # Initialize session
    init = tf.compat.v1.global_variables_initializer()
    sess = tf.compat.v1.Session()
    sess.run(init)

    # Training loop
    best_model = None
    best_rmse = float("inf")
    training_losses = []

    print("Starting training...")
    start_time = time.time()

    for epoch in range(num_epochs):
        sess.run(train_op)
        current_loss = sess.run(regularized_mf_loss(P, Q, train_matrix, mask))
        training_losses.append(current_loss)

        # Get current predictions
        P_val, Q_val = sess.run(P), sess.run(Q)
        R_pred = np.dot(P_val, Q_val)

        # Evaluate on test set
        y_pred = np.array(
            [R_pred[int(row[0])][int(row[1])] for row in R_test],
            dtype="float32",
        )
        rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))

        if rmse < best_rmse:
            best_model = R_pred.copy()
            best_rmse = rmse

        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {current_loss:.4f}, RMSE: {rmse:.4f}")

    elapsed_time = time.time() - start_time
    print(f"\nTraining completed in {elapsed_time:.2f} seconds")
    print(f"Best RMSE: {best_rmse:.4f}")

    # Save best model
    np.save(output_path, np.array(best_model))
    print(f"Model saved to {output_path}")

    sess.close()
    return best_model


if __name__ == "__main__":
    train_mf_model()
