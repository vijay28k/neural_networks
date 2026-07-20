"""
Simple Neural Network from Scratch
Learn how neural networks work by building one with NumPy
"""

import numpy as np

# Set seed for reproducibility
np.random.seed(42)


class NeuralNetwork:
    def __init__(self, layer_sizes):
        """
        Create a neural network

        Args:
            layer_sizes: list of neuron counts per layer
            Example: [2, 4, 1] = 2 inputs, 4 hidden neurons, 1 output
        """
        self.weights = []
        self.biases = []

        # Initialize random weights and biases for each layer
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.01
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)

    def relu_derivative(self, x):
        """Derivative of ReLU for backpropagation"""
        return (x > 0).astype(float)

    def sigmoid(self, x):
        """Sigmoid activation function (squashes to 0-1)"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        """Derivative of sigmoid"""
        return x * (1 - x)

    def forward(self, X):
        """
        Forward pass: move data through the network

        Args:
            X: input data (samples x features)

        Returns:
            Network output predictions
        """
        self.activations = [X]  # Store for backprop
        self.z_values = []      # Store for backprop

        # Pass through hidden layers with ReLU activation
        for i in range(len(self.weights) - 1):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            a = self.relu(z)
            self.z_values.append(z)
            self.activations.append(a)

        # Final output layer with sigmoid activation
        z = np.dot(self.activations[-1], self.weights[-1]) + self.biases[-1]
        a = self.sigmoid(z)
        self.z_values.append(z)
        self.activations.append(a)

        return a

    def backward(self, X, y, learning_rate):
        """
        Backpropagation: calculate gradients and update weights

        Args:
            X: input data
            y: target output (ground truth)
            learning_rate: how much to adjust weights
        """
        m = X.shape[0]  # number of samples

        # Calculate error at output layer
        delta = (self.activations[-1] - y) * self.sigmoid_derivative(self.activations[-1])

        # Backprop through each layer from last to first
        for i in range(len(self.weights) - 1, -1, -1):
            # Calculate weight and bias gradients
            dW = np.dot(self.activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m

            # Calculate delta for previous layer
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i-1])

            # Update weights and biases (gradient descent)
            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * db

    def train(self, X, y, epochs=1000, learning_rate=0.1):
        """
        Train the neural network

        Args:
            X: training input data
            y: training target output
            epochs: number of training iterations
            learning_rate: step size for weight updates
        """
        print(f"Training neural network for {epochs} epochs...")
        print(f"Network structure: {[X.shape[1]]} → hidden → {y.shape[1]}\n")

        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)

            # Backward pass (update weights)
            self.backward(X, y, learning_rate)

            # Print progress
            if epoch % 100 == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch:4d}, Loss: {loss:.6f}")

        print("\nTraining complete!\n")

    def predict(self, X):
        """
        Make predictions on new data

        Args:
            X: input data to predict on

        Returns:
            Binary predictions (0 or 1)
        """
        output = self.forward(X)
        return (output > 0.5).astype(int)


def demo_xor():
    """
    Demonstrate the network on the XOR problem
    This is a classic non-linear problem that requires hidden layers
    """
    print("=" * 60)
    print("DEMO: XOR Problem")
    print("=" * 60)
    print("Learning XOR function: output is 1 if inputs are different\n")

    # Training data for XOR
    X_train = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    y_train = np.array([
        [0],  # 0 XOR 0 = 0
        [1],  # 0 XOR 1 = 1
        [1],  # 1 XOR 0 = 1
        [0]   # 1 XOR 1 = 0
    ])

    # Create and train network
    network = NeuralNetwork([2, 4, 1])  # 2 inputs, 4 hidden, 1 output
    network.train(X_train, y_train, epochs=2000, learning_rate=0.5)

    # Show predictions
    print("Predictions on training data:")
    print("-" * 40)
    for i, x in enumerate(X_train):
        pred = network.predict(x.reshape(1, -1))
        actual = y_train[i][0]
        match = "✓" if pred[0][0] == actual else "✗"
        print(f"Input {x} → Predicted: {pred[0][0]}, Actual: {actual}  {match}")


def demo_binary_classification():
    """
    Classify 2D points into two groups
    """
    print("\n" + "=" * 60)
    print("DEMO: Binary Classification")
    print("=" * 60)
    print("Classifying 2D points: Red vs Blue\n")

    # Create synthetic data: two circles
    np.random.seed(42)

    # Class 0: points near (0, 0)
    class_0 = np.random.randn(20, 2) * 0.5

    # Class 1: points far from origin
    class_1 = np.random.randn(20, 2) * 0.5 + 2

    X_train = np.vstack([class_0, class_1])
    y_train = np.vstack([
        np.zeros((20, 1)),
        np.ones((20, 1))
    ])

    # Create and train network
    network = NeuralNetwork([2, 8, 1])  # 2 inputs, 8 hidden, 1 output
    network.train(X_train, y_train, epochs=1000, learning_rate=0.1)

    # Show predictions on training data
    predictions = network.predict(X_train)
    accuracy = np.mean(predictions == y_train)
    print(f"Training accuracy: {accuracy * 100:.1f}%")

    print("\nFirst 5 predictions:")
    for i in range(5):
        pred = predictions[i][0]
        actual = y_train[i][0]
        match = "✓" if pred == actual else "✗"
        print(f"Point {i}: Predicted {pred}, Actual {actual}  {match}")


if __name__ == "__main__":
    # Run demos
    demo_xor()
    demo_binary_classification()

    print("\n" + "=" * 60)
    print("Next: Try modifying the network structure or data!")
    print("=" * 60)
