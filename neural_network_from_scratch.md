# Building a Neural Network from Scratch

## Overview
By the end of this guide, you'll build a simple neural network that learns to recognize patterns. We'll use only NumPy (a math library), no deep learning frameworks.

---

## Part 1: What is a Neural Network? (Intuition)

A neural network is inspired by how your brain works:
- **Neurons** receive information, process it, and pass it along
- **Connections** between neurons have different strengths (weights)
- Learning = adjusting these weights to get better results

**Simple analogy**: Imagine teaching a child to recognize if an email is spam:
- Input: Email features (words, sender, length)
- Process: Neurons learn which features matter (spam emails often have "FREE!!!1")
- Output: Predict "spam" or "not spam"

---

## Part 2: The Building Blocks

### 1. Neurons and Layers

A **neuron** does two things:
1. **Weighted sum**: Multiply each input by a weight, add them up
2. **Activation**: Pass through an activation function to squash the result into a useful range

```
neuron_output = activation(w1*x1 + w2*x2 + w3*x3 + bias)
```

### 2. Activation Function

An **activation function** adds non-linearity (curves) to the network. Without it, neural networks would just do linear math and be useless.

**ReLU** (Rectified Linear Unit) - Most popular:
```
if x > 0: output = x
if x <= 0: output = 0
```

**Sigmoid** - Squashes output to 0-1 range:
```
output = 1 / (1 + e^(-x))
```

### 3. Forward Pass

Moving data through the network from input to output:
1. Layer 1 multiplies inputs by weights → applies activation
2. Layer 2 multiplies Layer 1 outputs by new weights → applies activation
3. Output layer produces final prediction

### 4. Loss Function

Measures how wrong the network is:
```
Error = (predicted - actual)²
```
Lower loss = better predictions.

### 5. Backpropagation

The key to learning. It calculates how much each weight contributed to the error, then adjusts them slightly to reduce it.

**Simple version**: 
- If a weight made the error bigger, decrease it
- If a weight made the error smaller, increase it
- Repeat until the network learns

---

## Part 3: Code Implementation

### Step 1: Create Your First Neural Network

```python
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

class NeuralNetwork:
    def __init__(self, layer_sizes):
        """
        layer_sizes: list of neurons per layer
        Example: [2, 3, 1] = 2 inputs, 3 hidden neurons, 1 output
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
        """Derivative of ReLU (needed for backprop)"""
        return (x > 0).astype(float)
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid"""
        return x * (1 - x)
    
    def forward(self, X):
        """
        Forward pass: move data through network
        X: input data (shape: num_samples x num_features)
        Returns: final output
        """
        self.activations = [X]  # Store for backprop
        self.z_values = []      # Store for backprop
        
        # Pass through hidden layers with ReLU
        for i in range(len(self.weights) - 1):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            a = self.relu(z)
            self.z_values.append(z)
            self.activations.append(a)
        
        # Final layer with sigmoid (for classification)
        z = np.dot(self.activations[-1], self.weights[-1]) + self.biases[-1]
        a = self.sigmoid(z)
        self.z_values.append(z)
        self.activations.append(a)
        
        return a
    
    def backward(self, X, y, learning_rate):
        """
        Backpropagation: adjust weights based on error
        y: actual output (ground truth)
        """
        m = X.shape[0]  # number of samples
        
        # Calculate error at output layer
        delta = (self.activations[-1] - y) * self.sigmoid_derivative(self.activations[-1])
        
        # Backprop through each layer
        for i in range(len(self.weights) - 1, -1, -1):
            # Calculate gradients
            dW = np.dot(self.activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            # Calculate delta for previous layer
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i-1])
            
            # Update weights and biases
            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * db
    
    def train(self, X, y, epochs=1000, learning_rate=0.1):
        """
        Train the network
        X: input data
        y: target output
        epochs: number of training iterations
        """
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)
            
            # Backward pass
            self.backward(X, y, learning_rate)
            
            # Print loss every 100 epochs
            if epoch % 100 == 0:
                loss = np.mean((output - y) ** 2)
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    def predict(self, X):
        """Make predictions"""
        output = self.forward(X)
        return (output > 0.5).astype(int)
```

### Step 2: Test on a Simple Problem

```python
# Create training data: XOR problem (simple but non-linear)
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

# Create network: 2 inputs → 4 hidden neurons → 1 output
network = NeuralNetwork([2, 4, 1])

# Train it
network.train(X_train, y_train, epochs=2000, learning_rate=0.5)

# Test predictions
print("\nPredictions:")
for i, x in enumerate(X_train):
    pred = network.predict(x.reshape(1, -1))
    print(f"Input {x} → Predicted: {pred[0][0]}, Actual: {y_train[i][0]}")
```

---

## Part 4: Understanding the Training

When you run the code:
1. **Epoch 0**: Loss is high (network hasn't learned yet)
2. **Epochs 100-500**: Loss drops quickly (network learning fast)
3. **Epochs 1000+**: Loss plateaus (network converged)

If loss isn't decreasing:
- Try a smaller learning rate (0.01 instead of 0.5)
- Try more hidden neurons
- Check your data isn't all the same value

---

## Part 5: Next Steps

Once you understand this:

1. **Try different problems**: Classify 2D points, predict house prices
2. **Experiment**: Add more layers, change activation functions
3. **Optimize**: Use momentum, batch normalization, dropout
4. **Move to frameworks**: Learn TensorFlow/PyTorch once basics click

---

## Key Concepts to Remember

| Concept | What it does |
|---------|------------|
| **Weight** | Strength of connection between neurons |
| **Bias** | Shift the neuron's decision boundary |
| **Activation** | Add curves (non-linearity) to the math |
| **Forward pass** | Input → prediction |
| **Backprop** | Measure error, adjust weights |
| **Learning rate** | How big the weight adjustments are |
| **Epochs** | How many times we train on all data |

---

## Debugging Checklist

- [ ] Loss is NaN? Check for numerical issues (very large weights)
- [ ] Loss not decreasing? Try smaller learning rate
- [ ] Loss decreases then plateaus? May need more neurons or layers
- [ ] Code crashes? Check array shapes match (print X.shape, weights[i].shape)

---

## Resources to Dive Deeper

- 3Blue1Brown's Neural Networks playlist (YouTube) - Visual intuition
- "Deep Learning" by Goodfellow et al. - The bible (skip chapters 1-2 until needed)
- Kaggle datasets - Practice on real data once comfortable
