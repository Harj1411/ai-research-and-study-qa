# Study Document QA — Evaluation Results (10 Test Questions)

**Sample PDF:** `sample_study_document.pdf` (6 pages, 19 chunks)  
**Retrieval:** TF-IDF (unigrams + bigrams) cosine similarity + term-overlap gate  
**Generation Engine:** `Gemini (gemini-3.5-flash-lite)`  
**Not-Found Fallback:** `I could not find this in the document`
**Summary:** **10/10** test questions passed exact expectations.


## Q1: Who introduced the perceptron and in what year?
**Expected:** Page(s) 1 | **Status:** `PASS`  
**Source Page References:** Page 1 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> The perceptron was introduced by Frank Rosenblatt in 1958 (p. 1).

**Retrieval Results (Top 3 Passages):**

1. **Page 1** (Score: `0.147`, Term Overlap: `0.67`) — "Introduction to Neural Networks & Deep Learning CS Study Guide — Concise Reference Document (6 Pages) Page 1: Foundations of Neural Networks 1.1 What Is an Artificial Neural Network? An artificial neural network (ANN) is a computational model inspired by the i..."
2. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "6.2 Classification Evaluation Metrics Accuracy measures the proportion of all predictions that are correct, but it can be misleading on imbalanced datasets. Precision measures the fraction of predicted positives that are truly positive, while recall measures t..."
3. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "and false negatives both matter. 6.3 Practical Deployment Considerations Before deploying a trained neural network to production, engineers evaluate inference latency, memory footprint, and robustness to distribution shift. Model compression techniques such as..."

## Q2: Why is the ReLU activation function widely used in hidden layers?
**Expected:** Page(s) 2 | **Status:** `PASS`  
**Source Page References:** Page 1, Page 2 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> ReLU is widely used in hidden layers because it is computationally fast and avoids saturation for positive inputs (p. 2).

**Retrieval Results (Top 3 Passages):**

1. **Page 2** (Score: `0.238`, Term Overlap: `1.00`) — "sigmoid suffers from the vanishing gradient problem when inputs have large magnitude. The hyperbolic tangent (tanh) function outputs values in (-1, 1) and is zero-centered, which often converges faster than sigmoid, though it still saturates at extreme values...."
2. **Page 1** (Score: `0.211`, Term Overlap: `0.67`) — "vector of numeric inputs, multiplies each input by a learnable weight, adds a bias term, and passes the weighted sum through a non-linear activation function to produce an output. 1.2 Network Layers and Architecture Modern feedforward neural networks organize ..."
3. **Page 2** (Score: `0.131`, Term Overlap: `0.67`) — "Page 2: Activation Functions 2.1 Why Non-Linearity Matters Without a non-linear activation function, stacking multiple linear layers collapses into a single linear transformation. Activation functions introduce non-linearity, enabling neural networks to approx..."

## Q3: What does the softmax activation function do in multi-class classification?
**Expected:** Page(s) 2 | **Status:** `PASS`  
**Source Page References:** Page 2, Page 3 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> The softmax activation function converts a vector of raw scores (logits) into a probability distribution whose entries are strictly positive and sum to exactly 1.0 (p. 2).

**Retrieval Results (Top 3 Passages):**

1. **Page 2** (Score: `0.404`, Term Overlap: `1.00`) — "saturation for positive inputs. 2.3 Softmax for Multi-Class Classification For multi-class classification problems, the output layer typically applies the softmax activation function. Softmax converts a vector of raw scores (logits) into a probability distribu..."
2. **Page 2** (Score: `0.309`, Term Overlap: `1.00`) — "sigmoid suffers from the vanishing gradient problem when inputs have large magnitude. The hyperbolic tangent (tanh) function outputs values in (-1, 1) and is zero-centered, which often converges faster than sigmoid, though it still saturates at extreme values...."
3. **Page 3** (Score: `0.137`, Term Overlap: `0.60`) — "Page 3: Loss Functions and Backpropagation 3.1 Measuring Error with Loss Functions A loss function quantifies how far a network's predictions are from the true target values. Regression tasks commonly use Mean Squared Error (MSE), which penalizes larger errors..."

## Q4: What are the two phases of backpropagation?
**Expected:** Page(s) 3 | **Status:** `PASS`  
**Source Page References:** Page 3 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> The two phases of backpropagation are a forward pass (which computes predictions and loss) followed by a backward pass (which applies the chain rule of calculus from the output layer back toward the input layer) (p. 3).

**Retrieval Results (Top 3 Passages):**

1. **Page 3** (Score: `0.208`, Term Overlap: `1.00`) — "dataset. 3.2 How Backpropagation Works Backpropagation is the core algorithm used to compute gradients of the loss function with respect to every weight and bias in the network. It works in two phases: a forward pass that computes predictions and loss, followe..."
2. **Page 3** (Score: `0.113`, Term Overlap: `0.33`) — "Page 3: Loss Functions and Backpropagation 3.1 Measuring Error with Loss Functions A loss function quantifies how far a network's predictions are from the true target values. Regression tasks commonly use Mean Squared Error (MSE), which penalizes larger errors..."
3. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "and false negatives both matter. 6.3 Practical Deployment Considerations Before deploying a trained neural network to production, engineers evaluate inference latency, memory footprint, and robustness to distribution shift. Model compression techniques such as..."

## Q5: What is the standard default learning rate for the Adam optimizer?
**Expected:** Page(s) 4 | **Status:** `PASS`  
**Source Page References:** Page 4 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> The standard default learning rate for the Adam optimizer is 0.001 (pp. 4).

**Retrieval Results (Top 3 Passages):**

1. **Page 4** (Score: `0.345`, Term Overlap: `1.00`) — "strikes a practical balance, typically processing 32, 64, or 128 examples per update. 4.2 Momentum and Adam Momentum accelerates SGD by accumulating an exponentially decaying moving average of past gradients, dampening oscillations in steep directions. The Ada..."
2. **Page 4** (Score: `0.305`, Term Overlap: `0.83`) — "optimizer because it converges rapidly with minimal manual tuning; its standard default learning rate is 0.001. 4.3 Key Hyperparameters Unlike weights and biases learned during training, hyperparameters are set prior to training. The most critical hyperparamet..."
3. **Page 4** (Score: `0.048`, Term Overlap: `0.33`) — "Page 4: Optimization Algorithms and Hyperparameters 4.1 Gradient Descent Variants Once gradients are calculated, an optimizer updates the network parameters. Batch Gradient Descent computes gradients over the entire dataset before each step, which is accurate ..."

## Q6: What is the difference between L1 and L2 regularization?
**Expected:** Page(s) 5 | **Status:** `PASS`  
**Source Page References:** Page 5 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> L2 regularization adds a penalty proportional to the squared magnitude of the weights to the loss function, encouraging smaller and smoother weights (pp. 5, 5). L1 regularization adds a penalty proportional to the absolute value of the weights, promoting sparsity (pp. 5, 5).

**Retrieval Results (Top 3 Passages):**

1. **Page 5** (Score: `0.331`, Term Overlap: `0.75`) — "is the primary way to diagnose overfitting. 5.2 L1, L2 Regularization, and Dropout L2 regularization (weight decay) adds a penalty proportional to the squared magnitude of the weights to the loss function, encouraging smaller and smoother weights. L1 regulariz..."
2. **Page 5** (Score: `0.285`, Term Overlap: `0.75`) — "Page 5: Overfitting and Regularization Techniques 5.1 Overfitting vs Underfitting Overfitting occurs when a model memorizes noise and spurious details in the training set, achieving very low training error but poor performance on unseen test data. Underfitting..."
3. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "and false negatives both matter. 6.3 Practical Deployment Considerations Before deploying a trained neural network to production, engineers evaluate inference latency, memory footprint, and robustness to distribution shift. Model compression techniques such as..."

## Q7: How does dropout prevent neurons from co-adapting?
**Expected:** Page(s) 5 | **Status:** `PASS`  
**Source Page References:** Page 2, Page 5 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> Dropout prevents neurons from co-adapting by randomly deactivating a fraction of neurons (commonly between 0.2 and 0.5) during each training step, causing them to act like an ensemble of smaller sub-networks (p. 5).

**Retrieval Results (Top 3 Passages):**

1. **Page 5** (Score: `0.192`, Term Overlap: `0.75`) — "is the primary way to diagnose overfitting. 5.2 L1, L2 Regularization, and Dropout L2 regularization (weight decay) adds a penalty proportional to the squared magnitude of the weights to the loss function, encouraging smaller and smoother weights. L1 regulariz..."
2. **Page 5** (Score: `0.105`, Term Overlap: `0.50`) — "each training step, preventing neurons from co-adapting and acting like an ensemble of smaller sub-networks. 5.3 Early Stopping and Data Augmentation Early stopping halts training when validation loss stops improving for a specified number of epochs, known as ..."
3. **Page 2** (Score: `0.084`, Term Overlap: `0.50`) — "saturation for positive inputs. 2.3 Softmax for Multi-Class Classification For multi-class classification problems, the output layer typically applies the softmax activation function. Softmax converts a vector of raw scores (logits) into a probability distribu..."

## Q8: What is a common train, validation, and test split ratio for medium-sized datasets?
**Expected:** Page(s) 6 | **Status:** `PASS`  
**Source Page References:** Page 6 | **Mode:** `gemini:gemini-3.5-flash-lite`

**Answer:**  
> A common split ratio for medium-sized datasets is 70% training, 15% validation, and 15% test (p. 6).

**Retrieval Results (Top 3 Passages):**

1. **Page 6** (Score: `0.430`, Term Overlap: `1.00`) — "Page 6: Model Evaluation and Deployment 6.1 Train, Validation, and Test Splits To estimate real-world generalization reliably, datasets are divided into three disjoint subsets: a training set for fitting weights, a validation set for tuning hyperparameters and..."
2. **Page 5** (Score: `0.048`, Term Overlap: `0.25`) — "Page 5: Overfitting and Regularization Techniques 5.1 Overfitting vs Underfitting Overfitting occurs when a model memorizes noise and spurious details in the training set, achieving very low training error but poor performance on unseen test data. Underfitting..."
3. **Page 1** (Score: `0.022`, Term Overlap: `0.12`) — "connects to every neuron in the preceding layer. A network with two or more hidden layers is commonly described as a deep neural network, which gives rise to the term deep learning. Hidden layers allow the model to learn hierarchical feature representations au..."

## Q9: What is the capital city of France?
**Expected:** Unanswerable → `I could not find this in the document` | **Status:** `PASS`  
**Source Page References:** None | **Mode:** `retrieval-gate`

**Answer:**  
> I could not find this in the document

**Retrieval Results (Top 3 Passages):**

1. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "and false negatives both matter. 6.3 Practical Deployment Considerations Before deploying a trained neural network to production, engineers evaluate inference latency, memory footprint, and robustness to distribution shift. Model compression techniques such as..."
2. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "6.2 Classification Evaluation Metrics Accuracy measures the proportion of all predictions that are correct, but it can be misleading on imbalanced datasets. Precision measures the fraction of predicted positives that are truly positive, while recall measures t..."
3. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "Page 6: Model Evaluation and Deployment 6.1 Train, Validation, and Test Splits To estimate real-world generalization reliably, datasets are divided into three disjoint subsets: a training set for fitting weights, a validation set for tuning hyperparameters and..."

## Q10: How do you configure a Kubernetes Horizontal Pod Autoscaler?
**Expected:** Unanswerable → `I could not find this in the document` | **Status:** `PASS`  
**Source Page References:** None | **Mode:** `retrieval-gate`

**Answer:**  
> I could not find this in the document

**Retrieval Results (Top 3 Passages):**

1. **Page 5** (Score: `0.103`, Term Overlap: `0.20`) — "each training step, preventing neurons from co-adapting and acting like an ensemble of smaller sub-networks. 5.3 Early Stopping and Data Augmentation Early stopping halts training when validation loss stops improving for a specified number of epochs, known as ..."
2. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "6.2 Classification Evaluation Metrics Accuracy measures the proportion of all predictions that are correct, but it can be misleading on imbalanced datasets. Precision measures the fraction of predicted positives that are truly positive, while recall measures t..."
3. **Page 6** (Score: `0.000`, Term Overlap: `0.00`) — "and false negatives both matter. 6.3 Practical Deployment Considerations Before deploying a trained neural network to production, engineers evaluate inference latency, memory footprint, and robustness to distribution shift. Model compression techniques such as..."
