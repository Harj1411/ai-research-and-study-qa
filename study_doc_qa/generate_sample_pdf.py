"""Generate a 6-page text-based study PDF for the Document QA tool."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Page 1: Foundations of Neural Networks",
        [
            (
                "1.1 What Is an Artificial Neural Network?",
                "An artificial neural network (ANN) is a computational model inspired by the interconnected "
                "neurons of the human brain. The fundamental building block is the perceptron, introduced by "
                "Frank Rosenblatt in 1958. A single neuron takes a vector of numeric inputs, multiplies each "
                "input by a learnable weight, adds a bias term, and passes the weighted sum through a "
                "non-linear activation function to produce an output.",
            ),
            (
                "1.2 Network Layers and Architecture",
                "Modern feedforward neural networks organize neurons into three types of layers: the input "
                "layer, one or more hidden layers, and the output layer. In a dense (fully connected) layer, "
                "every neuron connects to every neuron in the preceding layer. A network with two or more "
                "hidden layers is commonly described as a deep neural network, which gives rise to the term "
                "deep learning. Hidden layers allow the model to learn hierarchical feature representations "
                "automatically from raw data rather than relying on manual feature engineering.",
            ),
            (
                "1.3 Common Use Cases",
                "Neural networks excel at pattern recognition tasks where explicit rules are difficult to "
                "write, such as image classification, speech recognition, machine translation, fraud "
                "detection, and medical imaging diagnostics. Their performance scales strongly with both "
                "dataset size and available parallel compute such as GPUs and TPUs.",
            ),
        ],
    ),
    (
        "Page 2: Activation Functions",
        [
            (
                "2.1 Why Non-Linearity Matters",
                "Without a non-linear activation function, stacking multiple linear layers collapses into "
                "a single linear transformation. Activation functions introduce non-linearity, enabling "
                "neural networks to approximate complex, curved decision boundaries and arbitrary continuous "
                "functions.",
            ),
            (
                "2.2 Sigmoid, Tanh, and ReLU",
                "The sigmoid function maps any real-valued input to the range (0, 1), making it useful for "
                "binary probability outputs. However, sigmoid suffers from the vanishing gradient problem "
                "when inputs have large magnitude. The hyperbolic tangent (tanh) function outputs values in "
                "(-1, 1) and is zero-centered, which often converges faster than sigmoid, though it still "
                "saturates at extreme values. The Rectified Linear Unit (ReLU), defined as f(x) = max(0, x), "
                "is the most widely used activation in hidden layers because it is computationally fast and "
                "avoids saturation for positive inputs.",
            ),
            (
                "2.3 Softmax for Multi-Class Classification",
                "For multi-class classification problems, the output layer typically applies the softmax "
                "activation function. Softmax converts a vector of raw scores (logits) into a probability "
                "distribution whose entries are strictly positive and sum to exactly 1.0. Variants such as "
                "Leaky ReLU and GELU are also popular in modern deep architectures to prevent the dying ReLU "
                "problem where neurons output zero permanently.",
            ),
        ],
    ),
    (
        "Page 3: Loss Functions and Backpropagation",
        [
            (
                "3.1 Measuring Error with Loss Functions",
                "A loss function quantifies how far a network's predictions are from the true target values. "
                "Regression tasks commonly use Mean Squared Error (MSE), which penalizes larger errors "
                "quadratically. Binary classification uses binary cross-entropy, while multi-class "
                "classification uses categorical cross-entropy (also called log loss). Training aims to "
                "minimize the average loss across the training dataset.",
            ),
            (
                "3.2 How Backpropagation Works",
                "Backpropagation is the core algorithm used to compute gradients of the loss function with "
                "respect to every weight and bias in the network. It works in two phases: a forward pass "
                "that computes predictions and loss, followed by a backward pass that applies the chain rule "
                "of calculus from the output layer back toward the input layer. These gradients indicate "
                "both the direction and magnitude by which each parameter should be adjusted.",
            ),
            (
                "3.3 Vanishing and Exploding Gradients",
                "In very deep networks, repeatedly multiplying small gradients across many layers can cause "
                "the vanishing gradient problem, slowing learning in early layers. Conversely, multiplying "
                "large gradients can cause exploding gradients, producing unstable weight updates. Techniques "
                "such as ReLU activations, careful weight initialization (He or Xavier), gradient clipping, "
                "and residual skip connections help mitigate both issues.",
            ),
        ],
    ),
    (
        "Page 4: Optimization Algorithms and Hyperparameters",
        [
            (
                "4.1 Gradient Descent Variants",
                "Once gradients are calculated, an optimizer updates the network parameters. Batch Gradient "
                "Descent computes gradients over the entire dataset before each step, which is accurate but "
                "slow on large datasets. Stochastic Gradient Descent (SGD) updates parameters using a single "
                "example at a time, introducing noise that can help escape shallow local minima. Mini-batch "
                "gradient descent strikes a practical balance, typically processing 32, 64, or 128 examples "
                "per update.",
            ),
            (
                "4.2 Momentum and Adam",
                "Momentum accelerates SGD by accumulating an exponentially decaying moving average of past "
                "gradients, dampening oscillations in steep directions. The Adam optimizer (Adaptive Moment "
                "Estimation) combines momentum with per-parameter adaptive learning rates derived from the "
                "first and second moments of the gradients. Adam is widely favored as a default optimizer "
                "because it converges rapidly with minimal manual tuning; its standard default learning rate "
                "is 0.001.",
            ),
            (
                "4.3 Key Hyperparameters",
                "Unlike weights and biases learned during training, hyperparameters are set prior to "
                "training. The most critical hyperparameter is the learning rate, which controls the step "
                "size of each parameter update. If the learning rate is too high, training may diverge; if "
                "it is too low, convergence becomes excessively slow. Other major hyperparameters include "
                "batch size, number of epochs, hidden layer width, and network depth.",
            ),
        ],
    ),
    (
        "Page 5: Overfitting and Regularization Techniques",
        [
            (
                "5.1 Overfitting vs Underfitting",
                "Overfitting occurs when a model memorizes noise and spurious details in the training set, "
                "achieving very low training error but poor performance on unseen test data. Underfitting "
                "occurs when a model is too simple to capture the underlying pattern, resulting in high "
                "error on both training and validation sets. Monitoring validation loss alongside training "
                "loss is the primary way to diagnose overfitting.",
            ),
            (
                "5.2 L1, L2 Regularization, and Dropout",
                "L2 regularization (weight decay) adds a penalty proportional to the squared magnitude of "
                "the weights to the loss function, encouraging smaller and smoother weights. L1 "
                "regularization adds a penalty proportional to the absolute value of the weights, promoting "
                "sparsity. Dropout randomly deactivates a fraction of neurons (commonly between 0.2 and 0.5) "
                "during each training step, preventing neurons from co-adapting and acting like an "
                "ensemble of smaller sub-networks.",
            ),
            (
                "5.3 Early Stopping and Data Augmentation",
                "Early stopping halts training when validation loss stops improving for a specified number "
                "of epochs, known as patience. Data augmentation artificially expands the training dataset "
                "by applying label-preserving transformations such as random cropping, horizontal flipping, "
                "or slight rotation for images. Batch normalization also acts as a mild regularizer while "
                "stabilizing the distribution of layer inputs.",
            ),
        ],
    ),
    (
        "Page 6: Model Evaluation and Deployment",
        [
            (
                "6.1 Train, Validation, and Test Splits",
                "To estimate real-world generalization reliably, datasets are divided into three disjoint "
                "subsets: a training set for fitting weights, a validation set for tuning hyperparameters "
                "and early stopping, and a held-out test set used only once for final evaluation. A common "
                "split ratio for medium-sized datasets is 70% training, 15% validation, and 15% test.",
            ),
            (
                "6.2 Classification Evaluation Metrics",
                "Accuracy measures the proportion of all predictions that are correct, but it can be "
                "misleading on imbalanced datasets. Precision measures the fraction of predicted positives "
                "that are truly positive, while recall measures the fraction of actual positives that the "
                "model correctly identifies. The F1 score is the harmonic mean of precision and recall, "
                "providing a single balanced metric when false positives and false negatives both matter.",
            ),
            (
                "6.3 Practical Deployment Considerations",
                "Before deploying a trained neural network to production, engineers evaluate inference "
                "latency, memory footprint, and robustness to distribution shift. Model compression "
                "techniques such as quantization (for example, reducing 32-bit floating-point weights to "
                "8-bit integers) and pruning significantly speed up inference on edge devices while "
                "preserving most of the model's predictive accuracy.",
            ),
        ],
    ),
]


def build_sample_pdf(output_path: Path) -> Path:
    """Create the 6-page sample study PDF at `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        rightMargin=0.8 * inch,
        leftMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
        title="Introduction to Neural Networks and Deep Learning - Study Guide",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "StudyTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=10,
    )
    page_heading_style = ParagraphStyle(
        "PageHeading",
        parent=styles["Heading2"],
        fontSize=14,
        spaceAfter=10,
    )
    sub_heading_style = ParagraphStyle(
        "SubHeading",
        parent=styles["Heading3"],
        fontSize=11.5,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )

    story = []
    for idx, (page_title, sections) in enumerate(PAGES):
        if idx == 0:
            story.append(
                Paragraph("Introduction to Neural Networks & Deep Learning", title_style)
            )
            story.append(
                Paragraph(
                    "<i>CS Study Guide &mdash; Concise Reference Document (6 Pages)</i>",
                    body_style,
                )
            )
            story.append(Spacer(1, 0.1 * inch))

        story.append(Paragraph(page_title, page_heading_style))
        for sub_title, body_text in sections:
            story.append(Paragraph(sub_title, sub_heading_style))
            story.append(Paragraph(body_text, body_style))

        if idx < len(PAGES) - 1:
            story.append(PageBreak())

    doc.build(story)
    return output_path


if __name__ == "__main__":
    target = Path(__file__).parent / "sample_study_document.pdf"
    created = build_sample_pdf(target)
    print(f"Created sample study PDF: {created} ({len(PAGES)} pages)")
