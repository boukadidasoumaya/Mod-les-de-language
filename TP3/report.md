# CSC 8614 – CI3: Parameter-Efficient Fine-Tuning with LoRA

**Student:** Boukadida Soumaya  

## 1. Environment and reproducibility

The experiment was conducted using **Google Colab**, a cloud-based Python notebook environment.

- Platform: **Google Colab**
- Python version: **3.13.18**
- Operating system: **Linux (Google Colab runtime)**
- PyTorch: **2.9.1**
- tiktoken: **0.12.0**
- pandas: **2.3.3**
- matplotlib: **3.10.8**
- TensorFlow: **2.22.0**
- tqdm: **4.67.1**
- Random seed: **123**



## 2. LoRA implementation

### Exercise 1 – LoRALayer

The `LoRALayer` class implements Low-Rank Adaptation using two trainable matrices, A and B.

Matrix A projects the input into a lower-dimensional space, while matrix B projects it back to the output dimension. The scaling factor is calculated as alpha divided by rank.

Matrix A is initialized using Kaiming uniform initialization, while matrix B is initialized with zeros. Therefore, the LoRA update is initially zero.

### Exercise 2 – LinearWithLoRA

The `LinearWithLoRA` class wraps an existing linear layer and adds a LoRA branch.

The forward pass combines the original linear transformation with the LoRA update:

`output = original_linear(x) + lora(x)`

This allows the model to keep its original weights while learning additional parameters through LoRA.

### Exercise 3 – Replacing linear layers

The `replace_linear_with_lora` function recursively visits the model and replaces standard linear layers with `LinearWithLoRA` modules.

The final `out_head` layer is excluded from this replacement because it is the original vocabulary output layer.

### Exercise 4 – Freezing and activating LoRA parameters

The `freeze_and_activate_lora` function first freezes all model parameters. Then, it activates only the A and B matrices inside each LoRA module.

This means that the original GPT weights are not updated during training. Only the small LoRA matrices are trainable.

## 3. Model structure and parameter counts

### Question 1 – Model structure

Yes, there is a difference between the original model and the model after applying LoRA.

In the original model, the attention and feed-forward blocks contain standard Linear layers. After applying LoRA, these layers are replaced by LinearWithLoRA modules. Each new module contains the original frozen linear layer and an additional LoRA layer.

This allows the model to adapt to the new task without updating all the original GPT-2 weights.


### Question 2 – Trainable parameters

After applying LoRA and freezing the original parameters, the notebook produced the following output:

```text
trainable params: 1,327,104
all params: 164,364,288
trainable%: 0.81%
```

Only 0.81% of the model parameters are trainable. This shows that LoRA significantly reduces the number of parameters that need to be updated during fine-tuning.

The gradient verification was also successful:

```text
Parameters with gradients: 144
Frozen parameters correctly without gradients: 197
SUCCESS: Gradients are flowing correctly only into LoRA parameters.
```

This confirms that gradients are correctly calculated for the trainable LoRA parameters, while the frozen parameters do not receive gradients.


## 4. Classification head and training

### Question 3 – Trainable parameters after adding the classification head

After adding the classification head, the notebook produced:

```text
trainable params: 1,328,642
all params: 125,768,450
trainable%: 1.06%
```

The number of trainable parameters increased from 1,327,104 to 1,328,642 because the new classification head contains 1,538 trainable parameters.

The total number of parameters decreased because the original GPT-2 vocabulary output head was replaced by a much smaller two-class output head.

The trainable percentage increased from 0.81% to 1.06%. However, the model still trains only a small fraction of its parameters.
### Question 4 – Training results and loss trend

I tested three different numbers of training epochs: 1, 3 and 5. For each experiment, the model was restored to its initial state and a new optimizer was created. This makes the comparison fairer because each experiment starts from the same model weights.

The results were:

| Number of epochs | Final training loss | Final training accuracy |
|---|---:|---:|
| 1 epoch | 0.4379 | 92.11% |
| 3 epochs | 0.0543 | 98.41% |
| 5 epochs | 0.0101 | 99.66% |

The loss generally decreases as the number of epochs increases, while the training accuracy improves.

The best training results were obtained with 5 epochs, reaching 99.66% accuracy. This is reasonable because the model progressively learns to distinguish spam messages from normal messages.

However, a very high training accuracy does not necessarily mean that the model will perform equally well on unseen messages. This is why the test set is important.

## 5. Test Evaluation

### Question 5 – Test accuracy and comparison with training accuracy

After the 5-epoch experiment, the model was evaluated on the test set.

The result was:

```text
Test Set Accuracy: 96.99%
```

The training accuracy after 5 epochs was 99.66%, while the test accuracy was 96.99%.

There is a difference of 2.67 percentage points between the two results.

The test accuracy is slightly lower than the training accuracy, which is normal because the model is evaluated on messages it has not seen during training.

The result is still very good. It suggests that the model learned useful patterns for spam detection and generalizes well to unseen messages, although the small difference may indicate some overfitting.

## 6. Inference on New Messages

### Question 6 – Examples of predictions

I also tested the model with two new messages.

**Example 1:**

Input:

```text
There is a big cash prize for you, call immediately.
```

Prediction:

```text
SPAM
Confidence: 0.99
```

**Example 2:**

Input:

```text
Hey, are we still meeting for lunch tomorrow?
```

Prediction:

```text
HAM (Normal)
Confidence: 1.00
```

The model correctly classified both examples. It identified the message offering a cash prize as spam and the message about meeting for lunch as a normal message.

These examples show that the fine-tuned model can classify new SMS messages and provide a confidence score for its prediction.

## 7. Conclusion

In this practical work, I implemented LoRA and applied it to a pre-trained GPT-2 model for SMS spam classification.

The main advantage of LoRA is that it allows fine-tuning while updating only a small percentage of the model parameters. After adding the classification head, only 1.06% of the parameters were trainable.

I compared training with 1, 3 and 5 epochs. The best training accuracy was obtained with 5 epochs, reaching 99.66%. The final test accuracy was 96.99%, which is a good result.

Overall, this practical work showed how LoRA can reduce the number of trainable parameters while still achieving good performance on a text classification task.