# Lesson 3 — Machine Learning Types and How LLMs Learn

**AI Learning From Scratch | Study Notes**  
**Lesson result:** 8/8 correct ✅

## 1. The Big Picture

Machine learning methods differ mainly in **where their learning signal comes from** and **what they are trying to achieve**.

| Learning approach | Training signal | Main goal | Example |
|---|---|---|---|
| **Supervised learning** | Examples with known labels/targets | Predict a target for new inputs | Detect fraudulent transactions |
| **Unsupervised learning** | Data without target labels | Find hidden structure or patterns | Group customers by behavior |
| **Self-supervised learning** | Targets automatically derived from raw data | Learn useful representations and patterns | Predict the next token in text |
| **Reinforcement learning (RL)** | Rewards from actions and outcomes | Maximize expected cumulative reward | Learn a game-playing strategy |

## 2. Supervised Learning

A model learns from input-output examples, often represented as `(X, y)`:

- `X` = features or inputs.
- `y` = ground-truth label or numerical target.

### Classification

Predicts a **category** or class.

- Fraudulent vs. legitimate transaction → **binary classification**.
- Cat, dog, or bird → **multiclass classification**.

### Regression

Predicts a **continuous numerical value**.

- Delivery time in minutes.
- House price.
- Temperature tomorrow.

**Remember:** Classification predicts *which class*; regression predicts *how much/how many*.

## 3. Unsupervised Learning

The data has **no predefined target labels**. The model identifies patterns or structure.

**Clustering** groups similar observations, for example, customers with similar purchasing habits. A clustering algorithm does not know the correct group names in advance; humans may interpret and name the clusters afterward.

Other unsupervised tasks can include dimensionality reduction and anomaly exploration.

**Important distinction:** A group discovered by clustering is not the same as a labeled class provided for supervised training.

## 4. Self-Supervised Learning

Self-supervised learning **creates training targets from the data itself**, instead of relying on people to label every example.

### Next-token prediction in LLMs

Suppose the training text says:

> The sky is blue.

The model may receive `The sky is` as context and train to predict the next token, `blue` (tokenization may vary).

The target comes directly from the original sequence. During training, the model compares its predicted token probabilities with the actual next token and updates its parameters.

**Key idea:** Self-supervised training is commonly used for LLM pretraining at scale. It is distinct from supervised instruction fine-tuning, even though both can use a prediction loss.

## 5. Cross-Entropy Loss

Cross-entropy measures how much probability the model gives to the correct target (for a single correct token):

\[
L = -\log P(\text{correct token})
\]

- **Higher probability** for the correct token → **lower loss**.
- **Lower probability** for the correct token → **higher loss**.

| Probability assigned to correct token | Loss (natural log) |
|---|---:|
| 0.10 | 2.303 |
| 0.50 | 0.693 |
| 0.90 | 0.105 |

**Intuition:** The model is rewarded by the training objective for assigning more probability to correct targets; gradient-based optimization adjusts model weights to reduce average loss.

## 6. Reinforcement Learning (RL)

In RL, an **agent** interacts with an **environment**:

1. Observe the current state or observation.
2. Choose an action using a policy.
3. Receive a reward and a new observation.
4. Learn a policy that maximizes **expected cumulative reward**, potentially over many steps.

Examples: game-playing, robotics, and sequential decision-making.

**Important:** RL is not just about getting the largest immediate reward. An action with a small immediate reward might lead to a better long-term outcome.

## 7. LLM Pretraining vs. Fine-Tuning

A simplified LLM development pipeline:

```text
Raw text / other training data
            ↓
Self-supervised pretraining
(learn language patterns, representations, knowledge)
            ↓
Supervised fine-tuning (SFT)
(learn to respond to instructions using examples)
            ↓
Optional preference / reinforcement-based alignment
(improve responses according to feedback objectives)
            ↓
Deployed assistant / model
```

### Supervised Fine-Tuning (SFT)

SFT trains a pretrained model on curated input-response demonstrations, such as:

- Instruction: “Summarize this paragraph.”
- Target response: a useful, appropriately formatted summary.

**Primary purpose:** Improve instruction following and task-specific behavior. It is generally not training a model from scratch.

## 8. AI Agents Are Not Necessarily RL Agents

An **AI agent** is a system that can use a model to select actions, work toward a goal, and potentially interact with tools or an environment.

An agent might:

- Use a pretrained LLM.
- Plan steps.
- Call tools such as search, code execution, or APIs.
- Use feedback from tool results to decide the next step.

It **does not need to be trained with reinforcement learning**. RL is a *training paradigm*, whereas “agent” often describes a *system architecture or behavior*.

## 9. Fast Decision Guide

| Question | Most likely answer |
|---|---|
| Do we have known categories to predict? | **Supervised classification** |
| Do we have numerical targets to predict? | **Supervised regression** |
| Do we want to discover groups without labels? | **Unsupervised clustering** |
| Are targets extracted from raw training examples? | **Self-supervised learning** |
| Does a system learn actions from rewards over time? | **Reinforcement learning** |
| Are we teaching a pretrained LLM to follow examples of instructions? | **Supervised fine-tuning** |
| Does an LLM-based system call tools and act toward a goal? | **Agent**, not necessarily RL |

## 10. Your Lesson 3 Review

You answered **all 8 questions correctly (8/8)**:

1. Fraud detection with labeled transactions → Supervised classification.
2. Delivery-time prediction → Regression.
3. Discovering customer groups without labels → Unsupervised clustering.
4. Next-token training targets → Existing next tokens in the data.
5. RL objective → Maximize expected cumulative reward.
6. Correct token probability rises → Cross-entropy loss falls.
7. SFT purpose → Improve instruction following from demonstrations.
8. All AI agents use RL? → No.

## Key Takeaways to Memorize

- **Supervised:** learns from labeled input-target examples.
- **Classification:** predicts classes; **regression:** predicts numbers.
- **Unsupervised:** discovers structure without target labels.
- **Self-supervised:** creates targets from raw data; central to LLM pretraining.
- **Cross-entropy:** greater probability on the correct token means lower loss.
- **RL:** learns behavior to maximize expected *long-term* reward.
- **SFT:** adapts pretrained models to follow instructions using demonstrations.
- **Agent ≠ RL:** an agent may use an LLM and tools without RL training.

---

**Ready for the next lesson:** Build on these foundations by exploring how neural networks represent and learn patterns.
