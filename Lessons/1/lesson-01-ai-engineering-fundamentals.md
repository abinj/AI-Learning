# Lesson 1 — Introduction to AI Engineering

**Level:** Beginner | **Module:** Machine learning foundations  
**Purpose:** A quick-reference guide to the AI landscape and the responsibilities of an AI engineer.

## 1. AI terminology

| Term | Definition | Example |
|---|---|---|
| Artificial intelligence (AI) | Broad field of building systems that perform tasks associated with intelligence. | Chess-playing system |
| Machine learning (ML) | Methods that learn patterns from data instead of relying exclusively on hand-written rules. | Fraud detection |
| Deep learning | A subset of ML using multilayer neural networks. | Image recognition |
| Generative AI | Systems that generate new content, such as text, images or audio. | Text or image generation |
| Large language model (LLM) | A large model trained to process language; generative LLMs produce text and other supported outputs. | Conversational assistant |

A simplified relationship for modern generative language models:

```text
Artificial intelligence
└── Machine learning
    └── Deep learning
        └── Modern generative AI
            └── Generative LLMs
```

This is a teaching simplification, not an exhaustive taxonomy. Not all AI uses ML, and not all deep learning is generative.

## 2. What is AI engineering?

AI engineering is the discipline of building useful, reliable software systems using AI models. A model is a component of an application, not the entire application.

An AI engineer combines model capabilities with application logic, data, tools, evaluation, security and operational infrastructure.

```mermaid
flowchart TD
    U[User request] --> A[Application / API]
    A <--> M[AI model]
    A <--> D[Data sources]
    A <--> T[Authorized tools]
    A --> V[Validate response and enforce policies]
    V --> R[Final response]
```

Authorization must also be enforced **before** accessing protected data or executing tools. The diagram is conceptual; actual systems may involve several model and tool interactions.

### Example: AI banking assistant

A customer asks, "What is my account balance?"

- The model interprets the natural-language question.
- The application authenticates the customer and checks authorization.
- A backend service retrieves the actual balance.
- The model or deterministic application code formats the result.
- The application validates the response and protects sensitive data.

**Engineering principle:** The model is not the authoritative source of operational business data. Retrieve facts from trusted systems and enforce permissions in application code.

## 3. AI engineering versus related roles

| Role | Typical focus |
|---|---|
| Data scientist | Data analysis, experimentation, statistics and predictive insights. |
| ML engineer | Training, evaluating, deploying and maintaining ML models. |
| AI engineer | Integrating models, retrieval, tools and workflows into dependable AI applications. |

These roles overlap; their responsibilities vary by organization.

For an applied AI engineering career, prioritize model integration, evaluation, retrieval-augmented generation (RAG), agents, security and production system architecture, while building sufficient ML foundations.

## 4. Training versus inference

| Aspect | Training | Inference |
|---|---|---|
| Purpose | Learn useful model parameters | Produce predictions or responses |
| Input | Training data and an objective | New input or context |
| Output | Learned or updated model parameters | Prediction or generated content |
| Parameters | Usually updated | Normally unchanged |
| Example | Train a spam classifier | Classify a new email |

```text
TRAINING:   Training data + objective → Learning algorithm → Trained model
INFERENCE:  New input + trained model → Prediction or response
```

A typical chatbot performs inference when you send a message. Providing conversation history or external information changes its context, not normally its model weights.

## 5. Key takeaways

- AI is broader than machine learning; deep learning is a subset of ML.
- Generative AI creates content; LLMs are one important type of model.
- A production AI system requires more than a model: application logic, trusted data, security and validation matter.
- Training learns parameters; inference uses those parameters.
- Model outputs should not automatically be treated as verified facts.

## 6. Quick revision questions

1. What is the difference between AI, ML and deep learning?
2. Why is an AI model not a complete AI application?
3. Where should an AI banking assistant obtain account balances?
4. How does training differ from inference?

**Answers:** (1) AI is the broad field; ML learns from data; deep learning uses multilayer neural networks. (2) It needs application logic, data, tools, security and validation. (3) An authorized banking backend. (4) Training learns parameters; inference uses existing parameters to generate outputs.

**Next:** Lesson 2 — How machine learning models learn.
