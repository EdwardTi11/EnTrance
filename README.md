# EnTrance: Entropy-Guided Neural Traversal for Adaptive Decoding

![EnTrance Pareto Frontier](eval/pareto_plot.png)

🚀 **Dynamic inference-time decoding for autoregressive language models.**

**EnTrance** is an inference-time decoding framework that monitors a language model's token distribution at every decoding step to dynamically adapt the sampling temperature on the fly.

Instead of applying a rigid, fixed temperature across an entire generation, EnTrance tracks the model's normalized entropy using an incremental Exponential Moving Average (EMA). It automatically lowers temperature when the model is confident and raises it when the model encounters complex, ambiguous branching points.

The implementation runs directly on model logits using `llama.cpp` and `llama-cpp-python`.

## 💡 Core Concept

At each generation step, EnTrance hooks into the model's logit outputs and observes core distribution properties:

- **Entropy:** How broadly probability is scattered across the full vocabulary.

```text
logits ──> probability distribution ──> observations ──> EMA tracker ──> adaptive policy ──> sampling
```

By calculating an **entropy z-score** via a streaming Exponential Moving Average (EMA) (O(1) constant memory and time updates), the system continuously tunes the temperature:

- **High Entropy (z > 0):** Unusually high uncertainty → **Higher Temperature** (encourages exploration).
- **Low Entropy (z < 0):** High model confidence → **Lower Temperature** (encourages precision).

## 🛠 Architecture Flow

```text
                         Prompt ──> Chat Formatting ──> Tokenize
                                                            │
                                                            ▼
                                                      Language Model
                                                            │
                                                            ▼
                                                          Logits
                                                            │
                                                            ▼
                                                   ┌─────────────────┐
                                                   │ Observe Metrics │
                                                   └────────┬────────┘
                                                            │
                                                            ▼
                                                  Streaming EMA Tracker
                                                   (Entropy z-score)
                                                            │
                                                            ▼
                                                   Decoder Controller
                                                            │
                                                            ▼
                                                   Adaptive Temperature
                                                            │
                                                            ▼
                                                      Min-p Sampling
                                                            │
                                                            ▼
                                                    Selected Token ──> Loop Next Step
```

## ⚙️ Project Structure

```text
EnTrance/
├── eval/
│   ├── evaluate.py
│   └── pareto_plot.png # Graph of EnTrance's score relative to other models.
├── model_design/
│   ├── adaptive_control.py  # Metrics tracking & z-score temperature scaling
│   └── engine.py            # Token-by-token generation & custom sampler
├── models/                  # Local GGUF model storage
├── .gitignore
├── LICENSE                  # MIT License
├── main.py                  # Interactive CLI chat interface
├── pyproject.toml           # Project metadata & dependencies
├── README.md
└── uv.lock                  # Reproducible dependency lockfile
```

## 🚀 Quick Start

### 1. Prerequisites & Installation

Ensure you have [uv](https://astral.sh) installed, along with C++ compilers set up properly if building `llama-cpp-python` with hardware acceleration (CUDA, Metal, etc.).

```bash
# Clone the repository
git clone https://github.com/EdwardTi11/EnTrance.git
cd EnTrance

# Create a virtual environment and install dependencies from uv.lock
uv sync
```

*(Optional)* To build `llama-cpp-python` with hardware acceleration before or during sync, pass `CMAKE_ARGS` (for example, `CMAKE_ARGS="-DGGML_CUDA=on" uv sync` or `CMAKE_ARGS="-DGGML_METAL=on" uv sync`).

### 2. Download a Model

Place any compatible `.gguf` model into the `models/` directory:

```bash
mkdir -p models/
# Download your preferred GGUF into models/ (e.g., Llama-3, Mistral, Qwen)
```

### 3. Run Interactive Chat

Test the adaptive decoding framework natively via the command line interface:

```bash
uv run python main.py
```

## 📊 Benchmark Evaluation

**[📓 Run the EnTrance Evaluation on Kaggle](https://www.kaggle.com/code/edwardtitov/entrance-evaluation)**

The notebook provides an executable demonstration of EnTrance, including evaluation inputs, generated outputs, and experimental results.

To quantify the trade-off between creative variety and local narrative flow, EnTrance was evaluated against fixed-temperature baselines across **50 prompts** from the `euclaise/writingprompts` test split (**3 random seeds per prompt**, 150 total generations per condition, `max_tokens=1024` using `Qwen3-4B-Instruct-2507-Q4_K_M`).

| Condition | Cross-Run Lexical Diversity (↑) | Local Semantic Continuity (↑) | Mean Temperature ± SD |
| :--- | :---: | :---: | :---: |
| Fixed T=0.5 | 0.6042 | 0.5684 | 0.50 ± 0.00 |
| Fixed T=0.8 | 0.6399 | 0.5699 | 0.80 ± 0.00 |
| Fixed T=0.96 | 0.6319 | 0.5664 | 0.96 ± 0.00 |
| Fixed T=1.1 | 0.6285 | 0.5654 | 1.10 ± 0.00 |
| **EnTrance** | **0.6917** | **0.5742** | 0.96 ± 0.58 |

### Key Findings

- **Unmatched Performance Across Metrics:** EnTrance achieves both the highest cross-run lexical diversity (**0.6917**, measured as $1 - \text{mean pairwise TF-IDF cosine similarity}$ across seeds) and the highest local semantic continuity (**0.5742**, measured as mean adjacent-sentence cosine similarity via FastEmbed `BAAI/bge-small-en-v1.5` embeddings), completely dominating the Pareto frontier compared to all static temperature baselines.
- **The Static T=0.96 Baseline Control:** Adding the `Fixed T=0.96` condition proves that simply operating at EnTrance's mean temperature is not enough; the static 0.96 configuration lands lower in semantic continuity (0.5664) and lexical diversity (0.6319), highlighting the clear benefit of dynamic regulation.
- **Active Temperature Modulation:** Rather than holding a rigid value, the controller dynamically spans a wide operating range (**0.96 ± 0.58**) in response to live token entropy, optimizing generation quality on the fly.

## 🎯 Scope Limitations

EnTrance operates entirely via **local logit manipulation on token-by-token processing loops**.

- **Included:** Real-time logit observation, $O(1)$ streaming z-score statistical scaling, dynamic temperature selection, and per-step telemetry tracking.
- **Excluded:** This framework does **not** implement energy-based search graphs, beam search variations, or lookahead predictive branching thresholds.

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.
## 🙏 Acknowledgements

EnTrance is built on top of open-source inference tooling:

- [**llama.cpp**](https://github.com/ggml-org/llama.cpp) & [**llama-cpp-python**](https://github.com/abetlen/llama-cpp-python)
