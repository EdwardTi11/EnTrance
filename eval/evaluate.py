import os
import re
import random
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama

# Import EnTrance components
from model_design.engine import generate_text
from model_design.adaptive_control import DecoderController

# --- Configuration ---
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join("models", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))
NUM_PROMPTS = 50
DATASET_SEED = 42
SEEDS = [42, 43, 44]  # 3 generation seeds per prompt (150 generations per condition)
MAX_TOKENS = 1024

CONDITIONS = {
    "Fixed T=0.5": {"mode": "fixed", "temperature": 0.5},
    "Fixed T=0.8": {"mode": "fixed", "temperature": 0.8},
    "Fixed T=1.1": {"mode": "fixed", "temperature": 1.1},
    "EnTrance": {"mode": "adaptive", "temperature": 0.8},  # Base temp for adaptive scaling
}

def clean_prompt(prompt_text: str) -> str:
    """Removes [WP], [EU], and other common WritingPrompts tags uniformly."""
    cleaned = re.sub(r'\[(WP|EU|IP|OT|CC|EU/WP)\]', '', prompt_text, flags=re.IGNORECASE)
    return cleaned.strip()

def split_into_sentences(text: str):
    """Splits text into sentences using simple regex to avoid heavy NLTK dependencies."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip().split()) > 3]

def compute_cross_run_diversity(stories):
    """
    Computes 1 - mean pairwise TF-IDF cosine similarity across 3 stories for a single prompt.
    """
    if len(stories) < 2:
        return 0.0
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(stories)
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Extract upper triangle excluding diagonal
    pairs = []
    n = len(stories)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append(sim_matrix[i, j])
            
    mean_sim = np.mean(pairs) if pairs else 0.0
    return float(1.0 - mean_sim)

def compute_local_continuity(story):
    """
    Computes mean adjacent-sentence TF-IDF cosine similarity within a story.
    """
    sentences = split_into_sentences(story)
    if len(sentences) < 2:
        return 0.0
    
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        # Fallback if vocabulary is empty after stopword removal
        return 0.0
        
    similarities = []
    for i in range(len(sentences) - 1):
        sim = cosine_similarity(tfidf_matrix.getrow(i), tfidf_matrix.getrow(i + 1))[0, 0]
        similarities.append(sim)
        
    return float(np.mean(similarities)) if similarities else 0.0

def main():
    print(f"Loading model from {MODEL_PATH}...")
    cpu_count = os.cpu_count() or 4
    model = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_threads=(cpu_count // 2),
        verbose=False,
        logits_all=False
    )

    print("Loading euclaise/writingprompts dataset...")
    dataset = load_dataset("euclaise/writingprompts", split="test")
    
    # Sample prompts with fixed seed
    random.seed(DATASET_SEED)
    indices = random.sample(range(len(dataset)), NUM_PROMPTS)
    prompts = [clean_prompt(dataset[i]["prompt"]) for i in indices]

    results = {cond: {"diversity": [], "continuity": [], "temps": []} for cond in CONDITIONS}

    os.makedirs("eval", exist_ok=True)

    print(f"\nStarting evaluation across {NUM_PROMPTS} prompts × {len(SEEDS)} seeds × {len(CONDITIONS)} conditions ({NUM_PROMPTS * len(SEEDS) * len(CONDITIONS)} total generations)...")

    for p_idx, prompt in enumerate(prompts):
        print(f"\n--- Prompt {p_idx + 1}/{NUM_PROMPTS} ---")
        
        for cond_name, cfg in CONDITIONS.items():
            story_group = []
            cond_temps = []
            
            for seed in SEEDS:
                decoder_controller = DecoderController() if cfg["mode"] == "adaptive" else None
                
                # If fixed, override initial temperature behavior if needed via engine parameters
                # Assuming generate_text accepts temperature or uses controller defaults
                text, trace = generate_text(
                    model=model,
                    prompt=prompt,
                    seed=seed,
                    max_tokens=MAX_TOKENS,
                    temperature=cfg["temperature"],
                    decoder_controller=decoder_controller,
                )
                
                story_group.append(text)
                
                # Collect temperature trace if available
                step_trace = trace.get("step_trace", []) if isinstance(trace, dict) else []
                if step_trace:
                    cond_temps.extend([step.get("temperature_used", cfg["temperature"]) for step in step_trace])
                else:
                    cond_temps.append(cfg["temperature"])

            # 1. Cross-Run Lexical Diversity for this prompt
            div = compute_cross_run_diversity(story_group)
            results[cond_name]["diversity"].append(div)

            # 2. Local Lexical Continuity averaged across the 3 generated stories
            cont = np.mean([compute_local_continuity(s) for s in story_group])
            results[cond_name]["continuity"].append(cont)
            
            results[cond_name]["temps"].extend(cond_temps)
            
            print(f"[{cond_name}] Diversity: {div:.4f} | Continuity: {cont:.4f}")

    # --- Aggregation & Summary Generation ---
    summary_lines = [
        "# EnTrance Evaluation Summary",
        "",
        "| Condition | Cross-Run Lexical Diversity (↑) | Local Lexical Continuity (↑) | Mean Temperature ± SD |",
        "| :--- | :---: | :---: | :---: |"
    ]

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {"Fixed T=0.5": "#1f77b4", "Fixed T=0.8": "#ff7f0e", "Fixed T=1.1": "#2ca02c", "EnTrance": "#d62728"}
    markers = {"Fixed T=0.5": "o", "Fixed T=0.8": "s", "Fixed T=1.1": "^", "EnTrance": "*"}

    for cond_name in CONDITIONS:
        mean_div = np.mean(results[cond_name]["diversity"])
        mean_cont = np.mean(results[cond_name]["continuity"])
        mean_temp = np.mean(results[cond_name]["temps"])
        std_temp = np.std(results[cond_name]["temps"])
        
        summary_lines.append(
            f"| {cond_name} | {mean_div:.4f} | {mean_cont:.4f} | {mean_temp:.2f} ± {std_temp:.2f} |"
        )
        
        ax.scatter(mean_div, mean_cont, label=cond_name, color=colors[cond_name], marker=markers[cond_name], s=120, zorder=3)

    summary_content = "\n".join(summary_lines)
    with open("eval/summary.md", "w") as f:
        f.write(summary_content)

    print("\nSaved summary to eval/summary.md")

    # Plot Pareto Frontier
    ax.set_title("EnTrance Pareto Frontier: Diversity vs. Continuity", fontsize=12, fontweight='bold')
    ax.set_xlabel("Cross-Run Lexical Diversity (1 - Cosine Sim) [Higher = More Diverse]", fontsize=10)
    ax.set_ylabel("Local Lexical Continuity (Adjacent Sentence Sim) [Higher = Smoother]", fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    plt.savefig("eval/pareto_plot.png", dpi=300)
    print("Saved Pareto plot to eval/pareto_plot.png")

if __name__ == "__main__":
    main()