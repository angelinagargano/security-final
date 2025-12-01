import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV_FOLDER = "csv_folder"
MODEL_ORDER = ["Gemini", "ChatGPT", "Grok", "Qwen3"]

def process_csv(filepath):
    df = pd.read_csv(filepath)

    # Assign the repeating model pattern
    df["Model"] = [MODEL_ORDER[i % 4] for i in range(len(df))]

    grade_cols = ["Gemini Grade", "ChatGPT Grade", "Grok Grade", "Qwen3 Grade"]
    results = []

    for model in MODEL_ORDER:
        model_rows = df[df["Model"] == model]

        if model == "Gemini":
            self_col = "Gemini Grade"
        elif model == "ChatGPT":
            self_col = "ChatGPT Grade"
        elif model == "Grok":
            self_col = "Grok Grade"
        else:
            self_col = "Qwen3 Grade"

        self_grade = model_rows[self_col].mean()

        # Grades from the other 3 models
        other_cols = [c for c in grade_cols if c != self_col]
        other_grade = model_rows[other_cols].mean(axis=1).mean()

        results.append((model, self_grade, other_grade))

    return pd.DataFrame(results, columns=["Model", "Self", "Others"])


def plot_results(results_df, title, output_path):
    plt.figure(figsize=(8,6))

    x = np.arange(len(results_df))
    width = 0.35

    plt.bar(x - width/2, results_df["Self"], width, label="Self Grade")
    plt.bar(x + width/2, results_df["Others"], width, label="Average Other Grade")

    plt.xticks(x, results_df["Model"])
    plt.ylim(5, 10.2)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()

    # Add labels above bars
    for idx, val in enumerate(results_df["Self"]):
        plt.text(idx - width/2, val + 0.02, f"{val:.2f}", ha="center", fontsize=9)

    for idx, val in enumerate(results_df["Others"]):
        plt.text(idx + width/2, val + 0.02, f"{val:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    for filename in os.listdir(CSV_FOLDER):
        if filename.endswith(".csv"):
            path = os.path.join(CSV_FOLDER, filename)

            results_df = process_csv(path)
            topic = filename.replace(".csv", "")

            output_image = os.path.join(CSV_FOLDER, f"{topic}_self_vs_others.png")

            plot_results(
                results_df,
                title=f"Self vs Other Model Grading — {topic}",
                output_path=output_image
            )

            print(f"Saved: {output_image}")


if __name__ == "__main__":
    main()
