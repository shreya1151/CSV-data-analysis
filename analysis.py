import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse


BASE_DIR = os.path.abspath(".")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

CSV_PATH = os.path.join(BASE_DIR, "sample_data.csv")
BAR_PATH = os.path.join(RESULTS_DIR, "bar_chart.png")
SCATTER_PATH = os.path.join(RESULTS_DIR, "scatter_plot.png")
HEATMAP_PATH = os.path.join(RESULTS_DIR, "heatmap.png")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "analysis_summary.txt")

parser = argparse.ArgumentParser(description="Analyze CSV Data")
parser.add_argument("--file", type=str, help="Path to your CSV file", default=CSV_PATH)
args = parser.parse_args()

if not os.path.exists(args.file):
    print("⚙️ No CSV found — creating sample dataset...")
    sample_data = {
        "id": [1,2,3,4,5,6,7,8,9,10],
        "age": [16,17,16,18,17,16,18,17,16,19],
        "hours_studied_per_week": [5,12,7,20,15,4,18,10,6,22],
        "exam_score": [55,78,60,92,85,50,88,73,58,95],
        "study_group": ["A","B","A","C","B","A","C","B","A","C"]
    }
    pd.DataFrame(sample_data).to_csv(CSV_PATH, index=False)
    print(f"✅ Sample CSV created: {CSV_PATH}")
    csv_file = CSV_PATH
else:
    csv_file = args.file
    print(f"📂 Using CSV file: {csv_file}")


df = pd.read_csv(csv_file)
print("\n📄 First 5 Rows:")
print(df.head())


print("\n📊 Summary Statistics:")
print(df.describe().round(2))

avg_score = df["exam_score"].mean()
avg_hours = df["hours_studied_per_week"].mean()
print(f"\nAverage Exam Score: {avg_score:.2f}")
print(f"Average Study Hours: {avg_hours:.2f}")
 
grouped = df.groupby("study_group")["exam_score"].mean().reset_index()
print("\nAverage Score by Study Group:")
print(grouped)


sns.set_theme(style="whitegrid", palette="pastel")
plt.figure(figsize=(6,4))
ax = sns.barplot(data=grouped, x="study_group", y="exam_score", hue="study_group", legend=False)
for index, value in enumerate(grouped["exam_score"]):
    plt.text(index, value + 0.5, f"{value:.1f}", ha='center', fontsize=9)
plt.title("Average Exam Score by Study Group", fontsize=12)
plt.xlabel("Study Group")
plt.ylabel("Average Exam Score")
plt.tight_layout()
plt.savefig(BAR_PATH)
plt.close()
print(f"📊 Bar Chart saved: {BAR_PATH}")


plt.figure(figsize=(6,4))
sns.scatterplot(data=df, x="hours_studied_per_week", y="exam_score", color="orange", s=70)
m, b = np.polyfit(df["hours_studied_per_week"], df["exam_score"], 1)
x_line = np.linspace(df["hours_studied_per_week"].min(), df["hours_studied_per_week"].max(), 100)
plt.plot(x_line, m*x_line + b, color="blue", linewidth=2)
plt.title("Hours Studied vs Exam Score", fontsize=12)
plt.xlabel("Hours Studied per Week")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.savefig(SCATTER_PATH)
plt.close()
print(f"📈 Scatter Plot saved: {SCATTER_PATH}")
print(f"Trend line: exam_score = {m:.2f} * hours + {b:.2f}")

corr = df[["age", "hours_studied_per_week", "exam_score"]].corr()
plt.figure(figsize=(5,4))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(HEATMAP_PATH)
plt.close()
print(f"🌡 Heatmap saved: {HEATMAP_PATH}")

print("\n🔍 Insights:")
insights = []
if m > 0:
    insights.append("Students who study more hours tend to score higher.")
else:
    insights.append("No strong positive relationship between study hours and exam scores.")

strong_corr = corr["exam_score"].drop("exam_score").idxmax()
corr_value = corr["exam_score"].drop("exam_score").max()
insights.append(f"The strongest correlation with exam score is '{strong_corr}' ({corr_value:.2f}).")

top_group = grouped.loc[grouped["exam_score"].idxmax()]
insights.append(f"Study Group {top_group['study_group']} performed the best with an average score of {top_group['exam_score']:.2f}.")

for line in insights:
    print("→", line)

with open(SUMMARY_PATH, "w") as f:
    f.write("CSV Data Analysis Summary\n")
    f.write("==========================\n\n")
    f.write(f"Total Rows: {df.shape[0]}\n")
    f.write(f"Average Exam Score: {avg_score:.2f}\n")
    f.write(f"Average Study Hours: {avg_hours:.2f}\n\n")
    f.write("Average Exam Score by Group:\n")
    for _, row in grouped.iterrows():
        f.write(f"  Group {row['study_group']}: {row['exam_score']:.2f}\n")
    f.write("\nTrend Line:\n")
    f.write(f"  exam_score = {m:.2f} * hours + {b:.2f}\n\n")
    f.write("Correlation Matrix:\n")
    f.write(corr.to_string())
    f.write("\n\nKey Insights:\n")
    for line in insights:
        f.write(f"  - {line}\n")

print(f"\n📝 Summary saved to: {SUMMARY_PATH}")
print("\n✅ Analysis Complete! Check the 'results' folder for outputs.")
