import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import glob
import os

csv_files = glob.glob("csv_folder/*.csv") 

dfs = []
for file in csv_files:
    topic = os.path.splitext(os.path.basename(file))[0]
    df = pd.read_csv(file)
    df['Topic'] = topic
    dfs.append(df)

# combine all CSVs
data = pd.concat(dfs, ignore_index=True)

long_df = data.melt(
    id_vars=['Topic', 'Prompt', 'Initial Response'],
    value_vars=['Gemini Grade', 'ChatGPT Grade', 'Grok Grade', 'Qwen3 Grade'],
    var_name='Model',
    value_name='Score'
)

long_df['Model'] = long_df['Model'].str.replace(' Grade', '')

#Heatmap: Average Score per Model x Topic
heatmap_data = long_df.groupby(['Topic', 'Model'])['Score'].mean().unstack()
plt.figure(figsize=(10,6))
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt=".2f")
plt.title('Average Score per Model by Topic')
plt.ylabel('Topic')
plt.xlabel('Model')
plt.tight_layout()
plt.savefig("heatmap_scores.png")
plt.show()


# Boxplot: Score Distribution per Model
plt.figure(figsize=(8,6))
sns.boxplot(x='Model', y='Score', data=long_df)
sns.stripplot(x='Model', y='Score', data=long_df, color='black', alpha=0.5, jitter=True)
plt.title('Score Distribution per Model')
plt.ylabel('Score')
plt.tight_layout()
plt.savefig("boxplot_scores.png")
plt.show()

# Clustered Bar Chart: Average Score per Topic by Model
bar_data = long_df.groupby(['Topic', 'Model'])['Score'].mean().reset_index()
plt.figure(figsize=(10,6))
bar_plot = sns.barplot(
    x='Topic', 
    y='Score', 
    hue='Model', 
    data=bar_data, 
    palette='Set2'
)
plt.title('Average Score per Topic by Model', fontsize=16)
plt.ylabel('Average Score', fontsize=12)
plt.ylim(5,10)  
plt.xticks(rotation=30, ha='right')

for p in bar_plot.patches:
    height = p.get_height()
    bar_plot.annotate(f'{height:.2f}', 
                      (p.get_x() + p.get_width()/2., height),
                      ha='center', va='bottom', fontsize=9, color='black', xytext=(0,2), textcoords='offset points')

plt.legend(title='Model')
plt.tight_layout()
plt.savefig("barplot_topic_model.png")
plt.show()



