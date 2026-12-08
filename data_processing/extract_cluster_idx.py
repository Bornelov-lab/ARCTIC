import pandas as pd

df = pd.read_csv("./ncbi_dataset/data/orthologue_labels.tsv", sep="\t", header=None, names=["cluster_rep", "gene_id"])

rep_to_cluster_id = {rep: idx for idx, rep in enumerate(df['cluster_rep'].unique())}

df['orth_id'] = df['cluster_rep'].map(rep_to_cluster_id)

df = df[['gene_id', 'orth_id']]

df.to_csv("./data/eukaryotes/orthologue_labels.csv", index=False)
