import os
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt



base_dir = r"C:\Users\HP\Desktop\ws\484\project\facebook"  
ego_id = "0" # i choose to analyse 0's network

edges_path     = os.path.join(base_dir, f"{ego_id}.edges")
feat_path      = os.path.join(base_dir, f"{ego_id}.feat")
featnames_path = os.path.join(base_dir, f"{ego_id}.featnames")
egofeat_path   = os.path.join(base_dir, f"{ego_id}.egofeat")

# outputs
output_dir = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(output_dir, exist_ok=True)

# intel

# edges
edges = pd.read_csv(edges_path, sep=" ", header=None, names=["u", "v"])
print("Original edges shape:", edges.shape)

# Remove self loops
edges_clean = edges[edges["u"] != edges["v"]].copy()


# Remove negative node IDs (defensive cleaning)
edges_clean = edges_clean[(edges_clean["u"] >= 0) & (edges_clean["v"] >= 0)].copy()

# Normalize edges for undirected graph
edges_clean[["u", "v"]] = edges_clean[["u", "v"]].apply(
    lambda row: pd.Series(sorted(row.values)), axis=1
)

# Remove duplicates
edges_clean = edges_clean.drop_duplicates().reset_index(drop=True)

print("Clean edges shape:", edges_clean.shape)

# featnames
with open(featnames_path, "r") as f:
    featnames_raw = [line.strip() for line in f.readlines()]

featnames = {}
for line in featnames_raw:
    idx_str, name = line.split(" ", 1)
    featnames[int(idx_str)] = name

print("Number of features:", len(featnames))

# feat
feat = pd.read_csv(feat_path, sep=" ", header=None)

feat_nodes  = feat.iloc[:, 0].astype(int)
feat_values = feat.iloc[:, 1:].copy()

# Filter negative node IDs in features
valid_feat_mask = feat_nodes >= 0
feat_nodes = feat_nodes[valid_feat_mask]
feat_values = feat_values.loc[valid_feat_mask].reset_index(drop=True)

print("Feature matrix shape:", feat_values.shape)

# enforce 0/1
feat_values = feat_values.clip(lower=0, upper=1)
unique_vals = set(np.unique(feat_values.values))
assert unique_vals.issubset({0, 1}), f"Features not binary after cleaning: {sorted(unique_vals)}"

# ego feat
egofeat = pd.read_csv(egofeat_path, sep=" ", header=None)
print("ego feature vector shape:", egofeat.shape)

# build note-feat table
feature_cols = [featnames[i] for i in range(feat_values.shape[1])]
nodes_df = pd.DataFrame(feat_values.values, columns=feature_cols)
nodes_df.insert(0, "node_id", feat_nodes.values)

# Clean column names by stripping spaces
nodes_df.columns = nodes_df.columns.str.strip()

print("node-feature table shape:", nodes_df.shape)

# degree per node
deg_counts = pd.concat([edges_clean["u"], edges_clean["v"]]).value_counts()
deg_df = deg_counts.rename("degree").reset_index().rename(columns={"index": "node_id"})

nodes_with_deg = nodes_df.merge(deg_df, on="node_id", how="left")
nodes_with_deg["degree"] = nodes_with_deg["degree"].fillna(0).astype(int)

# networkx graph
G = nx.Graph()
G.add_edges_from(edges_clean[["u", "v"]].values)

print("Graph stats:")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# degree centrality
degree_centrality = nx.degree_centrality(G)

# eigenvector centrality and pagerank 
try:
    eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=2000, tol=1e-06)
except nx.PowerIterationFailedConvergence:
    print("Eigenvector centrality did not converge; using numpy-based fallback.")
    eigenvector_centrality = nx.eigenvector_centrality_numpy(G)

pagerank = nx.pagerank(G, alpha=0.85)
nodes_with_deg["degree_centrality"] = nodes_with_deg["node_id"].map(degree_centrality)
nodes_with_deg["eigenvector_centrality"] = nodes_with_deg["node_id"].map(eigenvector_centrality)
nodes_with_deg["pagerank"] = nodes_with_deg["node_id"].map(pagerank)

# find best education feature
education_features = [col for col in nodes_df.columns if col.startswith("education")]
education_counts = {  #count how many users have value 1 for each education feature
    feature: nodes_df[feature].sum()
    for feature in education_features
}

#Sort features by number of 1s (descending)
sorted_education = sorted(education_counts.items(), key=lambda x: x[1], reverse=True)

# Pick the best one (most users with 1)
best_feature, best_count = sorted_education[0]
feature_col = best_feature # should be feature 53

print("Using education feature:", feature_col)

# degree centrality comparison
group_stats = nodes_with_deg.groupby(feature_col)["degree_centrality"].agg(
    ["count", "mean", "std"] # count=num of nodes, mean=avg centrality, std=standard deviation
)

print("\nDegree Centrality by Education Feature")
print(group_stats)

print("\nEigenvector Centrality by Education Feature")
eig_stats = nodes_with_deg.groupby(feature_col)["eigenvector_centrality"].agg(["count","mean","std"])
print(eig_stats)

print("\nPageRank by Education Feature")
pr_stats = nodes_with_deg.groupby(feature_col)["pagerank"].agg(["count","mean","std"])
print(pr_stats)

# homophily assortativity and mixing matrix as shown front 

feat_map = nodes_with_deg.set_index("node_id")[feature_col].to_dict() # Map: node_id -> feature value

nx.set_node_attributes(G, feat_map, "edu_feature") # Assign attribute to graph nodes

assort = nx.attribute_assortativity_coefficient(G, "edu_feature")
print(f"\nAssortativity coefficient (homophily): {assort:.4f}")

mix_matrix = nx.attribute_mixing_matrix(G, "edu_feature", normalized=True)

print("Attribute Mixing Matrix (normalized):")
print(mix_matrix)

#Visualizations

# Degree distribution
plt.figure()
plt.hist(nodes_with_deg["degree"], bins=30)
plt.xlabel("Degree")
plt.ylabel("Count")
plt.title("Degree Distribution")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "degree_distribution.png"), dpi=200)
plt.close()

# Centrality distributions by education feature (boxplots)
for col, title in [
    ("degree_centrality", "Degree Centrality"),
    ("eigenvector_centrality", "Eigenvector Centrality"),
    ("pagerank", "PageRank"),
]:
    plt.figure()
    data0 = nodes_with_deg.loc[nodes_with_deg[feature_col] == 0, col].dropna()
    data1 = nodes_with_deg.loc[nodes_with_deg[feature_col] == 1, col].dropna()
    plt.boxplot([data0.values, data1.values], tick_labels=["edu=0", "edu=1"])
    plt.ylabel(col)
    plt.title(f"{title} by Education Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{col}_by_education.png"), dpi=200)
    plt.close()

# Network visualization colored by education feature
plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=42)
node_colors = [G.nodes[n].get("edu_feature", 0) for n in G.nodes()]
nx.draw_networkx_edges(G, pos, alpha=0.15, width=0.5)
nx.draw_networkx_nodes(G, pos, node_size=20, node_color=node_colors)
plt.title("Network Colored by Education Feature")
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "network_colored_by_education.png"), dpi=200)
plt.close()

# Mixing matrix heatmap (2x2)
plt.figure()
plt.imshow(mix_matrix, aspect="equal")
plt.colorbar(label="Proportion")
plt.xticks([0, 1], ["0", "1"])
plt.yticks([0, 1], ["0", "1"])
plt.xlabel("Neighbor edu_feature")
plt.ylabel("Node edu_feature")
plt.title("Normalized Mixing Matrix")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "mixing_matrix_heatmap.png"), dpi=200)
plt.close()

# Permutation test (attribute shuffle baseline)
print("\nRunning permutation test for assortativity")
rng = np.random.default_rng(42)
nodes_list = list(G.nodes())
orig_vals = np.array([G.nodes[n].get("edu_feature", 0) for n in nodes_list], dtype=int)

n_perm = 1000
null_assorts = np.empty(n_perm, dtype=float)

for i in range(n_perm):
    shuffled = orig_vals.copy()
    rng.shuffle(shuffled)
    nx.set_node_attributes(G, {n: int(v) for n, v in zip(nodes_list, shuffled)}, "edu_feature")
    null_assorts[i] = nx.attribute_assortativity_coefficient(G, "edu_feature")

# restore original attributes
nx.set_node_attributes(G, {n: int(v) for n, v in zip(nodes_list, orig_vals)}, "edu_feature")

real_assort = assort
posi = (np.sum(null_assorts >= real_assort) + 1) / (n_perm + 1)

print(f"Permutation test p-value (one-sided, >= real): {posi:.4f}")

plt.figure()
plt.hist(null_assorts, bins=40)
plt.axvline(real_assort, linewidth=2)
plt.xlabel("Assortativity (shuffled)")
plt.ylabel("Count")
plt.title("Null Distribution of Assortativity (Permutation Test)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "assortativity_permutation_test.png"), dpi=200)
plt.close()

print(f"\nSaved Phase B plots to: {output_dir}")

