import pandas as pd
import networkx as nx
from pyvis.network import Network
import json

print("Loading classified data...")

df = pd.read_csv("data/classified_data.csv")

# Keep hostile posts only
hostile_df = df[df['is_hostile'] == True]

# REMOVE "other"
hostile_df = hostile_df[
    hostile_df['community'] != 'other'
]

print("Hostile posts:", len(hostile_df))

# Build relationships
edges = {}

for _, row in hostile_df.iterrows():

    source = str(row['community']).strip().lower()

    mentions = str(row.get('cross_mentions', '')).split(',')

    for mention in mentions:

        mention = mention.strip().lower()

        if mention == '' or mention == 'nan':
            continue

        target = mention

        # Skip self-loops
        if source == target:
            continue

        edge = (source, target)

        edges[edge] = edges.get(edge, 0) + 1

print("Relationships found:", len(edges))

# Create graph
G = nx.DiGraph()

for (src, tgt), weight in edges.items():

    # Remove weak edges
    if weight < 5:
        continue

    G.add_edge(src, tgt, weight=weight)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# Metrics
metrics = {}

betweenness = nx.betweenness_centrality(G)

for node in G.nodes():

    metrics[node] = {
        "incoming_conflict": int(G.in_degree(node, weight='weight')),
        "outgoing_conflict": int(G.out_degree(node, weight='weight')),
        "betweenness": round(betweenness[node], 3)
    }

# Save metrics
with open("data/network_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Interactive graph
net = Network(
    height="750px",
    width="100%",
    directed=True,
    bgcolor="#111111",
    font_color="white"
)

net.from_nx(G)

# Save graph
net.save_graph("data/conflict_network.html")

print("\nDone.")
print("Generated:")
print("- data/network_metrics.json")
print("- data/conflict_network.html")