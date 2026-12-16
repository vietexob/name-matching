import time
import warnings
from typing import Any, Dict, List, Tuple

import faiss
import igraph as ig
import leidenalg as la
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import structlog
from all_minilm_l6_v2 import get_model_path
from pyvis.network import Network
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import read_config
from log.logging import configure_structlog
from utils.cli import basic_argparser
from utils.utils import (
    eval_er_pairwise,
    get_clean_names,
    get_idf_vectors,
    plot_cluster_distribution,
    preprocess_names,
    process_df_names,
)

config = read_config()

# Suppress warnings
warnings.filterwarnings("ignore")


def get_name_embeddings(
    model_path: str, names: List[str], idf: Dict[str, float], logger: Any
) -> np.array:
    """
    Compute the (un-normalized) IDF-weighted mean embedding vector for all names in the corpus.
    """

    # Load the embedding model from local (downloaded)
    model = SentenceTransformer(model_path)

    # Encode every unique token once
    all_tok_set = sorted({tok for name in names for tok in name.split()})
    token_to_idx = {tok: i for i, tok in enumerate(all_tok_set)}
    token_vecs = model.encode(
        all_tok_set, show_progress_bar=False, convert_to_numpy=True
    )
    logger.info(
        "TOKEN_VEC_EMBEDDINGS", emb="token_vecs", shape=token_vecs.shape
    )  # (vocab_size, embed_dim)

    # Build IDF-weighted mean vector per name
    all_name_vecs = []
    for name in tqdm(names):
        tokens = name.split()
        idxs = [token_to_idx[tok] for tok in tokens]
        weights = np.array([idf[tok] for tok in tokens], dtype=np.float32)
        emb_vec = token_vecs[idxs]  # the unweighted embedding vector
        weighted_mean = (emb_vec * weights[:, None]).sum(
            0
        ) / weights.sum()  # the weighted mean vector
        all_name_vecs.append(weighted_mean)

    all_name_vecs = np.array(all_name_vecs, dtype=np.float32)
    return all_name_vecs


def find_similar_pairs(
    n_neighbors: int, all_name_vecs: np.array, threshold: float
) -> List[Tuple[int, int]]:
    """
    Use approximate k-NN to find all similar pairs of names in the corpus.
    """

    similar_pairs = []
    index = faiss.IndexFlatIP(all_name_vecs.shape[1])
    index.add(all_name_vecs)
    k = min(n_neighbors + 1, all_name_vecs.shape[0])
    sims, idxs = index.search(all_name_vecs, k)

    seen = set()
    for local_i, (row_sims, row_idxs) in enumerate(zip(sims, idxs)):
        for sim, local_j in zip(row_sims, row_idxs):
            if local_j == local_i or local_j < 0 or sim < threshold:
                continue

            pair = tuple(sorted((local_i, local_j)))
            if pair not in seen:
                seen.add(pair)
                similar_pairs.append(pair)

    return similar_pairs


def find_communities(
    use_louvain: bool, resolution: float, G: nx.Graph, logger: Any
) -> list[set]:
    """
    Detect communities in the graph using either Louvain or Leiden method.
    """

    if use_louvain:
        # Use Louvain method
        logger.info("USING_LOUVAIN_METHOD")
        communities = list(nx.community.louvain_communities(G, resolution, seed=42))
    else:
        # Use Leiden method
        logger.info("USING_LEIDEN_METHOD")
        # Convert NetworkX graph to iGraph. This transfers the edges and nodes to the format Leiden expects
        ig_graph = ig.Graph.from_networkx(G)

        # Run the Leiden algorithm
        partition = la.find_partition(
            ig_graph,
            la.RBConfigurationVertexPartition,
            resolution_parameter=resolution,
            seed=42,
        )

        # Convert results back into the same format as Louvain
        # Each item in the list will be a set of nodes belonging to a community
        communities = [set(ig_graph.vs[indices]["_nx_name"]) for indices in partition]

    return communities


def visualize_communities(
    components: list[set],
    communities: list[set],
    G: nx.Graph,
    filename_graph: str,
    logger: Any,
) -> None:
    """
    Visualize the network, connected components and communities using PyVis.
    """

    # Map node -> community ID
    node_to_comm = {node: i for i, comm in enumerate(communities) for node in comm}
    # Create a color palette based on the number of communities
    cmap = plt.get_cmap(
        "rainbow", len(communities)
    )  # can try palettes such as 'rainbow', 'turbo' or 'gnuplot'

    # Generate a unique hex color for each community
    contrast_colors = [mcolors.to_hex(cmap(i)) for i in range(len(communities))]
    # Neutral color for connected component that is itself a community
    neutral_style = {"background": "#e0e7ff", "border": "#6366f1"}

    # Visualize the graph
    # Remove singletons (nodes with degree 0) so the visualization stays clean
    isolates = list(nx.isolates(G))
    G_vis = G.copy()  # graph to be visualized
    G_vis.remove_nodes_from(isolates)  # remove all singletons
    logger.info("NUM_SINGLETONS_REMOVED", num=len(isolates))

    # Create a PyVis network
    network = Network(
        width="100%",
        height="100vh",
        notebook=True,
        bgcolor="#f8fafc",
        font_color="#1e293b",
    )
    network.from_nx(G_vis)

    # Update nodes with community colors
    for node in tqdm(network.nodes):
        node_id = node["id"]

        # Find which component this node belongs to
        current_comp = next(comp for comp in components if node_id in comp)

        # Get unique communities inside THIS component
        comms_in_comp = set(node_to_comm[n] for n in current_comp)

        if len(comms_in_comp) > 1:
            # Use contrastive community colors for fragmented component
            comm_id = node_to_comm[node_id]
            bg_color = contrast_colors[comm_id % len(contrast_colors)]
            border_color = "#1e293b"
        else:
            # Simple island. Use neutral theme
            bg_color = neutral_style["background"]
            border_color = neutral_style["border"]

        node["color"] = {
            "background": bg_color,
            "border": border_color,
            "highlight": {"background": "#ffffff", "border": border_color},
        }
        node["font"] = {"size": 14, "color": "#1e293b"}
        node["shape"] = "dot"
        node["size"] = 20

    # Save and display the network
    network.show_buttons(filter_=["physics"])
    network.show(filename_graph)
    logger.info("SAVED_GRAPH_VISUALIZATION_TO", path=filename_graph)


def get_name_mapping(G: nx.Graph, communities: list[set]) -> Dict[str, str]:
    """
    Map each node (name) in each community (component) to a representative (canonical) name.
    """

    mapping = {}
    for community in tqdm(communities):
        # Identify the representative node to be the one with the highest degree centrality
        # Create a subgraph of just this community to calculate internal importance
        subgraph = G.subgraph(community)

        # Calculate degree (number of connections) for each node in the community
        degrees = dict(subgraph.degree())

        # Find the node with the highest degree
        # Tie-break: if degrees are equal, pick the longest string name
        representative = max(community, key=lambda node: (degrees[node], len(node)))

        for member_name in community:
            mapping[member_name] = representative

    return mapping


def main():
    """Run predict model script"""
    parser = basic_argparser()
    parser.description = "Inference Pipeline for Entity Resolution"
    parser.allow_abbrev = True
    optional = parser.add_argument_group("Optional arguments")
    optional.add_argument(
        "--thresh",
        help="Threshold for cosine similarity",
        default=0.85,
        required=False,
        type=float,
    )
    optional.add_argument(
        "--k-neighbors",
        help="Number of nearest neighbors in k-NN",
        default=50,
        required=False,
        type=int,
    )
    optional.add_argument(
        "--resolution",
        help="Resolution for community detection",
        default=15,
        required=False,
        type=float,
    )
    optional.add_argument(
        "--use-louvain",
        help="Use Louvain or Leiden method for community detection",
        default=False,
        required=False,
        action="store_true",
    )
    optional.add_argument(
        "--is-prod",
        help="Use production txn or synthetic data",
        default=False,
        required=False,
        action="store_true",
    )
    optional.add_argument(
        "--frac",
        help="Sample fraction of the synthetic names",
        default=0.25,
        required=False,
        type=float,
    )

    args = parser.parse_args()
    configure_structlog(args.silent)
    logger = structlog.get_logger()
    logger.info("PREDICT_MODEL_RUN_SCRIPT", **vars(args))

    # Start clocking the time
    start_time = time.time()
    logger.info("INFERENCE_PIPELINE_FOR_ENTITY_RESOLUTION")

    # Load the filenames
    filename_txn_data = config["DATAPATH.RAW"]["PROD_TXN_DATA"]
    filename_synth_names = config["DATAPATH.RAW"]["SYNTH_NAMES"]
    filename_network_graphml = config["MODELPATH"]["FILENAME_NETWORK_GRAPHML"]
    filename_ent_res_graph = config["FIGUREPATH"]["FILENAME_ENT_RES_GRAPH"]
    filename_confusion_matrix = config["FIGUREPATH"]["FIGURE_CONFUSION_MATRIX"]
    filename_cluster_distribution = config["FIGUREPATH"]["FIGURE_CLUSTER_DISTRIBUTION"]
    filename_canonical_names = config["DATAPATH.PROCESSED"]["FILENAME_NAMES_CANONICAL"]
    # model_sentence_transformers = config["MODELPATH"]["MODEL_SENTENCE_TRANSFORMERS"]

    # Load the variable names
    std_name_col = config["DATA.COLUMNS"]["STD_NAME_COL"]
    full_name_col = config["DATA.COLUMNS"]["FULL_NAME_COL"]
    canonical_name_col = config["DATA.COLUMNS"]["CANONICAL_NAME_COL"]
    ground_truth_col = config["DATA.COLUMNS"]["GROUND_TRUTH_COL"]
    predicted_col = config["DATA.COLUMNS"]["PREDICTED_COL"]

    if args.is_prod:
        # Load the raw txn data (production)
        logger.info("USING_PRODUCTION_TXNS")
        logger.info("LOADING_TXN_DATA", path=filename_txn_data)
        df_txn = pd.read_csv(filename_txn_data)
        logger.info("TXN_DF", df="df_txn", shape=df_txn.shape)

        # Preprocess the names (for clustering)
        df_processed = process_df_names(
            # full_name_col="counterparty_name",
            full_name_col="counterparty_bank_nm",
            std_name_col=std_name_col,
            df_names=df_txn,
        )
        logger.info("PROCESSED_DF", df="df_processed", shape=df_processed.shape)

        # Preprocess the names (for mapping to original txns)
        # std_names = preprocess_names(df_txn["counterparty_name"].tolist())
        std_names = preprocess_names(df_txn["counterparty_bank_nm"].tolist())
        df_txn[std_name_col] = std_names

        # Remove rows with empty names post-processing
        df_txn = df_txn[df_txn[std_name_col] != ""]
        logger.info("TXN_DF", df="df_txn", shape=df_txn.shape)

        all_names = df_processed[std_name_col].tolist()
        clean_names = get_clean_names(all_names)
        assert len(all_names) == len(clean_names)
    else:
        # Load the synthetic name data
        logger.info("USING_SYNTHETIC_DATA")
        logger.info("LOADING_SYNTHETIC_NAMES_DATA", path=filename_synth_names)
        df_names = pd.read_csv(filename_synth_names)

        # Sample a fraction of the synthetic data
        df_names = df_names.sample(frac=args.frac, ignore_index=True)
        logger.info("SYNTH_NAME_DF", df="df_names", shape=df_names.shape)

        df_processed = process_df_names(
            full_name_col="ALIAS", std_name_col=std_name_col, df_names=df_names
        )
        logger.info("PROCESSED_DF", df="df_processed", shape=df_processed.shape)

        all_names = df_processed[std_name_col].tolist()
        clean_names = all_names

    # Compute IDF weights over the (standardized) corpus
    idf = get_idf_vectors(clean_names)

    # Encode names with IDF-weighted token pooling
    model_path = str(get_model_path())
    logger.info("LOADING_MODEL_SENTENCE_TRANSFORMERS", model_path=model_path)
    all_name_vecs = get_name_embeddings(model_path, clean_names, idf, logger)

    # [Required] Use FAISS's highly optimized L2-normalization -> Cosine similarity via dot product
    faiss.normalize_L2(all_name_vecs)
    logger.info(
        "WEIGHTED_NAME_EMBEDDINGS", emb="all_name_vecs", shape=all_name_vecs.shape
    )

    # Perform k-NN (with similarity threshold) using FAISS similarity search
    similar_pairs = find_similar_pairs(args.k_neighbors, all_name_vecs, args.thresh)
    logger.info("NUM_SIMILAR_PAIRS", num=len(similar_pairs))
    # All similar pairs become edges in the graph
    edges = [(clean_names[u], clean_names[v]) for u, v in similar_pairs]

    # Create the graph object and add the edges
    G = nx.Graph()
    G.add_nodes_from(clean_names)
    G.add_edges_from(edges)
    logger.info(
        "NAME_GRAPH_CREATED",
        num_nodes=G.number_of_nodes(),
        num_edges=G.number_of_edges(),
    )

    # Export to a GraphML file for visualization
    nx.write_gexf(G, filename_network_graphml)
    logger.info("SAVED_GRAPH_TO", path=filename_network_graphml)

    # Detect connected components
    components = list(nx.connected_components(G))

    # Run community detection algorithm
    communities = find_communities(args.use_louvain, args.resolution, G, logger)
    logger.info("NUM_CONNECTED_COMPONENTS", num=len(components))
    logger.info("NUM_COMMUNITIES_DETECTED", num=len(communities))

    # Visualize the network and communities
    visualize_communities(components, communities, G, filename_ent_res_graph, logger)

    # Build the output mapping based on community clusters
    mapping = get_name_mapping(G, communities)

    if args.is_prod:
        # Create the canonical name column in the original txn dataframe
        # Use .get(name, name) as a fallback in case a name wasn't in the graph (because it's a singleton)
        df_txn[canonical_name_col] = df_txn[std_name_col].map(
            lambda x: mapping.get(x, x)
        )
        logger.info("TXN_DF", df="df_txn", shape=df_txn.shape)

        # Save file to disk
        # df_txn.to_excel(filename_canonical_names, index=False)
        df_txn.to_csv(filename_canonical_names, index=False)
        logger.info("SAVED_OUTPUT_TO", df="df_txn", path=filename_canonical_names)
    else:
        df_processed[canonical_name_col] = df_processed[std_name_col].map(
            lambda x: mapping.get(x, x)
        )
        logger.info("PROCESSED_DF", df="df_processed", shape=df_processed.shape)

        # Eval the mappings
        # Plot the cluster distribution
        plot_cluster_distribution(
            df_processed,
            full_name_col,
            canonical_name_col,
            filename_out=filename_cluster_distribution,
        )
        logger.info("FIGURE_SAVED_TO", path=filename_cluster_distribution)

        # Prepare data (mapping names to integer IDs)
        df_processed[ground_truth_col] = (
            df_processed[full_name_col].astype("category").cat.codes
        )
        df_processed[predicted_col] = (
            df_processed[canonical_name_col].astype("category").cat.codes
        )

        # Execute evaluation
        results = eval_er_pairwise(
            df_processed[ground_truth_col],
            df_processed[predicted_col],
            filename_out=filename_confusion_matrix,
        )
        logger.info("FIGURE_SAVED_TO", path=filename_confusion_matrix)

        # Extract the metrics
        pairwise_precision = results["Pairwise Precision"]
        pairwise_recall = results["Pairwise Recall"]
        pairwise_f1_score = results["Pairwise F1-score"]
        ari = results["Adjusted Rand Index"]
        nmi = results["Normalized Mutual Info"]
        homogeneity = results["Homogeneity"]
        completeness = results["Completeness"]
        v_measure = results["V-measure"]

        logger.info(
            "PAIRWISE_PRECISION",
            # dict="results",
            precision=f"{round(pairwise_precision * 100, 2)}%",
        )
        logger.info(
            "PAIRWISE_RECALL",
            # dict="results",
            recall=f"{round(pairwise_recall * 100, 2)}%",
        )
        logger.info(
            "PAIRWISE_F1_SCORE",
            # dict="results",
            f1_score=f"{round(pairwise_f1_score * 100, 2)}%",
        )
        logger.info("ADJUSTED_RAND_INDEX", ari=f"{round(ari, 4)}")
        logger.info("NORMALIZED_MUTUAL_INFO", nmi=f"{round(nmi, 4)}")
        logger.info("HOMOGENEITY_SCORE", homogeneity=f"{round(homogeneity, 4)}")
        logger.info("COMPLETENESS_SCORE", completeness=f"{round(completeness, 4)}")
        logger.info("V_MEASURE_SCORE", v_measure=f"{round(v_measure, 4)}")

    # Compute the time elapsed
    end_time = time.time()
    time_taken = float(end_time - start_time) / 60
    logger.info("TOTAL_RUNTIME", time_taken=round(time_taken, 4), unit="minutes")


if __name__ == "__main__":
    main()
