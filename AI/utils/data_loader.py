#utils/data_loader.py
import pickle
import pandas as pd
import numpy as np
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

def load_clustering_results(filepath: str = "data/market_regimes_fcm.pkl") -> Dict[str, Any]:
    """
    Load clustering results and ensure all arrays are NumPy arrays
    """
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        # Convert key arrays to NumPy arrays
        data['cluster_assignments'] = np.array(data.get('cluster_assignments', []))
        data['confidence_scores'] = np.array(data.get('confidence_scores', []))
        if 'membership_probs' in data:
            data['membership_probs'] = np.array(data['membership_probs'])
        if 'latent_space' in data:
            data['latent_space'] = np.array(data['latent_space'])
        if 'latent_pca' in data:
            data['latent_pca'] = np.array(data['latent_pca'])

        # Convert sequence_info to DataFrame
        if isinstance(data.get('sequence_info'), list):
            data['sequence_info'] = pd.DataFrame(data['sequence_info'])

        return data
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading pickle: {e}")
        raise
def get_ticker_sequences(data: Dict[str, Any], ticker: str) -> pd.DataFrame:
    """
    Return sequences for a specific ticker with cluster and confidence info
    """
    seq_df = pd.DataFrame(data["sequence_info"])

    mask = seq_df["ticker"] == ticker
    seq_df = seq_df[mask].copy()

    if len(seq_df) == 0:
        return seq_df

    seq_df["cluster"] = data["cluster_assignments"][seq_df.index]
    seq_df["confidence"] = data["confidence_scores"][seq_df.index]

    return seq_df
def get_sequence_data(data: Dict[str, Any], sequence_id: int) -> Dict[str, Any]:
    """
    Return detailed data for a single sequence
    """
    seq_info = data["sequence_info"][sequence_id]

    return {
        "sequence_id": sequence_id,
        "ticker": seq_info["ticker"],
        "start_date": seq_info["start_date"],
        "end_date": seq_info["end_date"],
        "cluster": int(data["cluster_assignments"][sequence_id]),
        "confidence": float(data["confidence_scores"][sequence_id]),
        "membership_probs": data["membership_probs"][sequence_id].tolist()
    }