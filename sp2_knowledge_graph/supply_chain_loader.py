"""
SP2 — Supply Chain CSV Loader
================================
Loads the DataCo Supply Chain CSV into Neo4j as Order/Product/Region nodes.

HOW TO USE (called by run_graph_builder.py):
    from sp2_knowledge_graph.supply_chain_loader import load_supply_chain_csv
    load_supply_chain_csv(session, csv_path, max_rows=5000)
"""

import csv
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("sp2.supply_chain_loader")


def load_supply_chain_csv(
    neo4j_inserter,
    csv_path: str,
    max_rows: int = 5000,
) -> int:
    """
    Read DataCo supply chain CSV and insert rows into Neo4j.

    Args:
        neo4j_inserter: Neo4jInserter instance (already connected)
        csv_path: Path to DataCoSupplyChainDataset.csv
        max_rows: Maximum rows to load (default 5000 to keep memory safe)

    Returns:
        Number of rows inserted
    """
    path = Path(csv_path)
    if not path.exists():
        logger.error(f"CSV not found: {csv_path}")
        return 0

    inserted = 0
    error_rows = 0

    logger.info(f"Loading supply chain CSV: {csv_path} (max {max_rows} rows)")

    with open(csv_path, encoding="latin-1") as f:
        reader = csv.DictReader(f)
        rows = []
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            rows.append(row)

    logger.info(f"CSV loaded: {len(rows)} rows to process")

    with neo4j_inserter.driver.session(database=neo4j_inserter.database) as session:
        for row in rows:
            try:
                neo4j_inserter.insert_supply_chain_record(session, row)
                inserted += 1
            except Exception as e:
                error_rows += 1
                logger.debug(f"Row error: {e}")

    logger.info(f"Supply chain CSV: {inserted} inserted, {error_rows} errors")
    return inserted
