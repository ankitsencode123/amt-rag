"""
SP2 — Neo4j Graph Inserter
============================
Inserts entities and temporal relationships into Neo4j Aura.

HOW TO USE (called by run_graph_builder.py):
    from sp2_knowledge_graph.neo4j_inserter import Neo4jInserter
    with Neo4jInserter() as db:
        db.insert_triplets(triplets)
        stats = db.get_graph_stats()
"""

import os
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
logger = logging.getLogger("sp2.neo4j_inserter")

try:
    from neo4j import GraphDatabase, exceptions as neo4j_exc
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False
    logger.error("neo4j driver not installed — run: pip install neo4j")


COMPANY_TICKERS = {
    "Apple": "AAPL", "Amazon": "AMZN", "Google": "GOOGL",
    "Alphabet": "GOOGL", "IBM": "IBM", "Intel": "INTC",
    "Meta": "META", "Microsoft": "MSFT", "NVIDIA": "NVDA",
    "Oracle": "ORCL", "Tesla": "TSLA",
}

KNOWN_REGULATIONS = {
    "CSRD", "CSDDD", "ISSB", "IFRS", "SEC", "GDPR",
    "UK SRS", "TCFD", "GRI",
}


def _infer_node_type(name: str) -> str:
    """Infer the Neo4j node label from entity name heuristics."""
    if name in COMPANY_TICKERS or name in COMPANY_TICKERS.values():
        return "Company"
    if name in KNOWN_REGULATIONS:
        return "Regulation"
    if any(kw in name.lower() for kw in ("region", "asia", "europe", "africa", "usa", "china", "india")):
        return "Region"
    if any(kw in name.lower() for kw in ("carbon", "scope", "emission", "energy", "water", "waste")):
        return "ESGMetric"
    if any(kw in name.lower() for kw in ("supply", "supplier", "vendor", "tier")):
        return "Supplier"
    return "Entity"


def _safe_date(val: Optional[str]) -> Optional[str]:
    """Validate and return date string or None."""
    if not val or val == "null":
        return None
    if val == "present":
        return datetime.now().strftime("%Y-%m-%d")
    try:
        datetime.strptime(val[:10], "%Y-%m-%d")
        return val[:10]
    except ValueError:
        return None


class Neo4jInserter:
    """
    Manages Neo4j connection and all graph insertion operations.
    Use as context manager: `with Neo4jInserter() as db: ...`
    """

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI", "")
        self.user = os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = None

    def connect(self) -> bool:
        if not HAS_NEO4J:
            return False
        try:
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )
            self.driver.verify_connectivity()
            logger.info(f"✅ Connected to Neo4j: {self.uri}")
            self._create_indexes()
            return True
        except Exception as e:
            logger.error(f"Neo4j connection failed: {e}")
            return False

    def _create_indexes(self):
        """Create indexes for faster lookups."""
        index_queries = [
            "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
            "CREATE INDEX company_name IF NOT EXISTS FOR (n:Company) ON (n.name)",
            "CREATE INDEX regulation_name IF NOT EXISTS FOR (n:Regulation) ON (n.name)",
            "CREATE INDEX region_name IF NOT EXISTS FOR (n:Region) ON (n.name)",
        ]
        with self.driver.session(database=self.database) as session:
            for q in index_queries:
                try:
                    session.run(q)
                except Exception:
                    pass  # Index may already exist

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.driver:
            self.driver.close()

    def _upsert_node(self, session, name: str, node_type: str, extra_props: Dict = None) -> None:
        """MERGE a node with given label and name, add extra properties."""
        props = {"name": name}
        if extra_props:
            props.update(extra_props)
        ticker = COMPANY_TICKERS.get(name, "")
        if ticker:
            props["ticker"] = ticker
        query = (
            f"MERGE (n:{node_type} {{name: $name}}) "
            f"SET n += $props "
            f"RETURN n"
        )
        session.run(query, name=name, props=props)

    def insert_triplet(self, session, triplet: Dict) -> bool:
        """Insert a single triplet into Neo4j as two nodes + one temporal edge."""
        subject = triplet.get("subject", "").strip()
        predicate = triplet.get("predicate", "AFFECTS").strip()
        obj = triplet.get("object", "").strip()

        if not subject or not obj:
            return False

        subj_type = _infer_node_type(subject)
        obj_type = _infer_node_type(obj)

        valid_from = _safe_date(triplet.get("valid_from"))
        valid_until = _safe_date(triplet.get("valid_until"))
        confidence = float(triplet.get("confidence", 0.5))
        source_ids = triplet.get("source_chunk_ids", [])
        source_text = triplet.get("source_text", "")[:300]

        try:
            self._upsert_node(session, subject, subj_type)
            self._upsert_node(session, obj, obj_type)

            # Create relationship with temporal properties
            rel_query = (
                f"MATCH (a:{subj_type} {{name: $subj}}) "
                f"MATCH (b:{obj_type} {{name: $obj}}) "
                f"MERGE (a)-[r:{predicate}]->(b) "
                f"SET r.valid_from = $valid_from, "
                f"    r.valid_until = $valid_until, "
                f"    r.confidence = $confidence, "
                f"    r.source_chunk_ids = $source_ids, "
                f"    r.source_text = $source_text, "
                f"    r.created_at = $now"
            )
            session.run(
                rel_query,
                subj=subject, obj=obj,
                valid_from=valid_from, valid_until=valid_until,
                confidence=confidence, source_ids=source_ids,
                source_text=source_text,
                now=datetime.now().isoformat(),
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to insert triplet {subject}→{obj}: {e}")
            return False

    def insert_triplets(self, triplets: List[Dict]) -> Dict:
        """Batch-insert all triplets. Returns counts."""
        if not self.driver:
            logger.error("Not connected to Neo4j")
            return {"success": 0, "failed": 0}

        success = 0
        failed = 0
        with self.driver.session(database=self.database) as session:
            for t in triplets:
                ok = self.insert_triplet(session, t)
                if ok:
                    success += 1
                else:
                    failed += 1

        logger.info(f"Graph insertion: {success} success, {failed} failed")
        return {"success": success, "failed": failed}

    def insert_supply_chain_record(self, session, record: Dict) -> None:
        """Insert a DataCo supply chain record as graph nodes."""
        order_id = str(record.get("Order Id", ""))
        product = str(record.get("Product Name", "Unknown"))[:50]
        region = str(record.get("Order Region", "Unknown"))
        country = str(record.get("Order Country", "Unknown"))
        market = str(record.get("Market", "Unknown"))
        status = str(record.get("Delivery Status", "Unknown"))
        ship_mode = str(record.get("Shipping Mode", "Standard"))
        order_date = str(record.get("order date (DateOrders)", ""))[:10]
        late_risk = str(record.get("Late_delivery_risk", "0"))

        try:
            # Create Region node
            session.run(
                "MERGE (r:Region {name: $region}) SET r.country=$country, r.market=$market",
                region=region, country=country, market=market,
            )
            # Create Product node
            session.run(
                "MERGE (p:Product {name: $product})",
                product=product,
            )
            # Create Order node
            session.run(
                "MERGE (o:Order {order_id: $oid}) "
                "SET o.delivery_status=$status, o.ship_mode=$ship_mode, "
                "    o.order_date=$order_date, o.late_delivery_risk=$late_risk",
                oid=order_id, status=status, ship_mode=ship_mode,
                order_date=order_date, late_risk=late_risk,
            )
            # Relationships
            session.run(
                "MATCH (o:Order {order_id: $oid}) "
                "MATCH (p:Product {name: $product}) "
                "MERGE (o)-[:CONTAINS]->(p)",
                oid=order_id, product=product,
            )
            session.run(
                "MATCH (o:Order {order_id: $oid}) "
                "MATCH (r:Region {name: $region}) "
                "MERGE (o)-[:SHIPS_TO {valid_from: $date, valid_until: $date}]->(r)",
                oid=order_id, region=region, date=order_date,
            )
        except Exception as e:
            logger.debug(f"Supply chain insert error: {e}")

    def run_example_queries(self) -> Dict:
        """Run the 3 example multi-hop queries from the spec."""
        results = {}
        if not self.driver:
            return {}

        with self.driver.session(database=self.database) as session:
            # Query 1: Tier-1/2 suppliers of a company
            try:
                q1 = """
                MATCH (c:Company)-[:SUPPLIES_TO*1..2]->(s)
                WHERE c.name = 'Apple'
                AND (s.valid_until IS NULL OR s.valid_until >= date())
                RETURN s.name AS supplier, labels(s) AS type
                LIMIT 20
                """
                r1 = session.run(q1)
                results["tier1_2_suppliers"] = [dict(r) for r in r1]
            except Exception as e:
                results["tier1_2_suppliers"] = f"Error: {e}"

            # Query 2: Regulations affecting a region in date range
            try:
                q2 = """
                MATCH (reg:Regulation)-[r:REGULATED_BY|AFFECTS]->(region:Region)
                WHERE region.name CONTAINS 'Asia'
                AND r.valid_from >= '2024-01-01' AND r.valid_from <= '2026-12-31'
                RETURN reg.name AS regulation, r.valid_from AS from, r.valid_until AS until
                LIMIT 20
                """
                r2 = session.run(q2)
                results["regulations_by_region"] = [dict(r) for r in r2]
            except Exception as e:
                results["regulations_by_region"] = f"Error: {e}"

            # Query 3: ESG metric history for a company
            try:
                q3 = """
                MATCH (c:Company)-[r:HAS_METRIC]->(m:ESGMetric)
                WHERE c.name = 'Apple'
                RETURN m.name AS metric, r.valid_from AS year, m.value AS value
                ORDER BY r.valid_from
                LIMIT 20
                """
                r3 = session.run(q3)
                results["esg_metric_history"] = [dict(r) for r in r3]
            except Exception as e:
                results["esg_metric_history"] = f"Error: {e}"

        return results

    def get_graph_stats(self) -> Dict:
        """Return total node count by label and edge count by type."""
        if not self.driver:
            return {}
        stats = {}
        with self.driver.session(database=self.database) as session:
            try:
                node_counts = session.run(
                    "CALL apoc.meta.stats() YIELD labels RETURN labels"
                ).single()
                if node_counts:
                    stats["node_counts"] = dict(node_counts["labels"])
            except Exception:
                # APOC not available — fall back to label-by-label counts
                for label in ["Company", "Supplier", "Region", "Regulation", "ESGMetric", "Entity", "Product", "Order"]:
                    try:
                        count = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()
                        if count:
                            stats.setdefault("node_counts", {})[label] = count["c"]
                    except Exception:
                        pass

            try:
                rel_types = session.run(
                    "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
                )
                for row in rel_types:
                    rtype = row["relationshipType"]
                    cnt = session.run(
                        f"MATCH ()-[r:{rtype}]->() RETURN count(r) AS c"
                    ).single()
                    stats.setdefault("edge_counts", {})[rtype] = cnt["c"] if cnt else 0
            except Exception as e:
                stats["edge_counts"] = f"Error: {e}"

        return stats
