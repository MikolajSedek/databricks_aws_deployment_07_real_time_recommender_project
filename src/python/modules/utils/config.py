"""Immutable domain configuration, event weights, decay constants, and Unity Catalog identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# Behavioral event intent point weights (P(e))
EVENT_POINTS: Final[dict[str, float]] = {
    "PRODUCT_PURCHASED": 100.0,
    "PRODUCT_PURCHASE_STARTED": 80.0,
    "PRODUCT_ADDED_TO_CART": 50.0,
    "PRODUCT_ADD_TO_WISHLIST": 35.0,
    "PRODUCT_CLICK": 15.0,
    "PRODUCT_SEARCH": 5.0,
}

# Bounded exponential half-life decay parameters: w(dt) = max(MIN_DECAY_WEIGHT, exp(-DECAY_LAMBDA * dt_days))
DECAY_LAMBDA_PER_DAY: Final[float] = 0.08
MIN_DECAY_WEIGHT: Final[float] = 0.10

# Stateful exclusion windows (milliseconds)
RECENT_INTERACTION_EXCL_MS: Final[int] = 30 * 60 * 1000
ACTIVE_CART_WISHLIST_TTL_MS: Final[int] = 30 * 24 * 3600 * 1000
PURCHASED_EXCLUSION_TTL_MS: Final[int] = 90 * 24 * 3600 * 1000

# Catalog sizing constants (20 subcategories x 18 SKUs = 360 products = 40 x 3x3 Gemini grids)
CATALOG_NUM_SUBCATEGORIES: Final[int] = 20
CATALOG_SKUS_PER_SUBCATEGORY: Final[int] = 18
CATALOG_TOTAL_PRODUCTS: Final[int] = CATALOG_NUM_SUBCATEGORIES * CATALOG_SKUS_PER_SUBCATEGORY
CATALOG_TOTAL_USERS: Final[int] = 2000
CAROUSEL_SIZE: Final[int] = 10
RECENT_EVENTS_WINDOW_SIZE: Final[int] = 20

# Visual image embedding & adaptive Exact/HNSW similarity defaults
VISUAL_EMBEDDING_DEFAULT_BACKEND: Final[str] = "siglip"
VISUAL_EMBEDDING_DEFAULT_MODEL: Final[str] = "google/siglip-base-patch16-224"
VISUAL_EMBEDDING_ANN_THRESHOLD: Final[int] = 50_000
VISUAL_SIMILARITY_TOP_K: Final[int] = 30

# Canonical 15 leak-free pairwise features for Stage 2 LightGBM LGBMRanker
RANKER_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "cooccurrence_cosine_sim",
    "cooccurrence_lift_ratio",
    "sequential_transition_prob",
    "same_session_co_rate",
    "candidate_decayed_bestseller_score",
    "candidate_conversion_velocity_7d_30d",
    "price_ratio_candidate_to_anchor",
    "abs_log_price_diff",
    "same_subcategory_flag",
    "same_category_flag",
    "complementary_subcategory_flag",
    "subcategory_similarity_score",
    "same_gender_target_flag",
    "same_age_style_cluster_score",
    "visual_cosine_sim",
)


@dataclass(frozen=True)
class RecommenderProjectConfig:
    """Immutable configuration for Unity Catalog namespaces, MLflow models, and Lakebase serving."""

    catalog: str = "recommender_dev"
    bronze_schema: str = "bronze"
    silver_schema: str = "silver"
    gold_schema: str = "gold"
    feature_schema: str = "ml_features"
    model_schema: str = "ml_models"
    trace_schema: str = "ml_traces"

    raw_events_table: str = "raw_user_events"
    silver_events_table: str = "cleaned_user_events"
    initial_state_seed_view: str = "user_initial_state_seed"
    dim_products_table: str = "dim_products"
    dim_users_table: str = "dim_users"
    product_images_volume: str = "product_images"
    checkpoints_volume: str = "streaming_checkpoints"

    image_embeddings_table: str = "product_image_embeddings"
    visual_similarity_table: str = "product_visual_similarity"
    p2p_similarity_table: str = "product_to_product_similarity"
    p2p_packed_table: str = "product_to_product_top30_packed"
    subcat_similarity_table: str = "subcategory_to_subcategory_similarity"
    cat_similarity_table: str = "category_to_category_similarity"
    bestsellers_table: str = "category_subcategory_bestsellers"

    visual_embedding_backend: str = VISUAL_EMBEDDING_DEFAULT_BACKEND
    visual_embedding_model_name: str = VISUAL_EMBEDDING_DEFAULT_MODEL
    visual_ai_gateway_endpoint: str | None = None

    ranker_model_name: str = "lgbm_product_similarity_ranker"
    ranker_experiment_path: str = "/Shared/realtime_recommender/lgbm_product_similarity_ranker"
    ranker_trace_prefix: str = "lgbm_similarity_ranker"
    trace_sql_warehouse_id: str | None = None

    min_holdout_ndcg_at_10: float = 0.45
    min_ndcg_delta: float = 0.005

    def table_fqn(self, schema_name: str, object_name: str) -> str:
        """Return dot-separated three-level Unity Catalog FQN (`catalog.schema.object`)."""
        return f"{self.catalog}.{schema_name}.{object_name}"

    @property
    def raw_events_fqn(self) -> str:
        """Return FQN of Bronze Zerobus/backfill events table."""
        return self.table_fqn(self.bronze_schema, self.raw_events_table)

    @property
    def dim_products_fqn(self) -> str:
        """Return FQN of Gold 360-SKU products dimension table."""
        return self.table_fqn(self.gold_schema, self.dim_products_table)

    @property
    def dim_users_fqn(self) -> str:
        """Return FQN of Gold 2,000-user dimension table."""
        return self.table_fqn(self.gold_schema, self.dim_users_table)

    @property
    def image_embeddings_fqn(self) -> str:
        """Return FQN of ML Features SHA-256 cached product image embeddings table."""
        return self.table_fqn(self.feature_schema, self.image_embeddings_table)

    @property
    def visual_similarity_fqn(self) -> str:
        """Return FQN of ML Features product-to-product visual cosine similarity table."""
        return self.table_fqn(self.feature_schema, self.visual_similarity_table)

    @property
    def product_images_volume_path(self) -> str:
        """Return POSIX path to the UC Managed Volume hosting product thumbnails."""
        return f"/Volumes/{self.catalog}/{self.gold_schema}/{self.product_images_volume}"

    @property
    def checkpoints_volume_path(self) -> str:
        """Return POSIX path to the UC Managed Volume hosting RocksDB streaming checkpoints."""
        return f"/Volumes/{self.catalog}/{self.silver_schema}/{self.checkpoints_volume}"

    @property
    def ranker_model_fqn(self) -> str:
        """Return Unity Catalog Model Registry FQN for the LightGBM similarity ranker."""
        return self.table_fqn(self.model_schema, self.ranker_model_name)
