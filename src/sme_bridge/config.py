from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SB_")

    retrieval_backend: str = "keyword"
    index_path: str = "knowledge_index.json"
    bedrock_region: str = "us-east-1"
    bedrock_kb_id: str = ""
    # Off by default: without it, answers are passages copied from the documents, and nothing
    # is sent anywhere or charged for.
    ensemble: bool = False
    ensemble_models_str: str = "global.anthropic.claude-sonnet-5-6,us.anthropic.claude-haiku-5-5"
    # Threshold for the CALIBRATED probability that CalibratedGate produces. 0.90 here can
    # honestly mean "roughly 90% of the answers this allows are correct" -- but only after
    # `calibrate` has been run against labelled data.
    confidence_gate: float = 0.90
    # Threshold for the UNCALIBRATED evidence composite that ThresholdGate uses. This is NOT
    # a probability. Retrieval support is a raw TF-IDF cosine, which sits around 0.3-0.5 even
    # for a strong match, so reusing 0.90 here would abstain on essentially everything -- the
    # gate would look strict while actually being broken.
    # 0.55 sits just above the strongest evidence for a question that the documents don't
    # answer (0.51), in the halves of evals/*.json that were set aside for choosing it.
    evidence_gate: float = 0.55
    top_k: int = 5
    # Regions with rules of their own, such as "US,DE". Only needed for a Bedrock knowledge base:
    # the other backends know them from `ingest --region`.
    regions_str: str = ""
    ledger_path: str = "knowledge_gaps.jsonl"
    ledger_backend: str = "jsonl"
    # Answers that were given, and whether people said they were right.
    outcomes_path: str = "answer_outcomes.jsonl"
    # Written by `train`. While it does not exist, the evidence gate is used.
    classifier_path: str = "classifier.joblib"
    # Labelled examples for the /api/calibration report.
    calibration_path: str = "calibration_examples.jsonl"
    # When set, the API accepts an expert's answer or a verdict only with this token.
    expert_token: str = ""
    log_level: str = "INFO"

    @property
    def regions(self) -> list[str]:
        return [r.strip().upper() for r in self.regions_str.split(",") if r.strip()]

    @property
    def ensemble_models(self) -> list[str]:
        return [m.strip() for m in self.ensemble_models_str.split(",") if m.strip()]


settings = Settings()
