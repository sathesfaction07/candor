"""Asks one model on Amazon Bedrock one question."""

import boto3

from sme_bridge.core.ensemble import ModelInvoker


def bedrock_invoker(region: str) -> ModelInvoker:
    client = boto3.client("bedrock-runtime", region_name=region)

    def invoke(model_id: str, system: str, user: str) -> str:
        reply = client.converse(
            modelId=model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 600, "temperature": 0.0},
        )
        return "".join(p.get("text", "") for p in reply["output"]["message"]["content"]).strip()

    return invoke
