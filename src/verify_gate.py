import logging
from src.config import COLLECTION_NAME, get_qdrant_client
from src.query import query_tenant

logging.basicConfig(level=logging.INFO)


def verify_scalar_quantization() -> None:
    client = get_qdrant_client()
    info = client.get_collection(COLLECTION_NAME)
    q_config = info.config.quantization_config

    assert (
        q_config is not None and q_config.scalar is not None
    ), "FAIL: Scalar quantization is NOT configured on the Qdrant collection!"
    print(
        f"[PASS] Scalar Quantization verified: type={q_config.scalar.type}, "
        f"quantile={q_config.scalar.quantile}, always_ram={q_config.scalar.always_ram}, "
        f"points={info.points_count}"
    )


def run_verification_gate(tenant_id: str = "tenant_a") -> None:
    verify_scalar_quantization()

    # Replace/extend with your exact Phase 1 failure queries and expected exact IDs/acronyms
    test_cases = [
    {
        "query": "What is the application number in the CPET Common Application Form?",
        "expected_token": "CPET",
    },
    # Add an exact Application ID / Transaction ID from your PDF here:
    # {"query": "What are the payment details for <EXACT_REF_ID>?", "expected_token": "<EXACT_REF_ID>"},
    ]


    for case in test_cases:
        res = query_tenant(question=case["query"], tenant_id=tenant_id, top_k=3)
        sources = res["sources"]
        expected = case["expected_token"].lower()

        rank_found = next(
            (
                idx
                for idx, src in enumerate(sources, start=1)
                if expected in src["text_preview"].lower()
            ),
            None,
        )

        if rank_found is not None and rank_found <= 3:
            print(
                f"[PASS] Query '{case['query']}' -> '{case['expected_token']}' "
                f"ranked #{rank_found} in Top 3 (RRF score={sources[rank_found - 1]['score']})."
            )
        else:
            print(
                f"[FAIL] Query '{case['query']}' -> '{case['expected_token']}' "
                f"did NOT appear in Top 3! Returned: {[s['text_preview'][:80] for s in sources]}"
            )


if __name__ == "__main__":
    run_verification_gate(tenant_id="tenant_a")
