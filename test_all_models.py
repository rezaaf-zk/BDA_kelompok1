"""
Pengujian End-to-End 4 Panel Gabungan (9 Model) + PySpark Analytics + Local FAISS RAG
Jalankan dengan: python test_all_models.py
"""
from __future__ import annotations

from src.fusion_engine import (
    SAMPLE_CODE_VULN,
    SAMPLE_HTML,
    SAMPLE_METRICS,
    SAMPLE_QUESTION,
    build_auto_ticket_draft,
    build_markdown_report,
    compute_composite_fusion,
    generate_sample_web_screenshot,
    run_panel1_security_fusion,
    run_panel2_structure_debt_fusion,
    run_panel3_triage_research_fusion,
    run_panel4_web_dom_fusion,
)
from src.pyspark_engine import load_unified_analytics
from src.rag_engine import (
    generate_rag_answer,
    load_rag_assets,
    search_faiss,
    synthesize_fusion_report,
)


def main() -> None:
    print("=" * 78)
    print("END-TO-END TEST: 4 PANEL (9 MODEL) + PYSPARK + LOCAL FAISS RAG")
    print("=" * 78)

    p1 = run_panel1_security_fusion(SAMPLE_CODE_VULN)
    p2 = run_panel2_structure_debt_fusion(SAMPLE_METRICS)
    auto_ticket = build_auto_ticket_draft(p1, p2)
    p3 = run_panel3_triage_research_fusion(auto_ticket)
    p4 = run_panel4_web_dom_fusion(generate_sample_web_screenshot(), SAMPLE_HTML, SAMPLE_QUESTION)

    comp = compute_composite_fusion({"P1": p1, "P2": p2, "P3": p3, "P4": p4})
    assert comp["completed_panels"] == 4 and comp["completed_models"] == 9
    print(
        f"[Tab 1] Composite Risk={comp['composite_risk']:.2f}/100 | "
        f"Health={comp['health_score']:.2f}/100 | Status={comp['verdict']}"
    )

    ana = load_unified_analytics()
    assert ana["available"] is True and len(ana["summary_by_dataset"]) == 9
    print(f"[Tab 2] PySpark Analytics OK | engine={ana['engine']} | rows={ana['total_rows']}")

    rag_assets = load_rag_assets()
    syn_text, syn_cits = synthesize_fusion_report(rag_assets, comp)
    assert isinstance(syn_text, str) and "Sintesis Rekomendasi Terpadu (FAISS + Rule-Based)" in syn_text
    print(f"[Tab 1 Synthesis] OK | chars={len(syn_text)} | citations={len(syn_cits)}")

    if rag_assets.ready:
        hits = search_faiss(rag_assets, "kerentanan kode VDISC", top_k=4, filter_member="Reza", filter_modality="Text")
        assert len(hits) > 0, "FAISS search dengan filter tidak mengembalikan hasil"
        ans = generate_rag_answer("kerentanan kode VDISC", hits, session_context=build_markdown_report(comp))
        assert "[Sumber 1]" in ans and "Hasil Pencarian Bukti FAISS" in ans
        print(f"[Tab 3 FAISS Search] OK | hits={len(hits)} | top_score={hits[0]['score']:.4f}")
    else:
        print(f"[Tab 3 FAISS Search] SKIPPED (assets not ready: {rag_assets.error})")

    print("\nSELURUH PENGUJIAN END-TO-END BERHASIL (LOCAL FAISS RETRIEVAL-ONLY)!")


if __name__ == "__main__":
    main()
