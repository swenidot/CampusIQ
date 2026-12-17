# Retrieval experiments

We compared five search configurations on 23 answerable practice questions and the same 321 indexed passages. Dense search ranks by embedding similarity. BM25 ranks by keyword matches. Hybrid combines the first 20 candidates from each method using equal-weight reciprocal rank fusion with a rank constant of 60. MiniLM reranks the top 20 candidates from either dense or hybrid search.

## Saved practice results

Hit@k counts questions with at least one expected document and page in the first k results. MRR@20 gives more weight to an expected page appearing earlier in the top 20.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@20 | Median search (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 11/23 | 19/23 | 21/23 | 21/23 | 0.6203 | 51.41 |
| BM25 | 6/23 | 16/23 | 20/23 | 22/23 | 0.4593 | 0.53 |
| Hybrid | 11/23 | 19/23 | 22/23 | 22/23 | 0.6392 | 30.18 |
| Dense + reranker | 12/23 | 18/23 | 21/23 | 21/23 | 0.6360 | 1522.35 |
| Hybrid + reranker | 12/23 | 19/23 | 20/23 | 22/23 | 0.6463 | 1666.13 |

There is no clear winner. Among dense, hybrid, and their reranked versions, the differences at a given hit cutoff are at most one or two questions out of 23. BM25 alone ranked fewer expected pages near the top. Hybrid and hybrid + reranker both hit the expected page for 19 questions in the top five. The reranker moved the attendance question from rank 10 to rank 3, while hybrid's Hit@10 fell from 22/23 to 20/23 after reranking. All five saved reports record the same dense refusal gate outcome of 4/11 unsupported questions declined and 0/23 answerable questions declined.

## Warmed timing replay

The last column in the saved results table shows the original medians from separate runs. The timing replay used three practice questions as warm-ups for each method, then three passes over the 23 answerable practice questions. For each query, the order was dense, BM25, hybrid, dense + reranker, and hybrid + reranker. Each median uses 69 query timings. Models and indexes were loaded before timing.

| Method | Warmed median (ms) |
|---|---:|
| Dense | 28.66 |
| BM25 | 0.58 |
| Hybrid | 28.44 |
| Dense + reranker | 1651.25 |
| Hybrid + reranker | 1707.90 |

The original 51.41 ms dense and 30.18 ms hybrid medians came from separate runs. In the code, hybrid calls the same dense search and then runs BM25 and rank fusion. The warmed medians are 28.66 ms and 28.44 ms, a 0.22 ms gap. The fixed order lets hybrid run after dense has already processed that query, so the tiny gap can reflect warm state and timing variation. These runs do not establish a speed advantage for hybrid. BM25 timing covers keyword ranking alone and excludes the separate dense refusal check.

## Top-five pages from the timing replay

The saved reports record the first correct rank and the first retrieved page. They give the same 19 top-five hits for both dense and hybrid, with zero question IDs differing in whether the expected page was found. The table below comes from the first timed pass. It lists distinct document and PDF page pairs among the first five passages, so a set can contain fewer than five pages.

| Question | Dense | Hybrid |
|---|---|---|
| q01 | rules_msc (1) · rules_pg_2022 (1, 2) · rules_ug_2019 (1, 2) | rules_msc (8) · rules_pg_2022 (20) · rules_ug_2019 (1, 25, 28) |
| q02 | rules_msc (16) · rules_ug_2019 (1, 7, 13, 21) | rules_msc (16) · rules_mtech (15) · rules_ug_2019 (1, 7, 21) |
| q03 | rules_ug_2019 (17, 27, 32, 34, 42) | rules_mtech (11, 15) · rules_ug_2019 (33, 34, 42) |
| q04 | rules_msc (18) · rules_mtech (18) · rules_ug_2019 (17, 19, 21) | rules_msc (18) · rules_mtech (18) · rules_pg_2022 (26) · rules_ug_2019 (17, 19) |
| q05 | rules_mtech (14) · rules_pg_2022 (10, 12) · rules_ug_2019 (8, 10) | rules_mtech (14) · rules_pg_2022 (10, 12) · rules_ug_2019 (8, 10) |
| q06 | rules_msc (14, 15) · rules_mtech (14) · rules_pg_2022 (12) · rules_ug_2019 (10) | rules_msc (14, 15) · rules_mtech (14) · rules_pg_2022 (12) · rules_ug_2019 (10) |
| q07 | rules_mtech (12) · rules_pg_2022 (9) · rules_ug_2019 (18, 20, 22) | rules_msc (12) · rules_mtech (12) · rules_ug_2019 (18, 19, 20) |
| q08 | rules_msc (16) · statutes_code_of_conduct (24, 26, 28) | rules_msc (16) · rules_mtech (16) · statutes_code_of_conduct (24, 26, 28) |
| q09 | curriculum_aids (1, 2, 3, 13) · curriculum_physics (22) | curriculum_aids (2, 3, 10, 13) |
| q10 | curriculum_aids (1, 2, 3, 10, 13) | curriculum_aids (1, 2, 3, 10, 13) |
| q11 | curriculum_aids (2, 3, 8, 9) · curriculum_systems_science (4) | curriculum_aids (3, 8, 15) · curriculum_systems_science (2) · rules_ug_2019 (17) |
| q12 | curriculum_aids (10) · curriculum_mtech_cps (1) · curriculum_systems_science (2, 3, 4) | curriculum_aids (5, 6, 10) · curriculum_systems_science (2, 4) |
| q13 | curriculum_physics (6, 23, 26, 27, 28) | curriculum_physics (6, 26, 28, 31, 39) |
| q14 | curriculum_mtech_cps (1) · curriculum_systems_science (2, 3, 4) · rules_ug_2019 (32) | curriculum_mtech_cps (1) · curriculum_systems_science (2, 3) · rules_pg_2022 (24) · rules_ug_2019 (32) |
| q15 | rules_pg_2022 (26, 27) · rules_ug_2019 (18, 34) | rules_pg_2022 (27, 28) · rules_ug_2019 (18, 34) |
| q16 | rules_mtech (5, 8, 9) · rules_ug_2019 (40, 41) | rules_msc (9) · rules_mtech (8, 9) · rules_ug_2019 (36, 40) |
| q17 | rules_msc (1, 5) · rules_pg_2022 (16) · rules_ug_2019 (10, 25) | rules_msc (5, 9) · rules_mtech (5) · rules_pg_2022 (16) · rules_ug_2019 (25) |
| q18 | academic_calendar_ay2026_27 (1, 4) · academic_calendar_summer2026 (1) · rules_pg_2022 (3) · rules_ug_2019 (2) | academic_calendar_ay2026_27 (1, 3, 4, 5) · academic_calendar_summer2026 (1) |
| q19 | academic_calendar_ay2026_27 (1, 2, 5) · academic_calendar_summer2026 (1) · rules_msc (13) | academic_calendar_ay2026_27 (2, 3) · academic_calendar_summer2026 (1) · rules_msc (13) · rules_ug_2019 (2) |
| q20 | academic_calendar_summer2026 (1) · rules_pg_2022 (3) · rules_ug_2019 (2, 18, 38) | academic_calendar_summer2026 (1) · rules_msc (5) · rules_ug_2019 (2, 18, 21) |
| q21 | rules_pg_2022 (2) · rules_ug_2019 (1, 2) · statutes_code_of_conduct (1, 14) | rules_pg_2022 (2) · statutes_code_of_conduct (1, 4, 6, 14) |
| q22 | statutes_code_of_conduct (5, 6, 12, 21) | statutes_code_of_conduct (5, 6, 12) |
| q24 | rules_pg_2022 (2) · rules_ug_2019 (2, 26) · statutes_code_of_conduct (1, 3) | rules_mtech (7) · rules_pg_2022 (2) · rules_ug_2019 (2, 43) · statutes_code_of_conduct (3) |

Different sets (20) · q01 q02 q03 q04 q07 q08 q09 q11 q12 q13 q14 q15 q16 q17 q18 q19 q20 q21 q22 q24

## The M.Sc. credit question

The answer to q17 depends on the program and intake year. For M.Sc. Physics, for example, the older regulations list 60 credits on PDF page 11 and the July 2022 rules list 77 on PDF page 24. The original benchmark accepts the older rulebook. All five configurations missed its expected pages within the top 20, but that label cannot tell us whether a passage from the July 2022 rules would answer a student's question. The original scores are preserved. The two scoped questions are practice cases. [Scoped q17 cases](../eval/questions_q17_scoped.jsonl)

## Decision and limits

Keep dense search as the current default and leave the MiniLM reranker behind the optional, off-by-default `--rerank` benchmark flag. The saved runs measured about 1.5 seconds of extra CPU work per reranked search, and the weights occupy about 91 MB. The current Docker image does not bundle those weights.

The comparison uses a small practice set and local CPU timings. The fresh 20-question exam is reserved for the final comparison. Next, compare dense and hybrid end to end with the same answer settings, then evaluate whether answers use the applicable program and intake year.
