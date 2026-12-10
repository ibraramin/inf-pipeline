# inf eval report

Verdict: **FAIL**

Partial run (questions truncated): false

## Config

| field | value |
|---|---|
| golden | eval/golden.json |
| corpus | eval/corpus |
| embedding_model | Qwen3-Embedding-0.6B-Q8_0 |
| tokenizer | Qwen3-0.6B-tokenizer |
| chat_model | Qwen3.5-0.8B-Q4_K_M |
| chunker | max_chars=1400;overlap_chars=180 |
| limit | 8 |
| ask_limit | 4 |
| min_top_cosine | 0.54 |
| ranking_limit | 8 |
| instruction | Given a web search query, retrieve relevant passages that answer the query |
| rerank_model | none |
| rerank_pool | 30 |
| mmr_lambda | 0.7 |
| skip_generation | false |
| judge_model | Qwen3.5-2B-Q4_K_M |
| judge_tokenizer | Qwen3.5-0.8B-tokenizer |
| max_questions | none |
| questions_total | 45 |
| questions_run | 45 |

## Metrics vs gate thresholds

| metric | value | threshold | measured | pass |
|---|---|---|---|---|
| recall@5 | 0.9722 | 0.85 | yes | yes |
| mrr | 0.8542 | 0.70 | yes | yes |
| citation_validity (mechanical: answered with >=1 citation) | 1.0000 | 0.95 | yes | yes |
| faithfulness | 0.7500 | 0.85 | yes | no |
| abstention_rate | 0.8889 | 0.80 | yes | yes |
| context_precision@5 (gold-based proxy, not gated) | 0.2389 | — | yes | n/a |

Answered-but-unanswerable questions: 1
Generation errors: 0 (per-kind in breakdown below)
Faithfulness: scored=20 unparsed=0 (denominator = answered questions; unparsed count 0.0)

## Per-kind breakdown

| kind | count | recall@5 | context_precision@5 | mrr | answered | abstained | errors |
|---|---|---|---|---|---|---|---|
| answerable | 27 | 1.0000 | 0.2000 | 0.8796 | 15 | 12 | 0 |
| multi_hop | 9 | 0.8889 | 0.3556 | 0.7778 | 4 | 5 | 0 |
| unanswerable | 9 | not_measured | not_measured | not_measured | 1 | 8 | 0 |

## Per-question results

| id | kind | outcome | recall@5 | rr | faithfulness | citations | answer |
|---|---|---|---|---|---|---|---|
| q01 | answerable | answered | 1.0000 | 0.5000 | 1.0000 | 3 | Heat the oven to 250 degrees Celsius for at least 45 minutes before baking [129]. Bake covered at 240 degrees for 20 min |
| q02 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | Bulk fermentation typically takes three and a half to five hours at 24 degrees [127]. You should stop bulk fermentation  |
| q03 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 4 | Tomatoes and peppers should be sown six to eight weeks before the last frost [155]. ANSWER: Peppers should be sown eight |
| q04 | answerable | answered | 1.0000 | 0.5000 | 1.0000 | 5 | Vegetables want deep, infrequent watering rather than daily sprinkles: about 2.5 centimetres of water per week [156]. Mu |
| q05 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q06 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q07 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q08 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q09 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q10 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | Colour negative film has roughly minus one to plus three stops of exposure latitude, while slide film has about half a s |
| q11 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q12 | answerable | answered | 1.0000 | 1.0000 | 0.0000 | 4 | The example DHCP server hands out addresses from a pool like 192.168.1.100 to 192.168.1.199 for a lease of 24 hours [92] |
| q13 | answerable | answered | 1.0000 | 1.0000 | 0.0000 | 1 | The Orion Nebula (M42) appears as a fuzzy glow with four young stars in its heart [135]. |
| q14 | answerable | abstained | 1.0000 | 0.5000 | not_measured | 0 | no_valid_citations |
| q15 | answerable | answered | 1.0000 | 1.0000 | 0.0000 | 1 | [4] |
| q16 | answerable | answered | 1.0000 | 0.2500 | 1.0000 | 1 | Bebop emerged in Harlem and 52nd Street [103] and was created by Charlie Parker, Dizzy Gillespie, Thelonious Monk, and K |
| q17 | answerable | answered | 1.0000 | 0.5000 | 1.0000 | 2 | A book spine is rounded by rolling a heavy hammer along the spine ridge from centre to ends [30], and a book press or st |
| q18 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q19 | answerable | answered | 1.0000 | 0.5000 | 1.0000 | 1 | If thunder is heard while hiking in mountains, you must vacate ridges and summits immediately and descend at least 100 m |
| q20 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | A tenon should be about one third of the thickness of a 40 millimetre leg, which is 12 to 14 millimetres [160]; a drawbo |
| q21 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | [99] |
| q22 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | Acorn barnacles feed by kicking food into their mouths with feathery legs when submerged [149]. |
| q23 | answerable | answered | 1.0000 | 1.0000 | 1.0000 | 1 | 60 to 80 kilometres a day is a solid touring day [25], which makes loaded bicycle touring climbs rideable [25]. |
| q24 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q25 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q26 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q27 | answerable | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q28 | multi_hop | answered | 1.0000 | 1.0000 | 1.0000 | 2 | Refrigerated starters should be fed twice before baking: once the evening before and again the next morning about eight  |
| q29 | multi_hop | abstained | 0.5000 | 0.5000 | not_measured | 0 | no_valid_citations |
| q30 | multi_hop | answered | 1.0000 | 0.5000 | 1.0000 | 2 | Sunny-16 gives correct exposure on a bright day by setting f/16 at a shutter speed equal to the film's ISO [70]. Because |
| q31 | multi_hop | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q32 | multi_hop | answered | 1.0000 | 1.0000 | 1.0000 | 3 | Place the router centrally, elevated, and away from metal filing cabinets, aquariums, and thick concrete [88]; first tes |
| q33 | multi_hop | abstained | 1.0000 | 0.5000 | not_measured | 0 | no_valid_citations |
| q34 | multi_hop | answered | 1.0000 | 1.0000 | 0.0000 | 4 | Soil should be warm to 10 degrees Celsius before sowing beans [154]. Test holes should drain in one to three hours [153] |
| q35 | multi_hop | abstained | 1.0000 | 1.0000 | not_measured | 0 | no_valid_citations |
| q36 | multi_hop | abstained | 0.5000 | 0.5000 | not_measured | 0 | no_valid_citations |
| q37 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | no_valid_citations |
| q38 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q39 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q40 | unanswerable | answered | not_measured | not_measured | 0.0000 | 1 | The railway never arrived [60]. |
| q41 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q42 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q43 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q44 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
| q45 | unanswerable | abstained | not_measured | not_measured | not_measured | 0 | low_relevance |
