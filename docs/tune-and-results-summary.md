# Tune & Results Summary (pruned 2026-12-19)

Generated before deleting generated outputs (`runs/`, legacy qwen4 tune/results
files, failed/orphan tune files). The three Muse Glimmer tune files are kept on
disk (gitignored) because Phase 2 runs need their `best_payload`.

## Phase 1 tunes (`tune/*.json`)

| Tag | Backend | Best config | Decode tok/s | Turn s | Resident MiB | Rows |
|---|---|---|---:|---:|---:|---:|
| muse_glimmer_15_30b_atomic_iq3_s | unsloth | moe=0 gl=99 kv=f16 spec=ngram draft=None load=mmap t=6/None | 49.1 | 17.078 | 12097 | 11 |
| muse_glimmer_15_30b_atomic_iq3_xxs | unsloth | moe=0 gl=99 kv=f16 spec=ngram draft=None load=auto t=6/None | 60.7 | 14.099 | 10780 | 11 |
| muse_glimmer_15_30b_ud_q4_k_xl | unsloth | moe=0 gl=45 kv=f16 spec=ngram draft=None load=mmap t=12/16 | 11.2 | 78.155 | 12958 | 26 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_xxs_strata (deleted) | strata | moe=0 gl=99 kv=f16 spec=mtp draft=3 load=mmap t=6/None reserve=3584 | 161.8 | 6.172 | 12728 | 15 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_xxs_strata_65k (deleted) | strata | moe=0 gl=99 kv=f16 spec=mtp draft=4 load=mmap t=6/None reserve=3584 | 169.3 | 6.113 | 12742 | 15 |
| qwen4_35b_a3b_daslab_gsq_rco_q3_k_xxs (deleted) | llamacpp | moe=0 gl=99 kv=q8_0 spec=none draft=None load=mmap t=6/None | 86.4 | 16.494 | 13196 | 10 |
| qwen4_35b_a3b_daslab_gsq_rco_q3_k_xxs_65k (deleted) | llamacpp | moe=0 gl=99 kv=q8_0 spec=none draft=None load=mmap t=6/None | 84.6 | 16.68 | 12850 | 10 |
| qwen4_35b_a3b_ud_iq4_xs_llamacpp (FAILED, deleted) | llamacpp | best=None; fastest observed=None tok/s | - | - | - | 11 |
| qwen4_35b_a3b_ud_iq4_xs_llamacpp_65k.partial (ORPHAN PARTIAL, deleted) | - | - | - | - | - | 8 |
| qwen4_35b_a3b_ud_iq4_xs_strata (deleted) | strata | moe=0 gl=99 kv=k8v4 spec=none draft=None load=mmap t=6/None reserve=2880 | 81.0 | 11.988 | 13263 | 16 |
| qwen4_35b_a3b_ud_iq4_xs_strata_65k (deleted) | strata | moe=0 gl=99 kv=q8_0 spec=mtp draft=4 load=mmap t=6/None reserve=2752 | 100.2 | 9.954 | 13294 | 19 |
| qwen4_35b_a3b_ud_iq4_xs_strata_65k_k8v4 (deleted) | strata | moe=0 gl=99 kv=k8v4 spec=none draft=None load=mmap t=6/None reserve=3072 | 61.2 | 15.121 | 12966 | 5 |
| qwen4_35b_a3b_ud_iq4_xs_strata_k8v4 (FAILED, deleted) | strata | best=None; fastest observed=54.8 tok/s | - | - | - | 6 |

## Phase 2 results (`results/*.jsonl`, all deleted after summarising)

| Tag | Model | Score | Solved | Decode med tok/s | n | Suite |
|---|---|---:|---:|---:|---:|---|
| qwen4_35b_a3b_daslab_gsq_rco_iq2_s | ref:af3aa952815db588e5956f410f0ecb68 | 88.8% | 77.8% | 131.3 | 36 | v4 |
| qwen4_35b_a3b_daslab_gsq_rco_iq2_s_strata | qwen4-35b-a3b-gsq-rco-iq2_s | 90.4% | 77.8% | 184.0 | 36 | v4 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_s_strata_65k | qwen4-35b-a3b-gsq-rco-iq3_s | 86.6% | 72.2% | 141.4 | 36 | v4 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_s_strata_65k_kv8_high | qwen4-35b-a3b-gsq-rco-iq3_s | 87.5% | 70.0% | 105.0 | 10 | v4 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_xxs_strata | qwen4-35b-a3b-gsq-rco-iq3_xxs | 94.8% | 83.3% | 159.75 | 36 | v4 |
| qwen4_35b_a3b_daslab_gsq_rco_iq3_xxs_strata_65k | qwen4-35b-a3b-gsq-rco-iq3_xxs | 92.2% | 77.8% | 148.25 | 36 | v4 |
| qwen4_35b_a3b_heretic_v3_iq2_s | ref:4abae8615c185473be297e761e3960fa | 90.9% | 77.8% | 99.30000000000001 | 36 | v4 |
| qwen4_35b_a3b_ora_2_6bpw | ref:6ac5af5c6df343b2fbc5c0440c563926 | 90.2% | 77.8% | 137.95 | 36 | v4 |
| qwen4_35b_a3b_ora_2_6bpw_dense5_lora | ref:8fef065449bde32236ceb201e0e3d297 | 90.9% | 75.0% | 131.65 | 36 | v4 |
| qwen4_35b_a3b_ora_2_6bpw_dense_pi_lora | ref:554700c8d267b1ae7453f2198e100e0c | 93.7% | 80.6% | 131.35000000000002 | 36 | v4 |
| qwen4_35b_a3b_ora_3_5bpw | ref:96bb3501f16090a63d7fac1dbbeecb52 | 86.0% | 77.8% | 74.1 | 36 | v4 |
| qwen4_35b_a3b_ud_iq4_xs_strata | qwen4-35b-a3b-ud-iq4_xs | 94.4% | 83.3% | 81.30000000000001 | 36 | v4 |
| qwen4_35b_a3b_ud_iq4_xs_strata_64k | qwen4-35b-a3b-ud-iq4_xs | 88.6% | 80.0% | 77.15 | 10 | v4 |
| qwen4_35b_a3b_ud_iq4_xs_strata_65k | qwen4-35b-a3b-ud-iq4_xs | 95.7% | 86.1% | 86.8 | 36 | v4 |
| swift_qwen4_35b_a3b_iq2_xxs | ref:a9c4029e713b81354a729341ef83bd79 | 77.1% | 66.7% | 97.25 | 36 | v4 |
