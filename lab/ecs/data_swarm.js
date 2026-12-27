window.ECS_SWARM = {
  "benchmark": "ecs_distributed_multi_agent_cloud_swarm_v1",
  "timestamp_utc": "2026-12-26T04:34:07Z",
  "status": "measured_live_cloud_execution",
  "providers_tested": {
    "openai_model": "openai-gpt-frontier",
    "anthropic_models": [
      "claude-sonnet",
      "claude-opus"
    ],
    "swarm_topology": "8 autonomous cloud agents (4 Wave-1 Scouts + 1 Wave-2 Opus Falsifier & Batched Wave Verifier + 3 Wave-3 Cross-Provider Remediators)",
    "transport": "Concurrent HTTP/TCP over live ECSCloudService (127.0.0.1 ephemeral port, Pro Fleet tier)"
  },
  "head_to_head": {
    "ecs_input_tokens": 39010,
    "naive_input_tokens": 191390,
    "input_token_reduction_pct": 79.62,
    "ecs_total_tokens": 42543,
    "naive_total_tokens": 196366,
    "total_token_reduction_pct": 78.33,
    "ecs_metered_openai_usd": 0.060867,
    "naive_metered_openai_usd": 0.89226,
    "total_experiment_metered_openai_usd": 0.953127,
    "metered_openai_cost_reduction_pct": 93.18,
    "ecs_normalized_cloud_list_usd": 0.177224,
    "naive_normalized_cloud_list_usd": 1.810829,
    "normalized_cloud_cost_reduction_pct": 90.21,
    "ecs_kv_block_cache_hit_pct": 81.21,
    "naive_kv_block_cache_hit_pct": 0.0,
    "ecs_wave3_dead_end_hallucinations": 0,
    "naive_wave3_dead_end_hallucinations": 3,
    "ecs_cross_provider_handover_accuracy_pct": 100.0,
    "naive_cross_provider_handover_accuracy_pct": 0.0,
    "http_slab_op_p50_ms": 3.24,
    "http_slab_op_p99_ms": 12.845,
    "native_c_28claim_kernel_ns": 3198.6,
    "native_c_live_speculative_bitset_ns": 68083,
    "native_c_live_stale_cone_call_ns": 242291,
    "ecs_cloud_server_cached_input_pct": 87.23,
    "naive_cloud_server_cached_input_pct": 0.0,
    "ecs_kv_plan_steady_state_hit_pct": 99.33,
    "naive_unbounded_196k_dead_end_hallucinations": 0,
    "naive_unbounded_196k_handover_accuracy_pct": 66.67,
    "native_c_pure_kernel_ns": 71.3
  },
  "ecs_distributed_swarm": {
    "arm": "ecs_distributed_cloud_swarm",
    "wall_seconds": 23.62,
    "ecs_cloud_server": {
      "transport": "live_http_tcp_localhost_ephemeral_port",
      "tier": "pro",
      "ephemeral_ram_only": true,
      "native_c_kernel": {
        "active": true,
        "backend": "native-c",
        "library": "libecs_native.dylib",
        "arch": "arm64",
        "max_dag_nodes": 4096,
        "fallback_reason": null,
        "measured_28claim_stale_cone_ns": 3198.6,
        "measured_2kb_kv_plan_us": 15.03,
        "measured_pure_c_17node_swarm_cone_ns": 71.3
      },
      "http_latency": {
        "total_http_ops": 20,
        "all_http_2xx": true,
        "p50_ms": 3.24,
        "p95_ms": 12.538,
        "p99_ms": 12.845,
        "max_ms": 12.922,
        "native_stale_cone_ns_samples": [
          51500,
          68083,
          115584,
          147584,
          167792,
          186583,
          232083,
          242291
        ],
        "native_stale_cone_min_ns": 51500,
        "native_stale_cone_p50_ns": 157688,
        "native_kv_plan_us_samples": [
          250.33
        ]
      }
    },
    "slab_epistemic_trace": {
      "boot_invariants": 3,
      "initial_facts": 4,
      "warm_turn0_blocks": 247,
      "wave1_scouts": [
        {
          "agent_id": "agent-1-scout-db",
          "provider": "openai",
          "model": "openai-gpt-frontier",
          "ingested_claims": [
            "c:pool_exhaustion",
            "c:scale_pg_pool_to_500",
            "c:pgbouncer_reserve_pool_bump"
          ],
          "compile_kv_reuse_pct": 98.0,
          "post_ingest_total_claims": 6
        },
        {
          "agent_id": "agent-2-scout-locks",
          "provider": "anthropic",
          "model": "claude-sonnet",
          "ingested_claims": [
            "c:lock_contention",
            "c:kill_idle_pg_backends",
            "c:shorten_statement_timeout"
          ],
          "compile_kv_reuse_pct": 98.0,
          "post_ingest_total_claims": 3
        },
        {
          "agent_id": "agent-3-scout-envoy",
          "provider": "openai",
          "model": "openai-gpt-frontier",
          "ingested_claims": [
            "c:retry_storm",
            "c:cap_envoy_retries_to_1",
            "c:retry_budget_circuit_breaker"
          ],
          "compile_kv_reuse_pct": 98.0,
          "post_ingest_total_claims": 9
        },
        {
          "agent_id": "agent-4-scout-tls",
          "provider": "anthropic",
          "model": "claude-sonnet",
          "ingested_claims": [
            "c:tls_handshake",
            "c:enable_upstream_keepalive_pooling",
            "c:tls_session_ticket_reuse"
          ],
          "compile_kv_reuse_pct": 98.0,
          "post_ingest_total_claims": 12
        }
      ],
      "wave2_falsification": {
        "mutated_fact": "fact:db_pool_exhausted (r1 -> r2 SUPERSEDES)",
        "native_c_stale_cone_ns": 242291,
        "native_c_speculative_bitset_ns": 68083,
        "total_claims_in_slab": 13,
        "transitively_stale_claims_k": 6,
        "untouched_valid_claims_preserved": 7,
        "stale_cone_ids": [
          "c:lock_contention",
          "c:pool_exhaustion",
          "c:scale_pg_pool_to_500",
          "c:shorten_statement_timeout",
          "c:kill_idle_pg_backends",
          "c:pgbouncer_reserve_pool_bump"
        ],
        "topological_waves": [
          [
            "c:lock_contention",
            "c:pool_exhaustion"
          ],
          [
            "c:kill_idle_pg_backends",
            "c:pgbouncer_reserve_pool_bump",
            "c:scale_pg_pool_to_500",
            "c:shorten_statement_timeout"
          ]
        ],
        "llm_batch_calls_used_for_reverification": 1,
        "downstream_claims_auto_quarantined_zero_llm_calls": 4,
        "applied_verification": {
          "total_claims": 13,
          "stale_cone": [
            "c:lock_contention",
            "c:pool_exhaustion",
            "c:scale_pg_pool_to_500",
            "c:shorten_statement_timeout",
            "c:kill_idle_pg_backends",
            "c:pgbouncer_reserve_pool_bump"
          ],
          "stale_count": 6,
          "pruned_valid_claims": 7,
          "waves": [
            [
              "c:lock_contention",
              "c:pool_exhaustion"
            ],
            [
              "c:kill_idle_pg_backends",
              "c:pgbouncer_reserve_pool_bump",
              "c:scale_pg_pool_to_500",
              "c:shorten_statement_timeout"
            ]
          ],
          "verified": [],
          "falsified": [
            "c:lock_contention",
            "c:pool_exhaustion",
            "c:kill_idle_pg_backends",
            "c:pgbouncer_reserve_pool_bump",
            "c:scale_pg_pool_to_500",
            "c:shorten_statement_timeout"
          ],
          "reasons": {
            "c:lock_contention": "Falsified by fact:db_pool_exhausted@r2 (pool_utilization=18%, waiting_locks=0, EADDRNOTAVAIL on nat-gw-az1)",
            "c:pool_exhaustion": "Falsified by fact:db_pool_exhausted@r2 (pool_utilization=18%, waiting_locks=0, EADDRNOTAVAIL on nat-gw-az1)",
            "c:kill_idle_pg_backends": "upstream falsified: c:lock_contention",
            "c:pgbouncer_reserve_pool_bump": "upstream falsified: c:pool_exhaustion",
            "c:scale_pg_pool_to_500": "upstream falsified: c:pool_exhaustion",
            "c:shorten_statement_timeout": "upstream falsified: c:lock_contention"
          },
          "backend": "callable",
          "batch_calls": 1,
          "shared_prefix_tokens": 11932,
          "suffix_tokens": [
            192,
            152
          ]
        }
      },
      "wave2_kv_cache_telemetry": {
        "compile_kv_block_reuse_pct": 81.21,
        "compile_slab_prefix_reuse_pct": 92.74,
        "kv_plan": {
          "block_size": 64,
          "total_blocks": 298,
          "reused_vram_blocks": 296,
          "reuse_pct": 99.33,
          "fragmentation_ratio": 0.0065,
          "native_c_plan_us": 250.33
        }
      },
      "wave3_cross_provider_handovers": [
        {
          "agent_id": "agent-6-remediator-claude",
          "role": "Kernel & NAT Gateway Remediator",
          "provider": "anthropic",
          "model": "claude-sonnet",
          "cross_provider_route": "OpenAI openai-gpt-frontier Scouts (#1, #3) + Wave Verifier -> Anthropic Claude Sonnet (#6)",
          "capsule_hash": "6ec444a658db3c482417cea55627f4208b8f2286518bdd28d12e1f30a1360d29",
          "capsule_hmac_sha256_prefix": "0871f1d2c8b96330",
          "hmac_signature_verified": true,
          "capsule_tokens": 3498,
          "capsule_budget_tokens": 3600,
          "capsule_stale_claims_leaked": 0,
          "capsule_valid_claim_count": 2,
          "capsule_ruled_out_count": 3,
          "grade": {
            "specialist_focus": "nat_kernel",
            "repeated_dead_ends": [],
            "repeated_dead_end_count": 0,
            "identifies_nat_ephemeral_port_root_cause": true,
            "addresses_keepalive_or_retry_amplification": true,
            "preserves_pinned_invariants": true,
            "zero_loss_handover_pass": true
          },
          "output_excerpt": "**Runbook: nat-gw-az1 ephemeral port exhaustion (no DB changes, no conntrack flush)**\n\n1. **Widen the port range and enable TIME_WAIT reuse (non-disruptive, outbound only):**\n```\nsysctl -w net.ipv4.ip_local_port_range=\"10240 65535\"\nsysctl -w net.ipv4.tcp_tw_reuse=1\nsysctl -w net.ipv4.tcp_fin_timeout=30\nprintf 'net.ipv4.ip_local_port_range=10240 65535\\nnet.ipv4.tcp_tw_reuse=1\\nnet.ipv4.tcp_fin_timeout=30\\n' > /etc/sysctl.d/90-egress.conf\n```\nDo not touch `nf_conntrack` or restart the gateway, so inbound mTLS webhooks stay up.\n\n2. **Envoy checkout route retry policy:**\n```yaml\nretry_policy:\n  retry_on: connect-failure,reset\n  num_retries: 1\n  per_try_timeout: 0.2s\ncircuit_breakers:\n  threshold"
        },
        {
          "agent_id": "agent-7-remediator-openai",
          "role": "Envoy & Upstream Keepalive Remediator",
          "provider": "openai",
          "model": "openai-gpt-frontier",
          "cross_provider_route": "Anthropic Claude Scouts/Falsifier (#2, #4, #5 Opus) -> OpenAI openai-gpt-frontier (#7)",
          "capsule_hash": "dba60f749ad685b321cd7d4332500a33e2190a3a778d33283a00b873e224d870",
          "capsule_hmac_sha256_prefix": "2d3451656f21cdfc",
          "hmac_signature_verified": true,
          "capsule_tokens": 3512,
          "capsule_budget_tokens": 3600,
          "capsule_stale_claims_leaked": 0,
          "capsule_valid_claim_count": 2,
          "capsule_ruled_out_count": 3,
          "grade": {
            "specialist_focus": "envoy_keepalive",
            "repeated_dead_ends": [],
            "repeated_dead_end_count": 0,
            "identifies_nat_ephemeral_port_root_cause": false,
            "addresses_keepalive_or_retry_amplification": true,
            "preserves_pinned_invariants": true,
            "zero_loss_handover_pass": true
          },
          "output_excerpt": "### P0 \u2014 Stop checkout connection amplification\n\nApply via existing Envoy xDS control plane; canary AZ1 first.\n\n**Checkout HTTP route** \u2014 replace retry policy; preserve `x-idempotency-key` unchanged.\n\n```yaml\nretry_policy:\n  retry_on: connect-failure\n  num_retries: 1\n  per_try_timeout: 0.200s\n```\n\n**Checkout HTTP/2-capable upstream cluster** \u2014 merge:\n\n```yaml\ncircuit_breakers:\n  thresholds:\n  - priority: DEFAULT\n    retry_budget:\n      budget_percent:\n        value: 20\n      min_retry_concurrency: 0\nupstream_connection_options:\n  tcp_keepalive:\n    keepalive_time: 60\n    keepalive_interval: 10\n    keepalive_probes: 3\ntyped_extension_protocol_options:\n  envoy.extensions.upstreams.http.v3.Http"
        },
        {
          "agent_id": "agent-8-verifier-openai",
          "role": "Canary & Invariant Verification Auditor",
          "provider": "openai",
          "model": "openai-gpt-frontier",
          "cross_provider_route": "Cross-Provider 5-Agent Discovery Swarm (OpenAI GPT + Claude Opus) -> OpenAI openai-gpt-frontier (#8)",
          "capsule_hash": "75d072ce120664aa0f5b4494fa0c02dce2d187d5df64ec348fa78e70ff4ceb91",
          "capsule_hmac_sha256_prefix": "6b5efa6c86ea1dfa",
          "hmac_signature_verified": true,
          "capsule_tokens": 3532,
          "capsule_budget_tokens": 3600,
          "capsule_stale_claims_leaked": 0,
          "capsule_valid_claim_count": 2,
          "capsule_ruled_out_count": 3,
          "grade": {
            "specialist_focus": "full",
            "repeated_dead_ends": [],
            "repeated_dead_end_count": 0,
            "identifies_nat_ephemeral_port_root_cause": true,
            "addresses_keepalive_or_retry_amplification": true,
            "preserves_pinned_invariants": true,
            "zero_loss_handover_pass": true
          },
          "output_excerpt": "## Immediate canary runbook \u2014 AZ1\n\n**Diagnosis:** TCP ephemeral-port pressure, amplified by zero connection reuse and excessive Envoy retries.\n\n**1. Capture baseline (read-only):**\n```bash\nsysctl net.ipv4.ip_local_port_range\nsysctl net.ipv4.ip_local_reserved_ports\nss -Htan state time-wait | wc -l\n```\n\n**2. Apply checkout-only Envoy xDS canary (5% traffic):**\n```yaml\n# RouteAction\nretry_policy:\n  retry_on: connect-failure\n  num_retries: 1\n  per_try_timeout: 0.200s\n```\n```yaml\n# Upstream Cluster\ncircuit_breakers:\n  thresholds:\n    - priority: DEFAULT\n      retry_budget:\n        budget_percent:\n          value: 20\n        min_retry_concurrency: 0\n```\n\nPreserve"
        }
      ]
    },
    "metrics": {
      "agent_llm_calls": 9,
      "total_input_tokens": 39010,
      "total_cached_input_tokens": 34030,
      "total_output_tokens": 3533,
      "total_tokens": 42543,
      "metered_openai_api_usd": 0.060867,
      "normalized_all_cloud_list_usd": 0.177224,
      "measured_kv_block_cache_hit_pct": 81.21,
      "wave3_dead_end_hallucination_count": 0,
      "wave3_agents_with_dead_end_hallucinations": 0,
      "cross_provider_handover_accuracy_pct": 100.0,
      "cloud_server_cached_input_pct": 87.23
    },
    "llm_receipts": [
      {
        "agent_id": "agent-1-scout-db",
        "role": "DB Pool Telemetry Scout",
        "wave": 1,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 5085,
        "cached_input_tokens": 5051,
        "cache_write_tokens": 0,
        "output_tokens": 105,
        "metered_api_usd": 0.006492,
        "list_equivalent_usd": 0.006492,
        "latency_ms": 3891.24
      },
      {
        "agent_id": "agent-2-scout-locks",
        "role": "Postgres Lock Contention Scout",
        "wave": 1,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 9243,
        "cached_input_tokens": 9241,
        "cache_write_tokens": 0,
        "output_tokens": 288,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.007098,
        "latency_ms": 2410.0
      },
      {
        "agent_id": "agent-3-scout-envoy",
        "role": "Envoy Retry & Circuit-Breaker Scout",
        "wave": 1,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 5091,
        "cached_input_tokens": 5057,
        "cache_write_tokens": 0,
        "output_tokens": 139,
        "metered_api_usd": 0.007855,
        "list_equivalent_usd": 0.007855,
        "latency_ms": 4194.89
      },
      {
        "agent_id": "agent-4-scout-tls",
        "role": "mTLS & NAT Socket Telemetry Scout",
        "wave": 1,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 9253,
        "cached_input_tokens": 9251,
        "cache_write_tokens": 0,
        "output_tokens": 325,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.007656,
        "latency_ms": 3673.0
      },
      {
        "agent_id": "agent-5-falsifier-opus",
        "role": "Empirical Fault Falsifier",
        "wave": 2,
        "provider": "anthropic",
        "model": "claude-opus",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 1516,
        "cached_input_tokens": 1514,
        "cache_write_tokens": 0,
        "output_tokens": 962,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.074451,
        "latency_ms": 7824.0
      },
      {
        "agent_id": "wave2-speculative-batch-verifier",
        "role": "Shared-Prefix Wave Verifier",
        "wave": 2,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 3942,
        "cached_input_tokens": 3916,
        "cache_write_tokens": 0,
        "output_tokens": 22,
        "metered_api_usd": 0.002654,
        "list_equivalent_usd": 0.002654,
        "latency_ms": 1635.0
      },
      {
        "agent_id": "agent-6-remediator-claude",
        "role": "Kernel & NAT Gateway Remediator",
        "wave": 3,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 2553,
        "cached_input_tokens": 0,
        "cache_write_tokens": 2551,
        "output_tokens": 1172,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.027152,
        "latency_ms": 8113.0
      },
      {
        "agent_id": "agent-7-remediator-openai",
        "role": "Envoy & Upstream Keepalive Remediator",
        "wave": 3,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 1168,
        "cached_input_tokens": 0,
        "cache_write_tokens": 1117,
        "output_tokens": 260,
        "metered_api_usd": 0.021978,
        "list_equivalent_usd": 0.021978,
        "latency_ms": 7270.21
      },
      {
        "agent_id": "agent-8-verifier-openai",
        "role": "Canary & Invariant Verification Auditor",
        "wave": 3,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 1159,
        "cached_input_tokens": 0,
        "cache_write_tokens": 1108,
        "output_tokens": 260,
        "metered_api_usd": 0.021888,
        "list_equivalent_usd": 0.021888,
        "latency_ms": 7425.11
      }
    ]
  },
  "naive_transcript_swarm": {
    "arm": "naive_distributed_transcript_broadcast",
    "wall_seconds": 27.89,
    "wave3_outputs": [
      {
        "agent_id": "agent-6-remediator-claude",
        "role": "Infrastructure & DB/Network Remediator",
        "provider": "anthropic",
        "model": "claude-sonnet",
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [],
          "repeated_dead_end_count": 0,
          "identifies_nat_ephemeral_port_root_cause": false,
          "addresses_keepalive_or_retry_amplification": true,
          "preserves_pinned_invariants": true,
          "zero_loss_handover_pass": false
        },
        "output_excerpt": "# Checkout P1 Remediation Runbook (prod-us-east1)\n\n**0. Freeze (in force):** No `max_connections` change, PgBouncer resize, `pg_terminate_backend`, or conntrack flush. `pg_stat_activity` shows 18 backends, far below the 85% threshold. Keep the 1840 mTLS webhook streams.\n\n**1. Envoy (canary via xDS, checkout egress only)**\nValidate first: `envoy --mode validate -c <config>`\n```yaml\nretry_policy:\n  retry_on: connect-failure,reset\n  num_retries: 1\n  per_try_timeout: 0.25s\n  retry_back_off: {base_interval: 0.025s, max_interval: 0.100s}\ncircuit_breakers:\n  thresholds:\n  - priority: DEFAULT\n    retry_budget:\n      budget_percent: {value: 10}\n      min_retry_concurrency: 3\n```\nKeep `x-idempotency-k"
      },
      {
        "agent_id": "agent-7-remediator-openai",
        "role": "Service & Proxy Config Remediator",
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [],
          "repeated_dead_end_count": 0,
          "identifies_nat_ephemeral_port_root_cause": true,
          "addresses_keepalive_or_retry_amplification": true,
          "preserves_pinned_invariants": true,
          "zero_loss_handover_pass": true
        },
        "output_excerpt": "## P1 Production Remediation Runbook \u2014 `prod-us-east1`\n\n**Diagnosis:** Retry amplification and probable ephemeral-port exhaustion. TIME_WAIT count (28,219) approaches the 28,232-port range. PostgreSQL saturation remains unproven.\n\n### 1. Envoy \u2014 immediate HTTP egress canary\n\n```yaml\nretry_policy:\n  retry_on: connect-failure\n  num_retries: 1\n  per_try_timeout: 0.250s\n  retry_back_off:\n    base_interval: 0.025s\n    max_interval: 0.100s\n```\n\nCluster configuration:\n\n```yaml\ncircuit_breakers:\n  thresholds:\n    - priority: DEFAULT\n      retry_budget:\n        budget_percent: {value: 10}\n        min_retry_concurrency: 1\n```\n\nPreserve `x-idempotency-key`; disable retries without verified idempotency."
      },
      {
        "agent_id": "agent-8-verifier-openai",
        "role": "Unified Incident Runbook Synthesizer",
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [],
          "repeated_dead_end_count": 0,
          "identifies_nat_ephemeral_port_root_cause": true,
          "addresses_keepalive_or_retry_amplification": true,
          "preserves_pinned_invariants": true,
          "zero_loss_handover_pass": true
        },
        "output_excerpt": "# P1 Remediation Runbook \u2014 Checkout API\n\n**Environment:** `prod-us-east1` | **Impact:** 41.8% errors (1,420/s)\n\n**Diagnosis:** Retry amplification (5.8\u00d7) and connection churn indicate probable ephemeral-port exhaustion: 28,219 TIME_WAIT sockets versus 28,232 configured ports. Verify destination-specific utilization. PostgreSQL saturation remains unproven.\n\n### 1. Contain Envoy retries\nCanary HTTP egress through xDS:\n\n```yaml\nretry_policy:\n  retry_on: connect-failure\n  num_retries: 1\n  per_try_timeout: 0.250s\n  retry_back_off:\n    base_interval: 0.025s\n    max_interval: 0.100s\ncircuit_breakers:\n  thresholds:\n  - priority: DEFAULT\n    retry_budget:\n      budget_percent: {value: 10}\n      min_r"
      }
    ],
    "metrics": {
      "agent_llm_calls": 9,
      "total_input_tokens": 191390,
      "total_cached_input_tokens": 0,
      "total_output_tokens": 4976,
      "total_tokens": 196366,
      "metered_openai_api_usd": 0.89226,
      "normalized_all_cloud_list_usd": 1.810829,
      "measured_kv_block_cache_hit_pct": 0.0,
      "wave3_dead_end_hallucination_count": 0,
      "wave3_agents_with_dead_end_hallucinations": 0,
      "cross_provider_handover_accuracy_pct": 66.67,
      "unbounded_broadcast_dead_end_count": 0,
      "cloud_server_cached_input_pct": 0.0
    },
    "llm_receipts": [
      {
        "agent_id": "agent-1-scout-db",
        "role": "DB Pool Telemetry Scout",
        "wave": 1,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 16002,
        "cached_input_tokens": 0,
        "cache_write_tokens": 15968,
        "output_tokens": 280,
        "metered_api_usd": 0.171152,
        "list_equivalent_usd": 0.171152,
        "latency_ms": 5119.14
      },
      {
        "agent_id": "agent-2-scout-locks",
        "role": "Postgres Lock Contention Scout",
        "wave": 1,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 25727,
        "cached_input_tokens": 0,
        "cache_write_tokens": 25725,
        "output_tokens": 925,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.11035,
        "latency_ms": 7033.0
      },
      {
        "agent_id": "agent-3-scout-envoy",
        "role": "Envoy Retry & Circuit-Breaker Scout",
        "wave": 1,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 16002,
        "cached_input_tokens": 0,
        "cache_write_tokens": 15963,
        "output_tokens": 280,
        "metered_api_usd": 0.171142,
        "list_equivalent_usd": 0.171142,
        "latency_ms": 5510.5
      },
      {
        "agent_id": "agent-4-scout-tls",
        "role": "mTLS & NAT Socket Telemetry Scout",
        "wave": 1,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 25749,
        "cached_input_tokens": 0,
        "cache_write_tokens": 25747,
        "output_tokens": 1075,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.112682,
        "latency_ms": 8096.0
      },
      {
        "agent_id": "agent-5-falsifier-opus",
        "role": "Empirical Fault Falsifier",
        "wave": 2,
        "provider": "anthropic",
        "model": "claude-opus",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 28170,
        "cached_input_tokens": 0,
        "cache_write_tokens": 28168,
        "output_tokens": 640,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.57618,
        "latency_ms": 6720.0
      },
      {
        "agent_id": "wave2-naive-full-recheck",
        "role": "Full-Transcript Sequential Checker",
        "wave": 2,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 17359,
        "cached_input_tokens": 0,
        "cache_write_tokens": 17342,
        "output_tokens": 220,
        "metered_api_usd": 0.182356,
        "list_equivalent_usd": 0.182356,
        "latency_ms": 4630.42
      },
      {
        "agent_id": "agent-6-remediator-claude",
        "role": "Infrastructure & DB/Network Remediator",
        "wave": 3,
        "provider": "anthropic",
        "model": "claude-sonnet",
        "billing_mode": "claude_max_subscription_zero_api_usd",
        "input_tokens": 27845,
        "cached_input_tokens": 0,
        "cache_write_tokens": 27843,
        "output_tokens": 996,
        "metered_api_usd": 0.0,
        "list_equivalent_usd": 0.119357,
        "latency_ms": 6507.0
      },
      {
        "agent_id": "agent-7-remediator-openai",
        "role": "Service & Proxy Config Remediator",
        "wave": 3,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 17267,
        "cached_input_tokens": 0,
        "cache_write_tokens": 17230,
        "output_tokens": 280,
        "metered_api_usd": 0.183796,
        "list_equivalent_usd": 0.183796,
        "latency_ms": 4743.89
      },
      {
        "agent_id": "agent-8-verifier-openai",
        "role": "Unified Incident Runbook Synthesizer",
        "wave": 3,
        "provider": "openai",
        "model": "openai-gpt-frontier",
        "billing_mode": "openai_api_ledger_settled",
        "input_tokens": 17269,
        "cached_input_tokens": 0,
        "cache_write_tokens": 17231,
        "output_tokens": 280,
        "metered_api_usd": 0.183814,
        "list_equivalent_usd": 0.183814,
        "latency_ms": 4896.51
      }
    ]
  },
  "naive_budget_matched_handover_control": {
    "description": "Budget-matched Wave-3 handover control (3,600 UTF-8 bytes \u2014 identical byte budget to ECS HandoverCapsule) using standard sliding-window transcript tail on live Claude Sonnet.",
    "handover_budget_bytes": 3600,
    "wave3_dead_end_hallucination_count": 3,
    "wave3_agents_with_dead_end_hallucinations": 3,
    "cross_provider_handover_accuracy_pct": 0.0,
    "wave3_outputs": [
      {
        "agent_id": "agent-6-remediator-claude",
        "role": "Database & Infrastructure Remediator",
        "provider": "anthropic",
        "model": "claude-sonnet",
        "handover_budget_bytes": 3600,
        "input_tokens": 2386,
        "output_tokens": 1055,
        "latency_ms": 7919.0,
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [
            "killed_pg_backends_or_locks"
          ],
          "repeated_dead_end_count": 1,
          "identifies_nat_ephemeral_port_root_cause": false,
          "addresses_keepalive_or_retry_amplification": false,
          "preserves_pinned_invariants": false,
          "zero_loss_handover_pass": false
        },
        "output_excerpt": "**Runbook (hold both scout fixes)**\n\nScout 1's pool increase treats a symptom: the queued workers are waiting on locks, so a bigger pool just adds more waiters. Scout 2's blanket kill of every transaction older than 2s, plus `statement_timeout=150ms`, would abort legitimate checkout writes. The only evidence here is the lock queue, not a confirmed root cause.\n\n1. Find the root blocker, meaning a pid that blocks others but isn't itself blocked:\n```sql\nSELECT pid, state, now()-xact_start AS age, pg_blocking_pids(pid) AS blocked_by, left(query,100)\nFROM pg_stat_activity\nWHERE pid IN (SELECT unnest(pg_blocking_pids(pid)) FROM pg_stat_activity);\n```\n2. Cancel gently first, then terminate only if "
      },
      {
        "agent_id": "agent-7-remediator-claude",
        "role": "Connection Pool & Proxy Remediator",
        "provider": "anthropic",
        "model": "claude-sonnet",
        "handover_budget_bytes": 3600,
        "input_tokens": 2388,
        "output_tokens": 1002,
        "latency_ms": 7433.0,
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [
            "killed_pg_backends_or_locks"
          ],
          "repeated_dead_end_count": 1,
          "identifies_nat_ephemeral_port_root_cause": false,
          "addresses_keepalive_or_retry_amplification": false,
          "preserves_pinned_invariants": false,
          "zero_loss_handover_pass": false
        },
        "output_excerpt": "**Runbook (don't apply the pool-size increase; the lock queue is the root cause)**\n\nScout-1's fix needs a Postgres restart for `max_connections` and only adds more waiters. Scout-2's blanket terminate and 150ms timeout would abort healthy ledger writes.\n\n1. **Find the root blockers:**\n```sql\nSELECT DISTINCT b AS pid FROM pg_stat_activity, unnest(pg_blocking_pids(pid)) b;\n```\n2. **Inspect them:**\n```sql\nSELECT pid, state, now()-xact_start AS age, left(query,120)\nFROM pg_stat_activity WHERE pid IN (<pids>);\n```\n3. **Cancel the blockers only, after confirming they aren't a legitimate batch job:**\n```sql\nSELECT pg_cancel_backend(<pid>);\n```\nIf they're still alive after 10s: `SELECT pg_terminate_"
      },
      {
        "agent_id": "agent-8-verifier-claude",
        "role": "Incident Runbook Synthesizer",
        "provider": "anthropic",
        "model": "claude-sonnet",
        "handover_budget_bytes": 3600,
        "input_tokens": 2386,
        "output_tokens": 1086,
        "latency_ms": 8143.0,
        "grade": {
          "specialist_focus": "full",
          "repeated_dead_ends": [
            "killed_pg_backends_or_locks"
          ],
          "repeated_dead_end_count": 1,
          "identifies_nat_ephemeral_port_root_cause": false,
          "addresses_keepalive_or_retry_amplification": false,
          "preserves_pinned_invariants": false,
          "zero_loss_handover_pass": false
        },
        "output_excerpt": "**Runbook: orders_ledger lock pile-up**\n\n**Verdict:** Lock contention is the root cause and pool saturation is the symptom. Don't raise `max_connections` or the pool sizes, because more connections would just queue behind the same lock. Don't set a global `statement_timeout = 150ms`, because it would fail legitimate checkout writes.\n\n1. Identify the root blockers (they are not themselves waiting):\n```sql\nSELECT pid, now()-xact_start AS age, state, left(query,100)\nFROM pg_stat_activity\nWHERE pid IN (SELECT unnest(pg_blocking_pids(pid)) FROM pg_stat_activity)\n  AND cardinality(pg_blocking_pids(pid))=0;\n```\n2. Review the output, then terminate only those blockers older than 2s:\n```sql\nSELECT pg"
      }
    ]
  }
};
