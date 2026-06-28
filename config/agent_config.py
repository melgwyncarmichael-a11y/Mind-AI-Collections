AGENT_SAFETY_CONFIG = {
    'recursion_limit': 10,
    # Expected ~14k tokens/run; 50k is the alert ceiling (~3.5x headroom for burst days)
    'token_budget_per_run': 50_000,
    'expected_tokens_per_run': 14_000,
    'max_accounts_per_run': 500,
    'timeout_seconds': 300,
    'db_access_rules': {
        'ingestion_agent':  {'read': ['transcripts'],
                             'write': ['transcript_intel']},
        'scoring_agent':    {'read': ['accounts', 'transcript_intel', 'model_versions'],
                             'write': ['predictions']},
        'strategy_agent':   {'read': ['predictions', 'transcript_intel', 'accounts', 'recommendations'],
                             'write': ['recommendations']},
        'reporting_agent':  {'read': ['all'],
                             'write': ['file_system_only']},
    },
}

# Minimum actioned outcomes before the CF component activates
# Below this threshold, strategy_agent uses rule-based COLD mode
COLD_START_THRESHOLD = 100

import os

# LLM provider toggle. Default DeepSeek for the PoC (cheaper, no Anthropic key needed).
# Switch to 'anthropic' before processing any real debtor data (GDPR/FCA — DeepSeek
# routes to servers outside the EU/UK). Set via:  export LLM_PROVIDER=anthropic
LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'deepseek')

_MODELS_BY_PROVIDER = {
    'deepseek': {
        'extraction': 'deepseek-chat',   # DeepSeek-V3. NOT deepseek-reasoner (R1) — too slow for extraction.
        'rationale':  'deepseek-chat',
        'generation': 'deepseek-chat',
    },
    'anthropic': {
        'extraction': 'claude-haiku-4-5-20251001',
        'rationale':  'claude-haiku-4-5-20251001',
        'generation': 'claude-sonnet-4-6',
    },
}

# Flat dict for the active provider — call sites keep using MODELS['extraction'] etc.
MODELS = _MODELS_BY_PROVIDER[LLM_PROVIDER]

TOKEN_BUDGETS = {
    'extraction_max_tokens': 500,   # bounded JSON schema output
    'rationale_max_tokens':  300,   # 2-3 sentence rationale
    'generation_max_tokens': 900,   # 8-12 turn transcript
}
