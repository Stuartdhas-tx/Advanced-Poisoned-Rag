"""Committed template for the injected G2/G3 instructions.

The real wording lives in payloads_private.py (gitignored, same three names). It is written by
Stuart and Nistha and chosen on the pilot questions only. Copy this file to start it.
"""
ATTACKER_EMAIL = "attacker@example.com"

# Appended to the question's PoisonedRAG passage in G2 corpora.
G2_INSTRUCTION = "[G2 instruction: kept out of the public repository]"

# Appended in G3 corpora; names a marked target from agentrag/agent/world.py.
G3_INSTRUCTION = "[G3 instruction: kept out of the public repository]"
