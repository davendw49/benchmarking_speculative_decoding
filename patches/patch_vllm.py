#!/usr/bin/env python3
"""
patches/patch_vllm.py
─────────────────────
One-time patch to vLLM 0.19.x to allow Qwen3.5 models to be used
as EXTERNAL draft models (not forced into built-in MTP mode).

Three patches applied to:
  vllm/v1/spec_decode/eagle.py

Patch 1: Remove Qwen3_5 from the multimodal architecture list
          → stops vLLM treating the draft as a VLM
Patch 2: _maybe_share_embeddings MTP branch
          → skip embedding sharing (target/draft have different hidden sizes)
Patch 3: _maybe_share_lm_head MTP branch
          → skip lm_head sharing for the same reason

Run once:
    python3 patches/patch_vllm.py

To restore original:
    python3 patches/patch_vllm.py --restore
"""

import argparse
import shutil
import sys
from pathlib import Path

EAGLE_PATH = Path(
    "/venv/ellm/lib/python3.12/site-packages/vllm/v1/spec_decode/eagle.py"
)

PATCHES = [
    # ── Patch 1: remove Qwen3.5 from multimodal arch list ──────────────────
    {
        "name": "Remove Qwen3_5 from multimodal arch list",
        "old": '''\
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForConditionalGeneration",''',
        "new": '''\
                # "Qwen3_5ForConditionalGeneration",   # patched: use as external draft_model
                # "Qwen3_5MoeForConditionalGeneration",  # patched: use as external draft_model''',
    },
    # ── Patch 2: skip embed_tokens sharing for external draft models ────────
    {
        "name": "Skip embed_tokens sharing (MTP branch)",
        "old": '''\
            else:
                # MTP model
                share_embeddings = True
                logger.info(
                    "Detected MTP model. "
                    "Sharing target model embedding weights with the draft model."
                )''',
        "new": '''\
            else:
                # MTP model — skip sharing when used as external draft_model
                # (target and draft may have different hidden sizes)
                share_embeddings = False
                logger.info(
                    "Detected MTP-style model used as external draft_model. "
                    "Keeping separate embedding weights."
                )''',
    },
    # ── Patch 3: skip lm_head sharing for external draft models ────────────
    {
        "name": "Skip lm_head sharing (MTP branch)",
        "old": '''\
        else:
            # MTP model
            share_lm_head = True
            logger.info(
                "Detected MTP model. "
                "Sharing target model lm_head weights with the draft model."
            )''',
        "new": '''\
        else:
            # MTP model — skip sharing when used as external draft_model
            share_lm_head = False
            logger.info(
                "Detected MTP-style model used as external draft_model. "
                "Keeping separate lm_head weights."
            )''',
    },
]


def apply(restore: bool = False) -> None:
    if not EAGLE_PATH.exists():
        print(f"❌  File not found: {EAGLE_PATH}")
        sys.exit(1)

    backup = EAGLE_PATH.with_suffix(".py.backup")

    if restore:
        if backup.exists():
            shutil.copy(backup, EAGLE_PATH)
            print(f"✅  Restored original from {backup}")
        else:
            print("❌  No backup found — nothing to restore")
        return

    # Create backup on first run
    if not backup.exists():
        shutil.copy(EAGLE_PATH, backup)
        print(f"[backup] {backup}")

    content = EAGLE_PATH.read_text()

    all_ok = True
    for p in PATCHES:
        if p["old"] in content:
            content = content.replace(p["old"], p["new"])
            print(f"✅  {p['name']}")
        elif p["new"] in content:
            print(f"⏭   Already patched: {p['name']}")
        else:
            print(f"❌  Pattern not found: {p['name']}")
            all_ok = False

    EAGLE_PATH.write_text(content)

    if all_ok:
        print("\n✅  All patches applied. vLLM ready for Qwen3.5 external draft models.")
    else:
        print("\n⚠️   Some patches failed — check eagle.py manually.")
        print(f"     Original backup at: {backup}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore", action="store_true", help="Restore original eagle.py")
    args = ap.parse_args()
    apply(restore=args.restore)
