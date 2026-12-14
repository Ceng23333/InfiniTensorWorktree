#!/bin/bash
# P16b: the ASYNC add_request path (the one the server actually uses) gets
# the same env-gated BOS prepend as the sync generate() path (P16).
set -e
FX=/home/admin01/workspace_c610/shim-freeze-20261214
C=$FX/refined/repo/InfiniLM/python/infinilm/llm/llm.py
python3 - "$C" <<'PYEOF'
import sys
p = sys.argv[1]
src = open(p).read()
old = """            prompt_token_ids = processed_inputs.get("input_ids").flatten().tolist()
            mm_index_mappings = self.engine.processor.get_mm_token_index_list("""
new = """            prompt_token_ids = processed_inputs.get("input_ids").flatten().tolist()
            # P16b (2026-12-14, env INFINI_PREPEND_BOS=1): prepend BOS when
            # the template path did not — vLLM chat comparison anchor.
            import os as _osp
            if (_osp.environ.get("INFINI_PREPEND_BOS", "0") == "1"
                    and (not prompt_token_ids
                         or prompt_token_ids[0] != 0)):
                prompt_token_ids = [0] + prompt_token_ids
            mm_index_mappings = self.engine.processor.get_mm_token_index_list("""
c = src.count(old)
assert c == 1, c
open(p, 'w').write(src.replace(old, new))
print("P16B-PATCHED")
PYEOF
sudo -n docker exec c610-m3-boot python3 -c "import ast; ast.parse(open('/fx/refined/repo/InfiniLM/python/infinilm/llm/llm.py').read()); print('SYNTAX_OK')"
echo P16B_DONE