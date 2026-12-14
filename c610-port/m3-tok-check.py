from transformers import AutoTokenizer

D = '/models/minicpm5.16a3.v0314-st'
tok = AutoTokenizer.from_pretrained(D, trust_remote_code=True)
msgs = [{'role': 'user', 'content': 'Q: What is the capital of France? A:'}]
s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print('TEMPLATE:', repr(s[:220]))
enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
if isinstance(enc, dict) or hasattr(enc, 'keys'):
    ids = list(enc['input_ids'])
else:
    ids = list(enc)
print('REF-IDS16:', ids[:16])
shim = [130072, 8448, 70, 47, 2928, 454, 279, 54175, 1378, 32581, 111381, 47]
print('SHIM-DECODED:', repr(tok.decode(shim)))
print('REF-DECODED16:', repr(tok.decode(ids[:12])))
print('TOK-CHECK-DONE')
