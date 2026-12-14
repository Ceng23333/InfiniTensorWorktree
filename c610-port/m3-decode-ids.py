from transformers import AutoTokenizer

D = '/models/minicpm5.16a3.v0314-st'
tok = AutoTokenizer.from_pretrained(D, trust_remote_code=True)
for i in [103750, 40988, 128279, 71636, 120154, 39992, 6830]:
    print(f'id {i} = {tok.decode([i])!r}')
print('DEC-DONE')
