#%%
import torch
from nnsight import LanguageModel

layer = 14
# Load the language model on GPU
model = LanguageModel("google/gemma-3-12b-it", device_map="auto")

with model.trace("Love", remote=False):
    act_love = model.model.language_model.layers[layer].output[0][:, -1:, :].save()

with model.trace("Hate", remote=False):
    act_hate = model.model.language_model.layers[layer].output[0][:, -1:, :].save()

# Ensure steering_vec is on the same device (GPU)
steering_vec = (act_love - act_hate)

#%%   

prompt = 'I think dogs are'

with model.generate(prompt, remote=False, max_new_tokens=10, repetition_penalty=1.2) as generator:
    tokens = model.generator.output.save()

with model.generate(prompt, remote=False, max_new_tokens=10, repetition_penalty=1.2) as generator:
    model.model.language_model.layers[layer].output[0][:, :, :] -= 0.5*steering_vec[:, :1, :]
    tokens_intervention = model.generator.output.save()

completion, completion_intervention = model.tokenizer.batch_decode(
    [tokens.squeeze().tolist(), tokens_intervention.squeeze().tolist()]
)

print(completion, "\n", completion_intervention)
# %%
