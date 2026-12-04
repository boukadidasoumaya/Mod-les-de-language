# Question 5.a
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42       # TODO
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")


# Question 5.b
print("\n========== 5.b. Greedy Decoding ==========")

print("Run 1:")

outputs = model.generate(
    **inputs,
    max_length=50,
)

text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(text)

for i in range(2, 4):
    print("\nRun", i)

    outputs = model.generate(
        **inputs,
        max_length=50,
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(text)


# Question 5.c
print("\n========== 5.c. Sampling ==========")

def generate_once(seed):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)


# Question 5.d
print("\n========== 5.d. Repetition Penalty ==========")

print("Without repetition penalty:")
print(generate_once(1))

torch.manual_seed(1)

out_penalty = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=2.0,
)

txt_penalty = tokenizer.decode(
    out_penalty[0], skip_special_tokens=True
)

print("\nWith repetition penalty = 2.0:")
print(txt_penalty)


# Question 5.e
print("\n========== 5.e. Temperature Comparison ==========")

for temp in [0.1, 2.0]:
    torch.manual_seed(1)

    out_temp = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temp,
        top_k=50,
        top_p=0.95,
    )

    txt_temp = tokenizer.decode(
        out_temp[0], skip_special_tokens=True
    )

    print("\nTemperature:", temp)
    print(txt_temp)


# Question 5.f
print("\n========== 5.f. Beam Search ==========")

import time

start_time = time.perf_counter()

out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True
)

end_time = time.perf_counter()

txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
print(txt_beam)

print("Number of beams:", 5)
print("Generation time:", end_time - start_time, "seconds")


# Question 5.g
print("\n========== 5.g. Beam Search Execution Time ==========")

for beams in [10, 20]:

    start_time = time.perf_counter()

    out_beam = model.generate(
        **inputs,
        max_length=50,
        num_beams=beams,
        early_stopping=True
    )

    end_time = time.perf_counter()

    txt_beam = tokenizer.decode(
        out_beam[0], skip_special_tokens=True
    )

    print("\nNumber of beams:", beams)
    print(txt_beam)
    print("Generation time:", end_time - start_time, "seconds")
