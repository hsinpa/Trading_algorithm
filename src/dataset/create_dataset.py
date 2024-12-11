from datasets import Dataset


def gen():
    yield {"pokemon": [0,0,0], "type": "grass"}
    yield {"pokemon": [0,0,0], "type": "water"}
ds = Dataset.from_generator(gen)
print(ds[0])

ds.save_to_disk("./assets")
